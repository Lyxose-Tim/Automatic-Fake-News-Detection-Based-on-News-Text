# -*- coding: utf-8 -*-
"""第三轮事后分析 P8–P13（设计冻结后新增，D14）。base 环境。
只用开发集 5 折分组 CV 与已有预测文件；不调用 load_test()，不读测试集文本。

==================== 预先写定的定义与判定规则（运行任何实验之前写入） ====================
记号：SE = s_d / sqrt(K)；SE_corr = sqrt((1/K + r) * s_d^2)（Nadeau–Bengio），K = 5，
      r = 各折 n_val / n_train 的均值（由 splits 计算，= 0.25）。"胜出" = d̄ >= 0.002 且 d̄ > 2·SE（或 2·SE_corr）。

P8  两因素 Shapley（逐折）：A = 内容线索（V0→M），B = 引号（V0→Q）
      φ_A = ½[(acc(V0) − acc(M)) + (acc(Q) − acc(MQ))]
      φ_B = ½[(acc(V0) − acc(Q)) + (acc(M) − acc(MQ))]
    断言每折 |φ_A + φ_B − (acc(V0) − acc(MQ))| < 1e-9；空格伪影 = acc(MQ) − acc(V4) 单独列出。
    显著性：合并折外预测（每条开发样本恰好一条），对 V0/Q、V0/M、Q/MQ、M/MQ、MQ/V4 做精确 McNemar。

P9  输入对齐的 LR（LR_matched）：输入 = full_text(t, sep=". ")[:cut_char]，cut_char = DistilBERT fast tokenizer
    第 510 个 token 的字符结束位置（不足 510 个 token 取全文；由 s19_cut_positions.py 在 CUMCM 计算）。
    向量化器 = F_best 参数，C = C_best。V0 训练 → V0/Q/M/MQ/V4 评估（Shapley 同 P8）；V4 训练 → V4 评估。
    判定规则（φ_A 与 φ_B 各判一次）：d_k = φ(BERT T1cv)_k − φ(LR_matched)_k，
      若 d̄ >= 0.002 且 d̄ > 2·SE_corr → "BERT 对该线索的依赖更大是模型本身的性质"；
      否则 → "LR 与 BERT 的差异主要来自输入口径"。
    另报告 LR_matched 与 FINAL_LR 在 V0 上的逐折配对差（衡量输入口径本身的影响，不做判定）。

P10 用了 vs 离不开（只计算）：原文 CV = acc(V0→V0)；迁移下降 = acc(V0→V0) − acc(V0→V4)；
    重新训练后的下降 = acc(V0→V0) − acc(V4→V4)（LR FINAL 另报 MQ→MQ、V6→V6）；补偿比例 = 1 − 重新训练下降 / 迁移下降。

P11 E3 网格边界：LR C=1000、LinearSVC C=100（max_iter=10000，记录收敛警告）、PassiveAggressive C=0.001，REF 特征。
    规则：新值（cfg_b）与原最优值（cfg_a）配对比较，原 SE 与校正 SE 下各判一次；若胜出，RQ1 注明
    "该模型原最优值受网格限制"，测试结果不重算。

P12 TextCNN（s20_textcnn_converge.py）：E* = 均值最高的 epoch；走平点 = 第一个均值 >= max − 0.002 的 epoch；
    E* 处与 FINAL_LR（e5 L2|C=10）逐折配对比较（原 SE 与校正 SE）。前 20 个 epoch 必须与 P5 逐折一致。

P13 特征归类：FINAL_LR（开发集全部数据重训，与 s10 相同）|coef| 前 100 个特征，以及 FAKE / REAL 方向各前 30 个；
    在开发集正文的 V0、M、Q、S 下计算文档频率 df。
      内容线索：df_M < 0.5·df_V0；引号：|df_Q − df_V0| > 0.5·df_V0；空格：|df_S − df_V0| > 0.5·df_V0；都不满足 → 其他。
    一个特征可同时属于多类。
=====================================================================================================
  --jobs p8 | p9_lr | p9_assemble | p10 | p11 | p13 | figs | keynumbers
"""
import sys
import json
import time
import shutil
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.svm import LinearSVC

import config
import common

K = config.N_FOLDS
EVALS = ["V0", "Q", "M", "MQ", "V4"]
PART = config.OUT_DIR / "p_parts"
T = lambda f: common.read_csv(config.TABLE_DIR / f"{f}.csv")
PALETTE = {"LR FINAL": "#4f81bd", "LR_matched": "#8064a2", "BERT T1": "#c0504d", "BERT T3": "#f4b183",
           "TextCNN": "#9bbb59", "FAKE": "#c0504d", "REAL": "#4f81bd"}


def ratio():
    ns = common.load_dev()["cv_fold"].value_counts().sort_index()
    return float(np.mean([ns[k] / (ns.sum() - ns[k]) for k in ns.index]))


def stats(x, r):
    x = np.asarray(x, float)
    s = x.std(ddof=1)
    return {"mean": x.mean(), "std": s, "se": s / np.sqrt(K), "se_corr": np.sqrt((1 / K + r) * s ** 2)}


def decide(d, r):
    st = stats(d, r)
    return {**{f"d_{k}": v for k, v in st.items()},
            "wins": bool(st["mean"] >= 0.002 and st["mean"] > 2 * st["se"]),
            "wins_corr": bool(st["mean"] >= 0.002 and st["mean"] > 2 * st["se_corr"])}


def shapley_folds(folds, model):
    a = folds.pivot(index="fold", columns="eval_text", values="accuracy").sort_index()
    pa = 0.5 * ((a["V0"] - a["M"]) + (a["Q"] - a["MQ"]))
    pb = 0.5 * ((a["V0"] - a["Q"]) + (a["M"] - a["MQ"]))
    assert (np.abs(pa + pb - (a["V0"] - a["MQ"])) < 1e-9).all(), "Shapley efficiency violated"
    return pd.DataFrame({"model": model, "fold": a.index, "acc_V0": a["V0"], "acc_Q": a["Q"], "acc_M": a["M"],
                         "acc_MQ": a["MQ"], "acc_V4": a["V4"], "phi_content": pa, "phi_quote": pb,
                         "phi_sum (V0-MQ)": pa + pb, "artefact (MQ-V4)": a["MQ"] - a["V4"],
                         "total (V0-V4)": a["V0"] - a["V4"], "single_content (V0-M)": a["V0"] - a["M"],
                         "single_quote (V0-Q)": a["V0"] - a["Q"],
                         "interaction": (a["V0"] - a["MQ"]) - (a["V0"] - a["M"]) - (a["V0"] - a["Q"])}).reset_index(drop=True)


def shapley_summary(sf, r):
    rows = []
    for m, d in sf.groupby("model", sort=False):
        for c in sf.columns[7:]:
            rows.append({"model": m, "item": c, **{k: round(v, 5) for k, v in stats(d[c], r).items()}})
    return pd.DataFrame(rows)


def mcnemar_rows(oof, model, pairs):
    rows = []
    for x, y in pairs:
        a = oof[oof.eval_text == x].set_index("row_id").sort_index()
        b = oof[oof.eval_text == y].set_index("row_id").loc[a.index]
        assert a.index.is_unique and len(a) == 4846
        ca, cb = a["y_pred"].to_numpy() == a["y_true"].to_numpy(), b["y_pred"].to_numpy() == b["y_true"].to_numpy()
        rows.append({"model": model, "text_a": x, "text_b": y, "acc_a_oof": round(ca.mean(), 4), "acc_b_oof": round(cb.mean(), 4),
                     "b (a right, b wrong)": int((ca & ~cb).sum()), "c (a wrong, b right)": int((~ca & cb).sum()),
                     "p_exact": common.mcnemar_p(a["y_true"].to_numpy(), a["y_pred"].to_numpy(), b["y_pred"].to_numpy())})
    return rows


PAIRS = [("V0", "Q"), ("V0", "M"), ("Q", "MQ"), ("M", "MQ"), ("MQ", "V4")]


# ------------------------------------------------------------------ P8
def job_p8():
    r = ratio()
    lr = T("p3_decomp_folds")
    lr = lr[lr.config == "train:V0"]
    bt = T("p4_bert_cv_folds")
    sf = pd.concat([shapley_folds(lr, "LR FINAL"), shapley_folds(bt[bt.config == "T1cv"], "BERT T1"),
                    shapley_folds(bt[bt.config == "T3cv"], "BERT T3")], ignore_index=True)
    common.save_table(sf.round(6), "p8_shapley_folds")
    ss = shapley_summary(sf, r)
    common.save_table(ss, "p8_shapley_summary")
    lo = common.read_csv(PART / "p3_oof.csv")
    bo = T("p4_bert_oof")
    mc = mcnemar_rows(lo, "LR FINAL", PAIRS) + mcnemar_rows(bo[bo.config == "T1cv"], "BERT T1", PAIRS) \
        + mcnemar_rows(bo[bo.config == "T3cv"], "BERT T3", PAIRS)
    common.save_table(pd.DataFrame(mc), "p8_mcnemar_oof")
    print(ss[ss.item.isin(["phi_content", "phi_quote", "artefact (MQ-V4)", "total (V0-V4)"])].to_string(index=False))
    print(pd.DataFrame(mc).to_string(index=False))


# ------------------------------------------------------------------ P9
def matched_texts(dev, cuts, v):
    full = common.full_text(dev, v, sep=". ")
    c = cuts[cuts.variant == v].set_index("row_id").loc[dev["row_id"]]
    import hashlib
    h = [hashlib.sha256(s.encode("utf-8")).hexdigest() for s in full]
    assert (np.array(h) == c["text_sha256"].to_numpy()).all(), f"full_text({v}) differs between environments"
    return pd.Series([s[:int(k)] for s, k in zip(full, c["cut_char"])])


def job_p9_lr():
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    dev = common.load_dev()
    cuts = T("p9_cut_positions")
    fcfg = json.load(open(config.OUT_DIR / "f_best.json", encoding="utf-8"))
    C = float(json.load(open(config.OUT_DIR / "c_best.json", encoding="utf-8"))["C_best"])
    kw = {k: (tuple(v) if k == "ngram_range" else v) for k, v in fcfg["vectorizer"].items()}
    texts = {v: matched_texts(dev, cuts, v) for v in EVALS}
    y = dev["y"].to_numpy()
    rows = []
    for k, tr, va in common.iter_folds(dev):
        for train_v, evals in (("V0", EVALS), ("V4", ["V4"])):
            vec = TfidfVectorizer(**kw)
            Xtr = vec.fit_transform(texts[train_v].iloc[tr])
            assert Xtr.shape[0] == len(tr)
            clf = LogisticRegression(C=C, penalty="l2", **config.LR_KW).fit(Xtr, y[tr])
            for v in evals:
                X = vec.transform(texts[v].iloc[va])
                pred = clf.predict(X)
                rows.append({"exp_id": "P9", "config": f"LR_matched train:{train_v}", "eval_text": v, "fold": k,
                             **common.compute_metrics(y[va], pred, clf.decision_function(X)), "n_train": len(tr), "n_val": len(va),
                             "n_features": Xtr.shape[1]})
        print(f"  fold {k} done", flush=True)
    pd.DataFrame(rows).to_csv(PART / "p9_lr_matched_folds.csv", index=False)


def job_p9_assemble():
    r = ratio()
    f = common.read_csv(PART / "p9_lr_matched_folds.csv")
    common.save_table(f, "p9_lr_matched_folds")
    summ = f.groupby(["config", "eval_text"], sort=False).agg(accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
                                                             f1_macro_mean=("f1_macro", "mean")).reset_index()
    # LR_matched vs FINAL_LR（V0 训练 / V0 验证）
    fin = T("e5_path_folds")
    fin = fin[fin.config == "L2|C=10"].sort_values("fold")["accuracy"].to_numpy()
    lm = f[(f.config == "LR_matched train:V0") & (f.eval_text == "V0")].sort_values("fold")["accuracy"].to_numpy()
    st = stats(lm - fin, r)
    summ = pd.concat([summ, pd.DataFrame([{"config": "LR_matched - FINAL_LR (train V0, eval V0)", "eval_text": "V0",
                                           "accuracy_mean": st["mean"], "accuracy_std": st["std"]}])], ignore_index=True)
    common.save_table(summ.round(5), "p9_lr_matched_summary")
    bt = T("p4_bert_cv_folds")
    sf = pd.concat([shapley_folds(f[f.config == "LR_matched train:V0"], "LR_matched"),
                    shapley_folds(bt[bt.config == "T1cv"], "BERT T1")], ignore_index=True)
    sh = shapley_summary(sf, r)
    common.save_table(sh, "p9_shapley")
    a = sf[sf.model == "BERT T1"].set_index("fold")
    b = sf[sf.model == "LR_matched"].set_index("fold")
    dec = []
    for col, name in (("phi_content", "内容线索 φ_A"), ("phi_quote", "引号 φ_B")):
        dd = decide((a[col] - b[col]).to_numpy(), r)
        concl = ("BERT 对该线索的依赖更大是模型本身的性质" if dd["wins_corr"] else "LR 与 BERT 的差异主要来自输入口径")
        dec.append({"comparison": f"{name}: BERT T1cv − LR_matched", **{k: round(v, 5) if isinstance(v, float) else v
                                                                      for k, v in dd.items()}, "conclusion (rule: wins_corr)": concl})
    dd = decide(lm - fin, r)
    dec.append({"comparison": "参考：LR_matched − FINAL_LR（V0 训练 / V0 验证，输入口径本身的影响，不做判定）",
                **{k: round(v, 5) if isinstance(v, float) else v for k, v in dd.items()}, "conclusion (rule: wins_corr)": "—"})
    common.save_table(pd.DataFrame(dec), "p9_decisions")
    print(summ.round(4).to_string(index=False))
    print(sh[sh.item.isin(["phi_content", "phi_quote", "artefact (MQ-V4)"])].to_string(index=False))
    print(pd.DataFrame(dec).to_string(index=False))


# ------------------------------------------------------------------ P10
def job_p10():
    def per_fold(tab, cond):
        return tab[cond].sort_values("fold")["accuracy"].to_numpy()
    e5, e6, p2, p3 = T("e5_path_folds"), T("e6_folds"), T("p2_typo_folds"), T("p3_decomp_folds")
    p9, p4 = T("p9_lr_matched_folds"), T("p4_bert_cv_folds")
    v0 = per_fold(e5, e5.config == "L2|C=10")
    specs = [
        ("LR FINAL", v0, per_fold(e6, e6.config == "transfer:V0->V4"), "V4", per_fold(e6, e6.config == "same:V4")),
        ("LR FINAL", v0, per_fold(e6, e6.config == "transfer:V0->V4"), "MQ", per_fold(p3, p3.config == "train:MQ")),
        ("LR FINAL", v0, per_fold(e6, e6.config == "transfer:V0->V4"), "V6", per_fold(p2, p2.config == "same:V6")),
        ("LR_matched", per_fold(p9, (p9.config == "LR_matched train:V0") & (p9.eval_text == "V0")),
         per_fold(p9, (p9.config == "LR_matched train:V0") & (p9.eval_text == "V4")), "V4",
         per_fold(p9, p9.config == "LR_matched train:V4")),
        ("BERT T1 (T2cv)", per_fold(p4, (p4.config == "T1cv") & (p4.eval_text == "V0")),
         per_fold(p4, (p4.config == "T1cv") & (p4.eval_text == "V4")), "V4", per_fold(p4, p4.config == "T2cv")),
        ("BERT T3 (T4cv)", per_fold(p4, (p4.config == "T3cv") & (p4.eval_text == "V0")),
         per_fold(p4, (p4.config == "T3cv") & (p4.eval_text == "V4")), "V4", per_fold(p4, p4.config == "T4cv")),
    ]
    rows = []
    for m, a0, tr_, rv, rt in specs:
        transfer, retrain = a0 - tr_, a0 - rt
        rows.append({"model": m, "retrain_text": rv, "cv_V0": a0.mean(), "transfer_drop_mean": transfer.mean(),
                     "transfer_drop_std": transfer.std(ddof=1), "retrain_drop_mean": retrain.mean(),
                     "retrain_drop_std": retrain.std(ddof=1), "share_compensated": 1 - retrain.mean() / transfer.mean()})
    out = pd.DataFrame(rows).round(4)
    common.save_table(out, "p10_reliance_vs_necessity")
    print(out.to_string(index=False))


# ------------------------------------------------------------------ P11
def job_p11():
    r = ratio()
    dev = common.load_dev()
    texts = common.full_text(dev)
    vec = lambda: TfidfVectorizer(**config.REF_TFIDF)
    S = config.SEED
    orig = {"LR|C=100": lambda: LogisticRegression(C=100, **config.LR_KW),
            "LinearSVC|C=10": lambda: LinearSVC(C=10, random_state=S),
            "PassiveAggressive|C=0.01": lambda: PassiveAggressiveClassifier(C=0.01, max_iter=1000, random_state=S)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fo = common.cv_evaluate(dev, texts, vec, orig, "P11")
    e3 = T("e3_folds")
    for c in orig:
        assert np.allclose(fo[fo.config == c].sort_values("fold")["accuracy"].to_numpy(),
                           e3[e3.config == c].sort_values("fold")["accuracy"].to_numpy(), atol=1e-12), c
    new = {"LR|C=1000": (lambda: LogisticRegression(C=1000, **config.LR_KW), "LR|C=100"),
           "LinearSVC|C=100 (max_iter=10000)": (lambda: LinearSVC(C=100, max_iter=10000, random_state=S), "LinearSVC|C=10"),
           "PassiveAggressive|C=0.001": (lambda: PassiveAggressiveClassifier(C=0.001, max_iter=1000, random_state=S),
                                         "PassiveAggressive|C=0.01")}
    rows = []
    for name, (fac, base) in new.items():
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            fn = common.cv_evaluate(dev, texts, vec, {name: fac}, "P11")
        n_conv = sum(issubclass(x.category, ConvergenceWarning) for x in w)
        a = fo[fo.config == base].sort_values("fold")["accuracy"].to_numpy()
        b = fn.sort_values("fold")["accuracy"].to_numpy()
        dd = decide(b - a, r)
        rows.append({"model_new": name, "original_best": base, "acc_original_mean": a.mean(), "acc_new_mean": b.mean(),
                     "acc_new_std": b.std(ddof=1), **dd, "convergence_warnings": n_conv,
                     "note": "原最优值受网格限制" if dd["wins"] or dd["wins_corr"] else "原最优值不受网格限制"})
    out = pd.DataFrame(rows)
    num = out.select_dtypes("number").columns
    out[num] = out[num].round(5)
    common.save_table(out, "p11_grid_edge")
    print(out.to_string(index=False))


# ------------------------------------------------------------------ P13
def job_p13():
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    dev = common.load_dev()
    fcfg = json.load(open(config.OUT_DIR / "f_best.json", encoding="utf-8"))
    C = float(json.load(open(config.OUT_DIR / "c_best.json", encoding="utf-8"))["C_best"])
    vec, (X,) = common.featurize(fcfg, dev, [dev])
    clf = LogisticRegression(C=C, penalty="l2", **config.LR_KW).fit(X, dev["y"].to_numpy())
    names, coef = common.feature_names(vec, fcfg), clf.coef_.ravel()
    e8 = T("e8_top_coefs")
    o = np.argsort(coef)
    assert list(names[o[::-1][:30]]) == list(e8[e8.direction == "FAKE"]["feature"]), "retrained FINAL_LR differs from E8"
    sets = {"top100_abs": np.argsort(-np.abs(coef))[:100], "top30_FAKE": o[::-1][:30], "top30_REAL": o[:30]}
    vocab = sorted({names[i] for s in sets.values() for i in s})
    kw = {k: (tuple(v) if k == "ngram_range" else v) for k, v in fcfg["vectorizer"].items()
          if k in ("lowercase", "ngram_range", "analyzer")}
    cvz = CountVectorizer(vocabulary=vocab, binary=True, **kw)
    df_ = {v: np.asarray(cvz.transform(common.full_text(dev, v, field=fcfg["field"])).sum(axis=0)).ravel()
           for v in ("V0", "M", "Q", "S")}
    idx = {f: i for i, f in enumerate(vocab)}
    rows = []
    for sname, ids in sets.items():
        for rank, i in enumerate(ids, 1):
            j = idx[names[i]]
            d0, dm, dq, ds = (int(df_[v][j]) for v in ("V0", "M", "Q", "S"))
            content, quote, space = dm < 0.5 * d0, abs(dq - d0) > 0.5 * d0, abs(ds - d0) > 0.5 * d0
            cls = [c for c, flag in (("content", content), ("quote", quote), ("space", space)) if flag] or ["other"]
            rows.append({"set": sname, "rank": rank, "feature": repr(names[i]), "coef": round(float(coef[i]), 4),
                         "direction": "FAKE" if coef[i] > 0 else "REAL", "df_V0": d0, "df_M": dm, "df_Q": dq, "df_S": ds,
                         "is_content": content, "is_quote": quote, "is_space": space, "classes": "+".join(cls)})
    fc = pd.DataFrame(rows)
    common.save_table(fc, "p13_feature_classes")
    cnt = []
    for sname, d in fc.groupby("set", sort=False):
        for c in ("content", "quote", "space"):
            for dr in ("FAKE", "REAL"):
                cnt.append({"set": sname, "class": c, "direction": dr, "n": int((d[f"is_{c}"] & (d.direction == dr)).sum())})
        for dr in ("FAKE", "REAL"):
            cnt.append({"set": sname, "class": "other", "direction": dr,
                        "n": int(((d.classes == "other") & (d.direction == dr)).sum())})
            cnt.append({"set": sname, "class": "multi-class", "direction": dr,
                        "n": int((d.classes.str.contains(r"\+") & (d.direction == dr)).sum())})
    cnt = pd.DataFrame(cnt)
    common.save_table(cnt, "p13_class_counts")
    print(cnt.pivot_table(index=["set", "class"], columns="direction", values="n").to_string())


# ------------------------------------------------------------------ 图
def job_figs():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9})
    old = config.FIG_DIR / "fig13_transfer_decomposition.png"
    bak = config.FIG_DIR / "fig13_additive_old.png"
    if old.exists() and not bak.exists():
        shutil.copy(old, bak)

    # fig13（Shapley）
    sh = pd.concat([T("p8_shapley_summary"), T("p9_shapley")[lambda d: d.model == "LR_matched"]], ignore_index=True)
    items = [("phi_content", "content cues\n(Shapley φ_A)"), ("phi_quote", "quote style\n(Shapley φ_B)"),
             ("artefact (MQ-V4)", "spacing artefact\n(MQ − V4)")]
    models = ["LR FINAL", "LR_matched", "BERT T1", "BERT T3"]
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.2
    for i, m in enumerate(models):
        d = sh[sh.model == m].set_index("item")
        x = np.arange(len(items)) + (i - 1.5) * w
        ms, ss = [d.loc[k, "mean"] for k, _ in items], [d.loc[k, "std"] for k, _ in items]
        ax.bar(x, ms, w, yerr=ss, capsize=3, color=PALETTE[m], label=m)
        for xi, mi, si in zip(x, ms, ss):
            ax.text(xi, mi + si + 0.002 if mi >= 0 else mi - si - 0.006, f"{mi:.3f}", ha="center", fontsize=7)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(np.arange(len(items)))
    ax.set_xticklabels([b for _, b in items])
    ax.set_ylabel("accuracy drop vs V0 (5-fold CV)")
    ax.set_title("Shapley decomposition of the V0→V4 transfer drop (models trained on V0); error bars = ±1 SD over 5 folds",
                 fontsize=9)
    ax.set_ylim(-0.015, ax.get_ylim()[1] + 0.005)
    ax.legend(fontsize=8)
    common.save_fig(fig, "fig13_transfer_decomposition")

    # fig14（P1 热力图）
    p1 = T("p1_interaction_summary")
    p1["mf"] = p1["max_features"].astype(str).replace({"None": "unlimited"})
    piv = p1.pivot(index="mf", columns="C", values="accuracy_mean").loc[["20000", "100000", "unlimited"]]
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    im = ax.imshow(piv.to_numpy(), cmap="Blues", vmin=piv.to_numpy().min() - 0.004, vmax=piv.to_numpy().max() + 0.001)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.iat[i, j]:.4f}" + ("\n(F_best)" if (i, j) == (0, 0) else ""), ha="center", va="center", fontsize=8)
    ax.set_xticks(range(piv.shape[1]))
    ax.set_xticklabels([f"C = {c:g}" for c in piv.columns])
    ax.set_yticks(range(piv.shape[0]))
    ax.set_yticklabels([f"max_features = {m}" for m in piv.index])
    ax.set_title("P1: CV accuracy, char_wb(3,5) + L2 LR (body only)", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, label="mean 5-fold CV accuracy")
    common.save_fig(fig, "fig14_p1_interaction_heatmap")

    # fig16（BERT 截断对照）
    p4 = T("p4_bert_cv_summary").set_index(["config", "eval_text"])
    e6 = T("e6_summary").set_index("config")
    groups = [("train & validate on V0 (original)", [("LR FINAL", e6.loc["same:V0", "accuracy_mean"], e6.loc["same:V0", "accuracy_std"]),
                                                    ("BERT T1", p4.loc[("T1cv", "V0"), "accuracy_mean"], p4.loc[("T1cv", "V0"), "accuracy_std"]),
                                                    ("BERT T3", p4.loc[("T3cv", "V0"), "accuracy_mean"], p4.loc[("T3cv", "V0"), "accuracy_std"])]),
              ("train & validate on V4 (shortcut-masked)", [("LR FINAL", e6.loc["same:V4", "accuracy_mean"], e6.loc["same:V4", "accuracy_std"]),
                                                           ("BERT T1", p4.loc[("T2cv", "V4"), "accuracy_mean"], p4.loc[("T2cv", "V4"), "accuracy_std"]),
                                                           ("BERT T3", p4.loc[("T4cv", "V4"), "accuracy_mean"], p4.loc[("T4cv", "V4"), "accuracy_std"])])]
    lab = {"LR FINAL": "TF-IDF + LR (FINAL)", "BERT T1": "DistilBERT head 510 (T1 / T2)", "BERT T3": "DistilBERT head 128 + tail 382 (T3 / T4)"}
    fig, ax = plt.subplots(figsize=(8, 3.8))
    w = 0.26
    for gi, (gname, bars) in enumerate(groups):
        for bi, (m, mu, sd) in enumerate(bars):
            x = gi + (bi - 1) * w
            ax.bar(x, mu, w, yerr=sd, capsize=3, color=PALETTE[m], hatch="//" if gi == 1 else None,
                   edgecolor="white", label=lab[m] if gi == 0 else None)
            ax.text(x, mu + sd + 0.002, f"{mu:.3f}", ha="center", fontsize=7.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([g for g, _ in groups])
    ax.set_ylim(0.88, 0.99)
    ax.set_ylabel("5-fold CV accuracy (mean ± SD)")
    ax.set_title("Truncation strategy: DistilBERT head vs head+tail, with and without shortcuts (hatched = V4)", fontsize=9)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    common.save_fig(fig, "fig16_bert_truncation_cv")

    # fig17（特征类别构成）
    cnt = T("p13_class_counts")
    c = cnt[cnt["set"] == "top100_abs"]
    order = ["content", "quote", "space", "other", "multi-class"]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    bottom = np.zeros(len(order))
    for dr in ("FAKE", "REAL"):
        v = np.array([int(c[(c["class"] == k) & (c.direction == dr)]["n"].sum()) for k in order])
        ax.bar(order, v, bottom=bottom, color=PALETTE[dr], label=f"pushes towards {dr}")
        for i, (b, vi) in enumerate(zip(bottom, v)):
            if vi >= 3:
                ax.text(i, b + vi / 2, str(vi), ha="center", va="center", color="white", fontsize=8)
            elif vi:
                ax.text(i + 0.42, b + vi / 2, f"{dr}: {vi}", ha="left", va="center", fontsize=7)
        bottom += v
    for i, tot in enumerate(bottom):
        ax.text(i, tot + 0.8, f"total {int(tot)}", ha="center", fontsize=7.5)
    ax.set_ylim(0, bottom.max() + 6)
    ax.set_ylabel("number of features (out of top 100 by |coef|)")
    ax.set_title("Top-100 FINAL_LR features by class (multi-class = counted in more than one class; here 0)", fontsize=9)
    ax.legend(fontsize=8)
    common.save_fig(fig, "fig17_feature_classes")

    # fig18（用了 vs 离不开）
    p10 = T("p10_reliance_vs_necessity")
    p10 = p10[p10.retrain_text == "V4"]
    mm = {"LR FINAL": "LR FINAL", "LR_matched": "LR_matched", "BERT T1 (T2cv)": "BERT T1", "BERT T3 (T4cv)": "BERT T3"}
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for i, (_, r_) in enumerate(p10.iterrows()):
        col = PALETTE[mm[r_["model"]]]
        ax.bar(i - 0.18, r_["transfer_drop_mean"], 0.34, yerr=r_["transfer_drop_std"], capsize=3, color=col)
        ax.bar(i + 0.18, r_["retrain_drop_mean"], 0.34, yerr=r_["retrain_drop_std"], capsize=3, color=col, hatch="//",
               edgecolor="white")
        ax.text(i - 0.18, r_["transfer_drop_mean"] + r_["transfer_drop_std"] + 0.002, f"{r_['transfer_drop_mean']:.3f}", ha="center", fontsize=7.5)
        ax.text(i + 0.18, r_["retrain_drop_mean"] + r_["retrain_drop_std"] + 0.002, f"{r_['retrain_drop_mean']:.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(range(len(p10)))
    ax.set_xticklabels([mm[m] for m in p10["model"]])
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="grey", label="transfer drop: trained on V0, validated on V4 (uses the cues)"),
                       Patch(facecolor="grey", hatch="//", edgecolor="white", label="retrain drop: trained and validated on V4 (needs the cues)")],
              fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1)
    ax.set_ylim(0, 0.11)
    ax.set_ylabel("accuracy drop vs V0→V0 (5-fold CV, ±1 SD)")
    ax.set_title("Reliance vs necessity: how much accuracy the shortcuts carry", fontsize=9)
    ax.axhline(0, color="black", lw=0.8)
    common.save_fig(fig, "fig18_reliance_vs_necessity")
    print("figs 13, 14, 16, 17, 18 saved")


# ------------------------------------------------------------------ key_numbers
def job_keynumbers():
    p10 = T("p10_reliance_vs_necessity")
    p9s = T("p9_lr_matched_summary").set_index("config")
    p11 = T("p11_grid_edge")
    p12 = T("p12_summary")
    rows = [("P9: LR_matched - FINAL_LR (CV, train V0 / eval V0)",
             float(p9s.loc["LR_matched - FINAL_LR (train V0, eval V0)", "accuracy_mean"]), "p9_lr_matched_summary")]
    for _, r_ in p10.iterrows():
        rows.append((f"P10: {r_['model']} retrain({r_['retrain_text']}) transfer drop - retrain drop",
                     r_["transfer_drop_mean"] - r_["retrain_drop_mean"], "p10_reliance_vs_necessity"))
    for _, r_ in p11.iterrows():
        rows.append((f"P11: {r_['model_new']} - {r_['original_best']} (CV)", r_["acc_new_mean"] - r_["acc_original_mean"], "p11_grid_edge"))
    best = p12.loc[p12["val_accuracy_mean"].idxmax()]
    rows.append(("P12: TextCNN CV at E* - FINAL_LR CV (L2|C=10)",
                 best["val_accuracy_mean"] - T("e5_path_summary").set_index("config").loc["L2|C=10", "accuracy_mean"], "p12_summary, e5_path_summary"))
    kn = T("key_numbers")
    kn = kn[~kn["name"].str.startswith(tuple(f"P{i}:" for i in range(8, 14)))]
    add = pd.DataFrame(rows, columns=["name", "value", "source_tables"])
    add["value"] = add["value"].astype(float).round(4)
    common.save_table(pd.concat([kn, add], ignore_index=True), "key_numbers")
    print(add.to_string(index=False))


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    assert "--jobs" in sys.argv, __doc__
    for j in sys.argv[sys.argv.index("--jobs") + 1].split(","):
        t0 = time.perf_counter()
        {"p8": job_p8, "p9_lr": job_p9_lr, "p9_assemble": job_p9_assemble, "p10": job_p10, "p11": job_p11,
         "p13": job_p13, "figs": job_figs, "keynumbers": job_keynumbers}[j]()
        common.record_runtime(f"s18_posthoc3[{j}]", time.perf_counter() - t0)
        print(f"  {j}: {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
