# -*- coding: utf-8 -*-
"""Z 阶段：任务点 1 规划的补全（CPU 部分）。预注册计划：outputs/plan_fill/z_plan.md（SHA256 见 outputs/logs/z_plan.sha256）。
本脚本不调用 load_test()；Z6 只读取 news_clean.csv 的正文计算相似度（不做预测），以及已有的测试预测文件。
  --job z0        任务点 1 数字与本项目实测口径对照 → z0_facts（读 news.csv，只读）
  --job z6        近重复泄漏审计 → z6_neardup_pairs、z6_summary、z6_cv_compare、z6_test_subsets（base）
  --job z3prep    主题聚类与分折 → z3_clusters、z3_assign（base）
  --job z3lr      FINAL_LR 在主题折与原折上的折外预测 → plan_fill/z3_parts/lr_oof.csv（base）
  --job z3sum     汇总 Z3（需 s31 的 BERT 折外预测）→ z3_folds、z3_summary、fig31（base）
  --job z2        文体特征 + RF / XGBoost → z2_folds、z2_summary（CUMCM，需 xgboost）
  --job z5        情感差值一致性特征 → z5_summary、z5_decisions（base）
  --job z4        5×2cv → z4_5x2cv（base）
"""
from __future__ import annotations

import sys
import json
import time
import hashlib
import argparse
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import config
import common

PF = config.OUT_DIR / "plan_fill"
ZPARTS = PF / "z3_parts"
SEED = 42
TOK = common._TOK


def log(*a):
    print(*a, flush=True)


def zsave(df: pd.DataFrame, name: str) -> Path:
    PF.mkdir(parents=True, exist_ok=True)
    p = PF / f"{name}.csv"
    df.to_csv(p, index=False, encoding="utf-8", lineterminator="\n")
    return p


def zrun(stage: str, seconds: float) -> None:
    p = PF / "z_runtime.csv"
    row = pd.DataFrame([{"stage": stage, "seconds": round(float(seconds), 1),
                         "finished_at": pd.Timestamp.now().isoformat(timespec="seconds"),
                         "python": sys.version.split()[0]}])
    if p.exists():
        old = common.read_csv(p)
        row = pd.concat([old[old.stage != stage], row], ignore_index=True)
    zsave(row, "z_runtime")


def check_plan():
    line = (config.LOG_DIR / "z_plan.sha256").read_text(encoding="utf-8").split()
    actual = hashlib.sha256((PF / "z_plan.md").read_bytes()).hexdigest()
    assert line[0] == actual, "z_plan.md changed after registration"


def lr(C):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=C, **config.LR_KW)


def final_lr_parts():
    """FINAL_LR：f_best.json 的特征（正文 char_wb 3–5，max_features 20000）+ LR（C = c_best，L2）。"""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    fcfg = json.load(open(config.OUT_DIR / "f_best.json", encoding="utf-8"))
    C = float(json.load(open(config.OUT_DIR / "c_best.json", encoding="utf-8"))["C_best"])
    kw = dict(fcfg["vectorizer"])
    kw["ngram_range"] = tuple(kw["ngram_range"])
    return (lambda: TfidfVectorizer(**kw)), (lambda: LogisticRegression(C=C, penalty="l2", **config.LR_KW)), fcfg["field"]


def with_folds(dev: pd.DataFrame, folds: np.ndarray, groups: np.ndarray | None = None) -> pd.DataFrame:
    d = dev.copy()
    d["cv_fold"] = np.asarray(folds)
    if groups is not None:
        d["group_id"] = np.asarray(groups)
    return d


def run_final_lr(d: pd.DataFrame, exp: str):
    from sklearn.exceptions import ConvergenceWarning
    mk_vec, mk_clf, field = final_lr_parts()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return common.cv_evaluate(d, common.full_text(d, field=field), mk_vec, {"FINAL_LR": mk_clf}, exp, return_oof=True)


def run_b2(d: pd.DataFrame, exp: str):
    from sklearn.feature_extraction.text import TfidfVectorizer
    return common.cv_evaluate(d, common.full_text(d), lambda: TfidfVectorizer(**config.REF_TFIDF),
                              {"B2_REF_LR_C1": lambda: lr(1.0)}, exp, return_oof=True)


def union_find(n: int, pairs) -> np.ndarray:
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return pd.factorize(pd.Series([find(i) for i in range(n)]))[0]


# ------------------------------------------------------------------ Z0
def job_z0():
    t0 = time.perf_counter()
    raw = pd.read_csv(config.RAW_CSV, keep_default_na=False, encoding="utf-8")
    raw = raw.rename(columns={raw.columns[0]: "orig_id"})
    clean = common.read_csv(config.DATA_DIR / "news_clean.csv")
    ne = raw[raw["text"].str.strip().str.len() > 0]
    rows = []

    def add(item, task1, value, scope, note=""):
        rows.append({"item": item, "task1_value": task1, "measured_value": value, "measured_scope": scope, "note": note})
    add("blank_text_rows", "36", int(len(raw) - len(ne)), "news.csv, text empty after strip")
    add("exact_dup_extra_copies_raw_text", "240", int(ne["text"].duplicated().sum()), "non-blank rows, identical raw text")
    add("exact_dup_rows_keep_false_raw_text", "308", int(ne["text"].duplicated(keep=False).sum()), "non-blank rows, identical raw text")
    norm = ne["text"].map(lambda s: " ".join(s.lower().split()))
    add("exact_dup_extra_copies_normalized", "240", int(norm.duplicated().sum()), "non-blank rows, lowercase + whitespace normalized (project rule)")
    for lab in ("FAKE", "REAL"):
        add(f"median_body_words_{lab}_raw_split", "421" if lab == "FAKE" else "771",
            float(raw.loc[raw.label == lab, "text"].map(lambda s: len(s.split())).median()), "news.csv all rows, whitespace split")
        add(f"median_body_words_{lab}_clean_tok", "421" if lab == "FAKE" else "771",
            float(clean.loc[clean.label == lab, "n_tok"].median()), "clean 6058, regex tokens [a-z0-9']+")
    w = clean["text"].map(lambda s: len(s.split()))
    add("share_over_512_estimate_1p3_words", "0.66", round(float((w * 1.3 > 512).mean()), 4), "clean 6058, words x 1.3 > 512 (task-1 estimate rule)")
    add("share_over_510_distilbert_tokens", "0.66", round(1 - 0.3085, 4), "clean 6058, title + '. ' + text DistilBERT tokens > 510",
        "_eval_scripts/out/news_design_facts_v2.txt: share <= 510 = 0.3085")
    for name, pat in (("html_tag_any", r"<[^>]+>"), ("html_b_em_a", r"<b>|<em>|<a href")):
        for scope, d in (("raw", raw), ("clean", clean)):
            m = d["text"].str.contains(pat, regex=True)
            add(f"{name}_FAKE_{scope}", "19" if name == "html_b_em_a" else "", int((m & (d.label == "FAKE")).sum()),
                f"{scope} rows, text matches {pat}", f"REAL {int((m & (d.label == 'REAL')).sum())}")
    for name, pat, t1 in (("cnn_paren", r"\(CNN\)", "REAL 290 / FAKE 4"), ("http_link", r"http", "FAKE 286 / REAL 9")):
        for scope, d in (("raw", raw), ("clean", clean)):
            m = d["text"].str.contains(pat, regex=True)
            add(f"{name}_{scope}", t1, f"REAL {int((m & (d.label == 'REAL')).sum())} / FAKE {int((m & (d.label == 'FAKE')).sum())}",
                f"{scope} rows, text matches {pat}")
    # 任务点 1 的四个探针（未去重、普通分层划分的初步结果；本项目不重跑，只记录其数值与最接近的对照）
    for item, t1, ref in (("probe_surface11_RF", "0.886", "z2_summary: RF, 11 style features (grouped and plain stratified CV)"),
                          ("probe_first20words_tfidf", "0.887", "e6_summary: truncate:50 (FINAL_LR, first 50 words)"),
                          ("probe_tfidf_linearsvc", "0.944", "e3_summary: LinearSVC C=10 on REF features"),
                          ("probe_after_web_cleaning", "0.943", "e6_summary: same:V2 (FINAL_LR retrained on V2 text)")):
        add(item, t1, "", "task-1 probe: TF-IDF / RF, no dedup, plain stratified 5-fold", ref)
    out = pd.DataFrame(rows)
    zsave(out, "z0_facts")
    zrun("s30[z0]", time.perf_counter() - t0)
    with pd.option_context("display.width", 250, "display.max_colwidth", 70):
        log(out.to_string(index=False))


# ------------------------------------------------------------------ Z6
def job_z6():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.model_selection import StratifiedGroupKFold
    check_plan()
    t0 = time.perf_counter()
    common.verify_splits_md5()
    clean = common.read_csv(config.DATA_DIR / "news_clean.csv")
    sp = common.read_csv(config.DATA_DIR / "splits.csv")
    allr = clean[["row_id", "label", "y", "group_id", "text"]].merge(sp, on="row_id", validate="one_to_one")
    assert len(allr) == 6058
    X = TfidfVectorizer(**config.REF_TFIDF).fit_transform(allr["text"])        # 无监督，只用于找近邻
    n = X.shape[0]
    pairs, nn = [], np.zeros(n)
    for s in range(0, n, 500):
        S = (X[s:s + 500] @ X.T).toarray()
        for i in range(S.shape[0]):
            S[i, s + i] = -1.0
        nn[s:s + 500] = S.max(axis=1)
        ii, jj = np.where(S >= 0.9)
        keep = jj > ii + s
        pairs += [(int(a + s), int(b), float(S[a, b])) for a, b in zip(ii[keep], jj[keep])]
    P = pd.DataFrame(pairs, columns=["i", "j", "cosine"])
    rid, spl, fold = allr["row_id"].to_numpy(), allr["split"].to_numpy(), allr["cv_fold"].to_numpy()
    gid, lab = allr["group_id"].to_numpy(), allr["label"].to_numpy()
    P["row_id_a"], P["row_id_b"] = rid[P.i], rid[P.j]
    sa, sb = spl[P.i], spl[P.j]
    same_g = gid[P.i] == gid[P.j]
    cat = np.where(same_g, "same group",
          np.where((sa == "dev") & (sb == "dev") & (fold[P.i] != fold[P.j]), "dev-dev, different CV fold",
          np.where((sa == "dev") & (sb == "dev"), "dev-dev, same CV fold, different group",
          np.where((sa == "test") & (sb == "test"), "test-test, different group", "dev-test"))))
    P["category"] = cat
    P["same_label"] = lab[P.i] == lab[P.j]
    pairs_out = P[["row_id_a", "row_id_b", "cosine", "category", "same_label"]].copy()
    pairs_out["cosine"] = pairs_out["cosine"].round(6)
    zsave(pairs_out, "z6_neardup_pairs")

    n_test = int((spl == "test").sum())
    summ = [{"item": "documents (clean)", "value": n}, {"item": "test documents", "value": n_test},
            {"item": "near-duplicate pairs (cosine >= 0.9)", "value": len(P)},
            {"item": "documents whose nearest neighbour has cosine >= 0.9", "value": int((nn >= 0.9).sum())},
            {"item": "documents in at least one near-duplicate pair", "value": int(len(set(P.i) | set(P.j)))}]
    for c in ["same group", "dev-dev, different CV fold", "dev-dev, same CV fold, different group", "dev-test",
              "test-test, different group"]:
        m = P.category == c
        summ.append({"item": f"pairs: {c}", "value": int(m.sum()),
                     "same_label_share": round(float(P.loc[m, "same_label"].mean()), 4) if m.any() else np.nan})
    dt = P[P.category == "dev-test"]
    test_idx = set(np.where(spl == "test")[0])
    test_with = sorted({i for i in set(dt.i) | set(dt.j) if i in test_idx})
    summ.append({"item": "test documents with a near-duplicate in dev", "value": len(test_with),
                 "same_label_share": round(float(dt["same_label"].mean()), 4) if len(dt) else np.nan})
    summ.append({"item": "dev-test pairs as share of test set", "value": round(len(dt) / n_test, 5)})

    # ---- (a) CV：开发集内的近重复对与原 group_id 合并，按原算法重新分 5 折
    dev = common.load_dev()
    pos = {r: k for k, r in enumerate(dev["row_id"])}
    dd = P[(sa == "dev") & (sb == "dev")]
    g0 = dev["group_id"].to_numpy()
    first = pd.Series(np.arange(len(dev))).groupby(g0).transform("first").to_numpy()
    links = [(int(i), int(f)) for i, f in enumerate(first)] + [(pos[a], pos[b]) for a, b in zip(rid[dd.i], rid[dd.j])]
    newg = union_find(len(dev), links)
    sg = StratifiedGroupKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=config.SEED)
    newf = np.full(len(dev), -1)
    for k, (_, va) in enumerate(sg.split(np.zeros(len(dev)), dev["y"].to_numpy(), newg)):
        newf[va] = k
    assert (newf >= 0).all()
    summ.append({"item": "dev groups: original / after merging near-duplicates", "value": f"{len(set(g0))} / {len(set(newg))}"})
    summ.append({"item": "merged dev groups with mixed labels", "value": int((pd.Series(dev['y'].to_numpy()).groupby(newg).nunique() > 1).sum())})
    summ.append({"item": "dev samples whose CV fold changed", "value": int((newf != dev["cv_fold"].to_numpy()).sum())})
    d_old = dev
    d_new = with_folds(dev, newf, newg)
    rows, oofs = [], {}
    for name, d in (("original folds", d_old), ("near-duplicate-merged folds", d_new)):
        for runner in (run_final_lr, run_b2):
            f, o = runner(d, "Z6")
            f["folds"] = name
            rows.append(f)
            oofs[(name, f.config.iloc[0])] = o
    F = pd.concat(rows, ignore_index=True)
    # 原折结果须与已存表一致
    e6 = common.read_csv(config.TABLE_DIR / "e6_folds.csv")
    e6v = e6[e6.config == "same:V0"].sort_values("fold")["accuracy"].to_numpy()
    mine = F[(F.folds == "original folds") & (F.config == "FINAL_LR")].sort_values("fold")["accuracy"].to_numpy()
    assert np.allclose(e6v, mine, atol=1e-12), (e6v, mine)
    e1 = common.read_csv(config.TABLE_DIR / "e1_folds.csv")
    e1v = e1[e1.config == "B2_REF_LR_C1"].sort_values("fold")["accuracy"].to_numpy()
    mine = F[(F.folds == "original folds") & (F.config == "B2_REF_LR_C1")].sort_values("fold")["accuracy"].to_numpy()
    assert np.allclose(e1v, mine, atol=1e-12), (e1v, mine)
    cmp = []
    for cfg in ("FINAL_LR", "B2_REF_LR_C1"):
        a = F[(F.folds == "original folds") & (F.config == cfg)]
        b = F[(F.folds == "near-duplicate-merged folds") & (F.config == cfg)]
        cmp.append({"model": cfg, "acc_original": a.accuracy.mean(), "sd_original": a.accuracy.std(ddof=1),
                    "acc_merged": b.accuracy.mean(), "sd_merged": b.accuracy.std(ddof=1),
                    "delta_merged_minus_original": b.accuracy.mean() - a.accuracy.mean(),
                    "f1_original": a.f1_macro.mean(), "f1_merged": b.f1_macro.mean(),
                    "within_0.005": bool(abs(b.accuracy.mean() - a.accuracy.mean()) <= 0.005)})
        # 描述：原折下，有跨折近重复伙伴的开发样本与其他样本的折外准确率
        o = oofs[("original folds", cfg)].set_index("row_id")
        cross = dd[fold[dd.i] != fold[dd.j]]
        part = set(rid[cross.i]) | set(rid[cross.j])
        m = o.index.isin(part)
        corr = (o["y_pred"] == o["y_true"]).to_numpy()
        cmp[-1].update({"n_dev_with_crossfold_partner": int(m.sum()),
                        "oof_acc_with_crossfold_partner": float(corr[m].mean()) if m.any() else np.nan,
                        "oof_acc_others": float(corr[~m].mean())})
    C = pd.DataFrame(cmp)
    zsave(F[["folds", "config", "fold", "accuracy", "f1_macro", "roc_auc", "n_train", "n_val"]].rename(columns={"config": "model"}), "z6_cv_folds")
    zsave(C, "z6_cv_compare")

    # ---- (b) 测试：已有测试预测，按"在开发集中有近重复"分组
    tw = set(rid[test_with])
    preds = []
    ft = common.read_csv(config.TABLE_DIR / "final_test_predictions.csv")
    ft = ft[ft.name == "FINAL_LR"]
    preds.append(("FINAL_LR", "-", ft))
    f3 = common.read_csv(config.OUT_DIR / "final" / "f3_predictions.csv")
    for s, g in f3[(f3.model == "STD") & (f3.test_text == "V0")].groupby("seed"):
        preds.append(("STD", str(s), g))
    op = common.read_csv(config.OUT_DIR / "opt" / "o_predictions.csv")
    for s, g in op[(op.model == "DETECTOR") & (op.input == "V0")].groupby("seed"):
        preds.append(("detector", str(s), g))
    trs = []
    for model, seed, g in preds:
        assert len(g) == n_test and g.row_id.nunique() == n_test
        m = g.row_id.isin(tw).to_numpy()
        c = (g.y_pred.astype(int) == g.y_true.astype(int)).to_numpy()
        trs.append({"model": model, "seed": seed, "n_with_neardup_in_dev": int(m.sum()),
                    "acc_with_neardup_in_dev": float(c[m].mean()) if m.any() else np.nan,
                    "n_without": int((~m).sum()), "acc_without": float(c[~m].mean()), "acc_all": float(c.mean())})
    T = pd.DataFrame(trs)
    agg = T.groupby("model", sort=False).agg(n_with=("n_with_neardup_in_dev", "first"), acc_with=("acc_with_neardup_in_dev", "mean"),
                                              n_without=("n_without", "first"), acc_without=("acc_without", "mean"),
                                              acc_all=("acc_all", "mean")).reset_index()
    agg["seed"] = "mean"
    T = pd.concat([T, agg.rename(columns={"n_with": "n_with_neardup_in_dev", "acc_with": "acc_with_neardup_in_dev"})], ignore_index=True)
    zsave(T, "z6_test_subsets")

    ok_pairs = len(dt) <= 0.01 * n_test
    ok_cv = bool(C["within_0.005"].all())
    verdict = ("near-duplicate leakage negligible" if ok_pairs and ok_cv
               else "report effect size and add to limitations")
    summ.append({"item": "rule: dev-test pairs <= 1% of test", "value": bool(ok_pairs)})
    summ.append({"item": "rule: |CV change| <= 0.005 for FINAL_LR and B2", "value": ok_cv})
    summ.append({"item": "preregistered interpretation", "value": verdict})
    S = pd.DataFrame(summ)
    zsave(S, "z6_summary")
    zrun("s30[z6]", time.perf_counter() - t0)
    with pd.option_context("display.width", 250):
        log(S.to_string(index=False))
        log(C.round(5).to_string(index=False))
        log(T.round(4).to_string(index=False))


# ------------------------------------------------------------------ Z3
def job_z3prep():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import Normalizer
    from sklearn.cluster import KMeans
    check_plan()
    t0 = time.perf_counter()
    dev = common.load_dev()
    vec = TfidfVectorizer(**config.REF_TFIDF)
    X = vec.fit_transform(common.full_text(dev))
    Z = TruncatedSVD(100, random_state=SEED).fit_transform(X)
    Z = Normalizer().fit_transform(Z)
    km = KMeans(n_clusters=10, random_state=SEED, n_init=10).fit(Z)
    doc_c = km.labels_
    # 以 group_id 为单位：同组取多数簇（平票取编号小的簇）
    g = pd.DataFrame({"group_id": dev["group_id"], "c": doc_c})
    maj = g.groupby("group_id")["c"].agg(lambda s: s.value_counts().sort_index().idxmax())
    cl = dev["group_id"].map(maj).to_numpy()
    sizes = pd.Series(cl).value_counts()
    order = sorted(sizes.index, key=lambda c: (-sizes[c], c))
    fold_n = [0] * config.N_FOLDS
    c2f = {}
    for c in order:
        k = min(range(config.N_FOLDS), key=lambda f: (fold_n[f], f))
        c2f[c] = k
        fold_n[k] += int(sizes[c])
    tf = np.array([c2f[c] for c in cl])
    names = vec.get_feature_names_out()
    rows = []
    for c in sorted(sizes.index):
        m = cl == c
        cen = np.asarray(X[m].mean(axis=0)).ravel()
        top = names[np.argsort(-cen)[:10]]
        rows.append({"cluster": int(c), "n": int(m.sum()), "fake_share": round(float(dev.y[m].mean()), 4),
                     "topic_fold": int(c2f[c]), "top_terms": " ".join(top),
                     "docs_moved_by_group_majority": int((doc_c[m] != c).sum())})
    CL = pd.DataFrame(rows)
    zsave(CL, "z3_clusters")
    zsave(pd.DataFrame({"row_id": dev.row_id, "group_id": dev.group_id, "cluster": cl, "topic_fold": tf,
                        "orig_cv_fold": dev.cv_fold}), "z3_assign")
    zrun("s30[z3prep]", time.perf_counter() - t0)
    log(CL.to_string(index=False))
    log("fold sizes:", fold_n, " fake share by topic fold:",
        [round(float(dev.y[tf == k].mean()), 3) for k in range(config.N_FOLDS)])


def topic_dev():
    dev = common.load_dev()
    a = common.read_csv(PF / "z3_assign.csv").set_index("row_id").loc[dev.row_id]
    assert (a["group_id"].to_numpy() == dev["group_id"].to_numpy()).all()
    return dev, a["topic_fold"].to_numpy(), a["cluster"].to_numpy()


def job_z3lr():
    check_plan()
    t0 = time.perf_counter()
    ZPARTS.mkdir(parents=True, exist_ok=True)
    dev, tf, cl = topic_dev()
    out = []
    for name, d in (("original", dev), ("topic", with_folds(dev, tf))):
        f, o = run_final_lr(d, "Z3")
        o["split"] = name
        o["fold"] = d.set_index("row_id").loc[o.row_id, "cv_fold"].to_numpy()
        out.append(o)
    O = pd.concat(out, ignore_index=True)
    O = O.rename(columns={"y_score": "score"})
    O["model"] = "FINAL_LR"
    O["input"] = "V0"
    O[["model", "input", "split", "fold", "row_id", "y_true", "y_pred", "score"]].to_csv(ZPARTS / "lr_oof.csv", index=False, encoding="utf-8")
    zrun("s30[z3lr]", time.perf_counter() - t0)
    log(O.groupby("split").apply(lambda g: (g.y_pred == g.y_true).mean()))


def job_z3sum():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
    check_plan()
    t0 = time.perf_counter()
    dev, tf, cl = topic_dev()
    parts = [common.read_csv(ZPARTS / "lr_oof.csv")]
    for f in sorted(ZPARTS.glob("bert_*_oof.csv")):
        parts.append(common.read_csv(f))
    O = pd.concat(parts, ignore_index=True)
    # 原分组 CV 的 BERT 折外预测（已有）
    p4 = common.read_csv(config.TABLE_DIR / "p4_bert_oof.csv")
    t3 = p4[(p4.config == "T3cv") & (p4.eval_text == "V0")]
    O = pd.concat([O, pd.DataFrame({"model": "STD", "input": "V0", "split": "original", "fold": t3.fold, "row_id": t3.row_id,
                                    "y_true": t3.y_true, "y_pred": t3.y_pred, "score": t3.y_score})], ignore_index=True)
    o1 = common.read_csv(config.OUT_DIR / "opt" / "o1_oof.csv")
    for inp in ("V0", "MQ"):
        p6 = o1[(o1.scheme == "P6") & (o1.input == inp)]
        O = pd.concat([O, pd.DataFrame({"model": "detector", "input": inp, "split": "original", "fold": p6.fold, "row_id": p6.row_id,
                                        "y_true": p6.y_true, "y_pred": p6.y_pred, "score": p6.p_fake})], ignore_index=True)
    O["cluster"] = pd.Series(cl, index=dev.row_id).loc[O.row_id].to_numpy()
    rows = []
    for (m, inp, s, k), g in O.groupby(["model", "input", "split", "fold"], sort=False):
        yt, yp = g.y_true.astype(int), g.y_pred.astype(int)
        rows.append({"model": m, "input": inp, "split": s, "fold": int(k), "n": len(g), "fake_share": float(yt.mean()),
                     "accuracy": accuracy_score(yt, yp), "f1_macro": f1_score(yt, yp, average="macro"),
                     "balanced_accuracy": balanced_accuracy_score(yt, yp)})
    FO = pd.DataFrame(rows)
    zsave(FO, "z3_folds")
    S = []
    for (m, inp, s), g in FO.groupby(["model", "input", "split"], sort=False):
        S.append({"model": m, "input": inp, "split": s, "n_folds": len(g),
                  "accuracy_mean": g.accuracy.mean(), "accuracy_sd": g.accuracy.std(ddof=1),
                  "f1_macro_mean": g.f1_macro.mean(), "balanced_accuracy_mean": g.balanced_accuracy.mean(),
                  "accuracy_min_fold": g.accuracy.min()})
    S = pd.DataFrame(S)
    S0 = S[S.split == "original"].set_index(["model", "input"])
    S["accuracy_drop_vs_original"] = [S0.loc[(r.model, r.input), "accuracy_mean"] - r.accuracy_mean if r.split == "topic" else np.nan
                                      for r in S.itertuples()]
    # 每簇（作为验证集时）的准确率
    per = []
    for (m, inp), g in O[O.split == "topic"].groupby(["model", "input"], sort=False):
        for c, gc in g.groupby("cluster"):
            per.append({"model": m, "input": inp, "split": "topic", "cluster": int(c), "n": len(gc),
                        "accuracy": float((gc.y_pred.astype(int) == gc.y_true.astype(int)).mean())})
        for c, gc in O[(O.split == "original") & (O.model == m) & (O.input == inp)].groupby("cluster"):
            per.append({"model": m, "input": inp, "split": "original", "cluster": int(c), "n": len(gc),
                        "accuracy": float((gc.y_pred.astype(int) == gc.y_true.astype(int)).mean())})
    PC = pd.DataFrame(per)
    out = pd.concat([S.assign(table="summary"), PC.assign(table="per_cluster")], ignore_index=True)
    zsave(out, "z3_summary")
    # fig31：各模型原分组 CV 与主题划分的准确率；每簇准确率
    CL = common.read_csv(PF / "z3_clusters.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.6]})
    ax = axes[0]
    keys = [("FINAL_LR", "V0"), ("STD", "V0"), ("detector", "V0"), ("detector", "MQ")]
    keys = [k for k in keys if ((S.model == k[0]) & (S.input == k[1])).any()]
    x = np.arange(len(keys))
    for j, (s, col) in enumerate((("original", "#4f81bd"), ("topic", "#c0504d"))):
        v = [S[(S.model == m) & (S.input == i) & (S.split == s)] for m, i in keys]
        ax.bar(x + (j - 0.5) * 0.38, [r.accuracy_mean.iloc[0] if len(r) else np.nan for r in v], 0.38,
               yerr=[r.accuracy_sd.iloc[0] if len(r) else 0 for r in v], capsize=2, color=col,
               label="grouped CV (original)" if s == "original" else "topic-cluster folds")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{m}\n({i})" for m, i in keys], fontsize=8)
    ax.set_ylim(0.75, 1.0)
    ax.set_ylabel("5-fold accuracy (mean ± SD)")
    ax.set_title("(a) Original grouped CV vs topic-cluster split", fontsize=9)
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(axis="y", alpha=0.3)
    ax = axes[1]
    cls = CL.sort_values("cluster")
    xc = np.arange(len(cls))
    w = 0.8 / len(keys)
    cols = ["#7f7f7f", "#4f81bd", "#c0504d", "#f4b183"]
    for j, (m, i) in enumerate(keys):
        v = PC[(PC.model == m) & (PC.input == i) & (PC.split == "topic")].set_index("cluster").reindex(cls.cluster)
        ax.bar(xc + (j - (len(keys) - 1) / 2) * w, v.accuracy, w, color=cols[j], label=f"{m} ({i})")
    ax.set_xticks(xc)
    ax.set_xticklabels([f"C{c}\n{t.split()[0]}\n{t.split()[1]}\nn={n}\nF={f:.2f}" for c, t, n, f in
                        zip(cls.cluster, cls.top_terms, cls.n, cls.fake_share)], fontsize=6.5)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("accuracy when the cluster is held out")
    ax.set_title("(b) Per-cluster accuracy under the topic split (F = FAKE share)", fontsize=9)
    ax.legend(fontsize=7, ncol=2, loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    common.save_fig(fig, "fig31_topic_split")
    zrun("s30[z3sum]", time.perf_counter() - t0)
    with pd.option_context("display.width", 250):
        log(S.round(4).to_string(index=False))
        log(PC.pivot_table(index="cluster", columns=["split", "model", "input"], values="accuracy").round(3).to_string())


# ------------------------------------------------------------------ Z2
Z2_FEATURES = ["log1p_body_words", "title_words", "body_upper_ratio", "title_upper_ratio", "body_excl_per_1k_words",
               "title_has_excl", "body_q_per_1k_words", "has_url", "has_dateline", "newlines_per_1k_chars", "mean_word_len"]
SOURCE_FEATURES = ["has_url", "has_dateline"]


def style11(df: pd.DataFrame) -> pd.DataFrame:
    import re
    text, title = df["text"].astype(str), df["title"].astype(str)
    n_tok = df["n_tok"].to_numpy()
    def ratio(s):
        a = sum(c.isalpha() for c in s)
        return sum(c.isupper() for c in s) / a if a else 0.0
    def mwl(s):
        t = TOK.findall(s.lower())
        return float(np.mean([len(w) for w in t])) if t else 0.0
    head = re.compile(config.MASK_V1_HEAD[0])
    F = pd.DataFrame({
        "log1p_body_words": np.log1p(n_tok),
        "title_words": title.map(lambda s: len(TOK.findall(s.lower()))).to_numpy(),
        "body_upper_ratio": text.map(ratio).to_numpy(),
        "title_upper_ratio": title.map(ratio).to_numpy(),
        "body_excl_per_1k_words": text.str.count("!").to_numpy() / np.maximum(n_tok, 1) * 1000,
        "title_has_excl": title.str.contains("!", regex=False).astype(int).to_numpy(),
        "body_q_per_1k_words": text.str.count(r"\?").to_numpy() / np.maximum(n_tok, 1) * 1000,
        "has_url": text.str.contains(config.URL_PATTERN, regex=True).astype(int).to_numpy(),
        "has_dateline": text.map(lambda s: bool(head.search(s))).astype(int).to_numpy(),
        "newlines_per_1k_chars": text.str.count("\n").to_numpy() / np.maximum(text.str.len().to_numpy(), 1) * 1000,
        "mean_word_len": text.map(mwl).to_numpy(),
    })
    assert list(F.columns) == Z2_FEATURES
    return F


def job_z2():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    import s03_baselines as s03
    check_plan()
    t0 = time.perf_counter()
    try:
        import xgboost
        booster = "XGBoost"
        def gbm(depth):
            return xgboost.XGBClassifier(max_depth=depth, learning_rate=0.1, n_estimators=300, random_state=SEED,
                                         tree_method="hist", n_jobs=8, eval_metric="logloss")
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier
        booster = "HistGradientBoosting"
        def gbm(depth):
            return HistGradientBoostingClassifier(max_depth=depth, learning_rate=0.1, max_iter=300, random_state=SEED)
    dev = common.load_dev()
    y = dev["y"].to_numpy()
    F11 = style11(dev)
    B1 = s03.style_features(dev)
    models = {"RF": lambda: RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
              f"{booster}_depth3": lambda: gbm(3), f"{booster}_depth6": lambda: gbm(6)}
    sets = {"11 style features": Z2_FEATURES, "9 features (no URL / dateline)": [c for c in Z2_FEATURES if c not in SOURCE_FEATURES]}
    rows = []

    def fit_eval(name, fs, mk, Xall, tr, va, k, split, scale=False):
        Xtr, Xva = Xall[tr], Xall[va]
        if scale:
            sc = StandardScaler().fit(Xtr)
            Xtr, Xva = sc.transform(Xtr), sc.transform(Xva)
        clf = mk()
        t1 = time.perf_counter()
        clf.fit(Xtr, y[tr])
        ft = time.perf_counter() - t1
        pred = clf.predict(Xva)
        rows.append({"split": split, "features": fs, "model": name, "fold": k, **common.compute_metrics(y[va], pred, common.score_of(clf, Xva) if not hasattr(clf, "predict_proba") else clf.predict_proba(Xva)[:, 1]),
                     "fit_time_s": round(ft, 3), "n_features": Xall.shape[1]})
    for k, tr, va in common.iter_folds(dev):
        fit_eval("B1 (6 features + LR)", "B1 6 style features", lambda: LogisticRegression(C=1.0, **config.LR_KW), B1, tr, va, k, "grouped CV", scale=True)
        for fs, cols in sets.items():
            for name, mk in models.items():
                fit_eval(name, fs, mk, F11[cols].to_numpy(float), tr, va, k, "grouped CV")
    skf = StratifiedKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=SEED)
    for k, (tr, va) in enumerate(skf.split(np.zeros(len(dev)), y)):
        fit_eval("RF", "11 style features", models["RF"], F11.to_numpy(float), tr, va, k, "plain stratified CV (not grouped)")
    FO = pd.DataFrame(rows)
    e1 = common.read_csv(config.TABLE_DIR / "e1_folds.csv")
    b1 = e1[e1.config == "B1_style6_LR"].sort_values("fold")["accuracy"].to_numpy()
    mine = FO[FO.model.str.startswith("B1")].sort_values("fold")["accuracy"].to_numpy()
    b1_same = bool(np.allclose(b1, mine, atol=1e-9))
    zsave(FO, "z2_folds")
    S = FO.groupby(["split", "features", "model"], sort=False).agg(
        n_folds=("fold", "size"), accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", lambda s: s.std(ddof=1)),
        f1_macro_mean=("f1_macro", "mean"), roc_auc_mean=("roc_auc", "mean"), fit_time_s_mean=("fit_time_s", "mean")).reset_index()
    S["booster"] = booster
    S["b1_matches_e1"] = b1_same
    zsave(S, "z2_summary")
    zrun("s30[z2]", time.perf_counter() - t0)
    with pd.option_context("display.width", 250):
        log(S.round(4).to_string(index=False))


# ------------------------------------------------------------------ Z5
VADER_PATH = config.ROOT / "external" / "vader" / "vader_lexicon.txt"
VADER_URL = "https://raw.githubusercontent.com/cjhutto/vaderSentiment/master/vaderSentiment/vader_lexicon.txt"
VADER_COMMIT = "44fc044cd877310ee8278a0eadf34bcd50d41d06"
NEGATE = {"aint", "arent", "cannot", "cant", "couldnt", "darent", "didnt", "doesnt", "ain't", "aren't", "can't", "couldn't",
          "daren't", "didn't", "doesn't", "dont", "hadnt", "hasnt", "havent", "isnt", "mightnt", "mustnt", "neither",
          "don't", "hadn't", "hasn't", "haven't", "isn't", "mightn't", "mustn't", "neednt", "needn't", "never", "none",
          "nope", "nor", "not", "nothing", "nowhere", "oughtnt", "shant", "shouldnt", "uhuh", "wasnt", "werent",
          "oughtn't", "shan't", "shouldn't", "uh-uh", "wasn't", "weren't", "without", "wont", "wouldnt", "won't",
          "wouldn't", "rarely", "seldom", "despite"}   # VADER 的 NEGATE 列表


def vader_lex():
    lex = {}
    for line in VADER_PATH.read_text(encoding="utf-8").splitlines():
        p = line.split("\t")
        if len(p) >= 2:
            lex[p[0]] = float(p[1])
    return lex


def sentiment(s: str, lex: dict) -> float:
    import re
    toks = re.findall(r"[a-z']+|[^\sa-z']+", s.lower().replace("’", "'"))
    vals = []
    for i, w in enumerate(toks):
        if w in lex:
            v = lex[w]
            prev = toks[max(0, i - 3):i]
            if any(p in NEGATE or p.endswith("n't") for p in prev):
                v *= -0.74
            vals.append(v)
    return float(np.mean(vals)) if vals else 0.0


def sent_feats(df, lex):
    t = df["title"].astype(str).map(lambda s: sentiment(s, lex)).to_numpy()
    b = df["text"].astype(str).map(lambda s: sentiment(s, lex)).to_numpy()
    return np.column_stack([t, b, np.abs(t - b)])


def job_z5():
    from scipy import sparse
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import StandardScaler
    check_plan()
    t0 = time.perf_counter()
    if not VADER_PATH.exists():
        log("VADER lexicon not available -> Z5 skipped")
        return
    lex = vader_lex()
    dev = common.load_dev()
    y = dev["y"].to_numpy()
    SF = sent_feats(dev, lex)
    C_e4 = float(json.load(open(config.OUT_DIR / "f_best.json", encoding="utf-8"))["C_used_in_E4"])
    rows = []
    for k, tr, va in common.iter_folds(dev):
        Ftr, Fva = common.consistency_features(dev.iloc[tr], dev.iloc[tr], dev.iloc[va])
        Str, Sva = SF[tr], SF[va]
        for name, (A, B) in {"B1c (2 consistency)": (Ftr, Fva),
                             "B1c + sentiment (5)": (np.hstack([Ftr, Str]), np.hstack([Fva, Sva]))}.items():
            sc = StandardScaler().fit(A)
            clf = lr(1.0).fit(sc.transform(A), y[tr])
            Xv = sc.transform(B)
            rows.append({"comparison": "B1c", "config": name, "fold": k,
                         **common.compute_metrics(y[va], clf.predict(Xv), clf.decision_function(Xv))})
        vec = TfidfVectorizer(**config.REF_TFIDF)
        Xtr = vec.fit_transform(common.full_text(dev.iloc[tr]))
        Xva = vec.transform(common.full_text(dev.iloc[va]))
        for name, (A, B) in {"E4 A4 (REF + 2 consistency)": (Ftr, Fva),
                             "E4 A4 + sentiment (REF + 5)": (np.hstack([Ftr, Str]), np.hstack([Fva, Sva]))}.items():
            sc = StandardScaler().fit(A)
            Mt = sparse.hstack([Xtr, sparse.csr_matrix(sc.transform(A))]).tocsr()
            Mv = sparse.hstack([Xva, sparse.csr_matrix(sc.transform(B))]).tocsr()
            clf = lr(C_e4).fit(Mt, y[tr])
            rows.append({"comparison": "E4 A4", "config": name, "fold": k,
                         **common.compute_metrics(y[va], clf.predict(Mv), clf.decision_function(Mv))})
    FO = pd.DataFrame(rows)
    e1 = common.read_csv(config.TABLE_DIR / "e1_folds.csv")
    e4 = common.read_csv(config.TABLE_DIR / "e4_folds.csv")
    chk_b1c = np.allclose(e1[e1.config == "B1c_consistency2_LR"].sort_values("fold").accuracy,
                          FO[FO.config == "B1c (2 consistency)"].sort_values("fold").accuracy, atol=1e-9)
    chk_a4 = np.allclose(e4[e4.config == "A:title+text+consistency"].sort_values("fold").accuracy,
                         FO[FO.config == "E4 A4 (REF + 2 consistency)"].sort_values("fold").accuracy, atol=1e-9)
    S = FO.groupby(["comparison", "config"], sort=False).agg(accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", lambda s: s.std(ddof=1)),
                                                             f1_macro_mean=("f1_macro", "mean"), roc_auc_mean=("roc_auc", "mean")).reset_index()
    sha = hashlib.sha256(VADER_PATH.read_bytes()).hexdigest()
    S["lexicon"] = f"VADER {VADER_URL} @ {VADER_COMMIT[:12]} sha256 {sha[:16]}..., {len(lex)} entries, MIT"
    S["original_reproduced"] = [bool(chk_b1c) if c == "B1c" else bool(chk_a4) for c in S.comparison]
    st = pd.DataFrame(SF, columns=["title_sent", "body_sent", "abs_diff"])
    st["label"] = dev["label"].to_numpy()
    desc = st.groupby("label")[["title_sent", "body_sent", "abs_diff"]].mean().reset_index()
    for r in desc.itertuples():
        S = pd.concat([S, pd.DataFrame([{"comparison": "feature means", "config": f"{r.label}: title / body / |diff|",
                                         "accuracy_mean": np.nan, "lexicon": f"{r.title_sent:.4f} / {r.body_sent:.4f} / {r.abs_diff:.4f}"}])],
                      ignore_index=True)
    zsave(S, "z5_summary")
    dec = []
    ratio = 0.25
    for comp, a, b in (("B1c", "B1c (2 consistency)", "B1c + sentiment (5)"),
                       ("E4 A4", "E4 A4 (REF + 2 consistency)", "E4 A4 + sentiment (REF + 5)")):
        r = common.paired_compare(FO.rename(columns={"config": "cfg"}), a, b, col="cfg")
        s2 = (r["se"] * np.sqrt(config.N_FOLDS)) ** 2
        se_c = float(np.sqrt((1 / config.N_FOLDS + ratio) * s2))
        dec.append({"comparison": comp, "cfg_a": a, "cfg_b": b, "d_mean": r["d_mean"], "se": r["se"], "b_wins": r["b_wins"],
                    "se_corrected": se_c, "b_wins_corrected": bool(r["d_mean"] >= 0.002 and r["d_mean"] > 2 * se_c)})
    D = pd.DataFrame(dec)
    zsave(D, "z5_decisions")
    zrun("s30[z5]", time.perf_counter() - t0)
    with pd.option_context("display.width", 250, "display.max_colwidth", 90):
        log(S.round(4).to_string(index=False))
        log(D.round(5).to_string(index=False))


# ------------------------------------------------------------------ Z4
def job_z4():
    from scipy import stats, sparse
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.svm import LinearSVC
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.preprocessing import StandardScaler
    check_plan()
    t0 = time.perf_counter()
    dev = common.load_dev()
    y, g = dev["y"].to_numpy(), dev["group_id"].to_numpy()
    e3 = {"LR": lambda: LogisticRegression(C=100.0, **config.LR_KW), "MultinomialNB": lambda: MultinomialNB(alpha=0.1),
          "LinearSVC": lambda: LinearSVC(C=10.0, random_state=SEED, max_iter=5000),
          "PassiveAggressive": lambda: PassiveAggressiveClassifier(C=0.01, random_state=SEED, max_iter=1000),
          "RandomForest": lambda: RandomForestClassifier(max_features="sqrt", random_state=SEED, n_jobs=-1),
          "kNN": lambda: KNeighborsClassifier(n_neighbors=5)}
    acc = {}   # (cfg, rep, fold) -> accuracy
    for rep, s in enumerate(range(42, 47)):
        sg = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=s)
        for j, (tr, va) in enumerate(sg.split(np.zeros(len(dev)), y, g)):
            assert not set(g[tr]) & set(g[va])
            d_tr, d_va = dev.iloc[tr], dev.iloc[va]
            vec = TfidfVectorizer(**config.REF_TFIDF)
            Xtr = vec.fit_transform(common.full_text(d_tr))
            Xva = vec.transform(common.full_text(d_va))
            for name, mk in e3.items():
                clf = mk().fit(Xtr, y[tr])
                acc[(f"E3:{name}", rep, j)] = float((clf.predict(Xva) == y[va]).mean())
            for fld in ("title", "text"):
                v = TfidfVectorizer(**config.REF_TFIDF)
                A = v.fit_transform(common.full_text(d_tr, field=fld))
                clf = LogisticRegression(C=100.0, **config.LR_KW).fit(A, y[tr])
                acc[(f"A:{fld}", rep, j)] = float((clf.predict(v.transform(common.full_text(d_va, field=fld))) == y[va]).mean())
            acc[("A:title+text", rep, j)] = acc[("E3:LR", rep, j)]
            Ftr, Fva = common.consistency_features(d_tr, d_tr, d_va)
            sc = StandardScaler().fit(Ftr)
            Mt = sparse.hstack([Xtr, sparse.csr_matrix(sc.transform(Ftr))]).tocsr()
            Mv = sparse.hstack([Xva, sparse.csr_matrix(sc.transform(Fva))]).tocsr()
            clf = LogisticRegression(C=100.0, **config.LR_KW).fit(Mt, y[tr])
            acc[("A:title+text+consistency", rep, j)] = float((clf.predict(Mv) == y[va]).mean())
        log(f"rep {rep} done ({time.perf_counter() - t0:.0f}s)")
    pairs = [("E3:LR", f"E3:{m}", "E3: LR vs " + m, "E3 (paired fold rule): " + ("no significant difference" if m in ("LinearSVC", "PassiveAggressive") else "LR significantly better"))
             for m in ("MultinomialNB", "LinearSVC", "PassiveAggressive", "RandomForest", "kNN")]
    pairs += [("A:title", "A:text", "E4 A: text vs title", "E4: text wins"),
              ("A:text", "A:title+text", "E4 A: title+text vs text", "E4: no gain"),
              ("A:title+text", "A:title+text+consistency", "E4 A: +consistency vs title+text", "E4: no gain")]
    rows = []
    for a, b, label, orig in pairs:
        p = np.array([[acc[(a, r, j)] - acc[(b, r, j)] for j in range(2)] for r in range(5)])   # 5 × 2
        pbar = p.mean(axis=1)
        s2 = ((p - pbar[:, None]) ** 2).sum(axis=1)
        t = p[0, 0] / np.sqrt(s2.mean())
        pt = 2 * stats.t.sf(abs(t), df=5)
        F = (p ** 2).sum() / (2 * s2.sum())
        pf = stats.f.sf(F, 10, 5)
        rows.append({"comparison": label, "cfg_a": a, "cfg_b": b, "acc_a_mean": np.mean([acc[(a, r, j)] for r in range(5) for j in range(2)]),
                     "acc_b_mean": np.mean([acc[(b, r, j)] for r in range(5) for j in range(2)]), "mean_diff_a_minus_b": p.mean(),
                     "t_5x2cv": t, "p_t": pt, "F_5x2cv": F, "p_F": pf, "sig_t_0.05": bool(pt < 0.05), "sig_F_0.05": bool(pf < 0.05),
                     "original_conclusion": orig})
    R = pd.DataFrame(rows)
    zsave(R, "z4_5x2cv")
    zrun("s30[z4]", time.perf_counter() - t0)
    with pd.option_context("display.width", 250):
        log(R.round(5).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=["z0", "z6", "z3prep", "z3lr", "z3sum", "z2", "z5", "z4"])
    a = ap.parse_args()
    globals()[f"job_{a.job}"]()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
