# -*- coding: utf-8 -*-
"""第二轮事后分析（设计冻结后新增，D13）：P3 LR 迁移下降分解、P6 配对比较 SE 校正、P7 分解图。
只用开发集 5 折分组 CV 与已有结果表；不调用 load_test()，不读测试集文本。
  --jobs p3_cache        掩码缓存 + 断言（Q / M / MQ / V4，开发集全部样本）
  --jobs p3_decomp       V0 训练，验证折上评估 V0 / Q / M / MQ / V4
  --jobs p3_retrain      MQ 训练 → MQ 验证
  --jobs p3_assemble     p3_ 表
  --jobs p6              p6_corrected_decisions（需 p4_t3_vs_t1）
  --jobs p7              fig13（需 p4_bert_decomp）
  --jobs keynumbers      追加 key_numbers（P3–P6）
"""
import sys
import re
import json
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

import config
import common

PART = config.OUT_DIR / "p_parts"
EVALS = ["V0", "Q", "M", "MQ", "V4"]
CURLY = re.compile(r"[“”‘’]")
STRAIGHT = re.compile(r"[\"']")
SPACE_PUNCT = re.compile(r"[ \t][,.;:!?]")
WS = re.compile(r"\s+")


def qmap(s):
    for k, v in config.QUOTE_MAP.items():
        s = s.replace(k, v)
    return s


def cache_path(v):
    return PART / f"masked_dev_{v}.csv"


def load_masked(dev, v):
    if v == "V0":
        return dev.copy()
    c = common.read_csv(cache_path(v)).set_index("row_id").loc[dev["row_id"]]
    d = dev.copy()
    d["title"], d["text"] = c["title"].to_numpy(), c["text"].to_numpy()
    return d


def lr(C):
    return LogisticRegression(C=float(C), penalty="l2", **config.LR_KW)


# ------------------------------------------------------------------ P3
def job_cache(dev):
    out = {}
    for v in ("Q", "M", "MQ", "V4"):
        out[v] = common.masked_df(dev, v)
    # 断言 0：跟踪版掩码链（quote=True）与 V4 逐字相同（证明 M 的掩码决定与 V4 一致）
    for col, body in (("title", False), ("text", True)):
        for s, v4 in zip(dev[col].astype(str), out["V4"][col]):
            assert common.mask_tracked(s, body, quote=True)[0] == v4, "tracked chain != V4"
    for col in ("title", "text"):
        for v in ("Q", "M", "MQ"):
            assert not out[v][col].str.contains("\x00", regex=False).any(), f"residual sentinel in {v}.{col}"
        strip = lambda x: WS.sub("", x)
        mq, m, v4 = out["MQ"][col].map(strip), out["M"][col].map(strip), out["V4"][col].map(strip)
        assert (mq.to_numpy() == v4.to_numpy()).all(), f"MQ != V4 after removing whitespace ({col})"
        assert (m.map(qmap).to_numpy() == v4.to_numpy()).all(), f"QUOTE_MAP(M) != V4 after removing whitespace ({col})"
    for v, d in out.items():
        d[["row_id", "title", "text"]].to_csv(cache_path(v), index=False, encoding="utf-8", lineterminator="\n")
    # 描述统计（p3_quote_stats）：V0 为题目要求；其余变体用于核对空格伪影是否已去掉
    rows = []
    for v in EVALS:
        d = dev if v == "V0" else out[v]
        t = d["text"].astype(str)
        L = t.str.len().clip(lower=1)
        cur = t.map(lambda s: len(CURLY.findall(s)))
        stra = t.map(lambda s: len(STRAIGHT.findall(s)))
        sp = t.map(lambda s: len(SPACE_PUNCT.findall(s)))
        for lab in ("FAKE", "REAL"):
            mk = (d["label"] == lab).to_numpy()
            rows.append({"variant": v, "label": lab, "n_docs": int(mk.sum()),
                         "share_docs_with_curly_quotes": round(float((cur[mk] > 0).mean()), 4),
                         "curly_quotes_per_1k_chars": round(float((cur[mk] / L[mk] * 1000).mean()), 4),
                         "straight_quotes_per_1k_chars": round(float((stra[mk] / L[mk] * 1000).mean()), 4),
                         "space_punct_per_1k_chars": round(float((sp[mk] / L[mk] * 1000).mean()), 4)})
    common.save_table(pd.DataFrame(rows), "p3_quote_stats")
    print("p3_cache: assertions passed for", len(dev), "dev samples (title + text)")


def job_decomp(dev, fcfg, C):
    texts = {v: load_masked(dev, v) for v in EVALS}
    y = dev["y"].to_numpy()
    rows, preds = [], []
    for k, tr, va in common.iter_folds(dev):
        _, mats = common.featurize(fcfg, dev.iloc[tr], [dev.iloc[tr]] + [(texts[v].iloc[va], "V0") for v in EVALS])
        Xtr, Xvs = mats[0], mats[1:]
        clf = lr(C).fit(Xtr, y[tr])
        for v, X in zip(EVALS, Xvs):
            pred, sc = clf.predict(X), clf.decision_function(X)
            rows.append({"exp_id": "P3", "config": "train:V0", "eval_text": v, "fold": k,
                         **common.compute_metrics(y[va], pred, sc), "n_train": len(tr), "n_val": len(va)})
            preds.append(pd.DataFrame({"row_id": dev["row_id"].to_numpy()[va], "fold": k, "eval_text": v,
                                       "y_true": y[va], "y_pred": pred, "y_score": sc}))
        print(f"  fold {k}: " + " ".join(f"{v} {r['accuracy']:.4f}" for v, r in zip(EVALS, rows[-5:])), flush=True)
    res = pd.DataFrame(rows)
    # 核对：V0 评估 = E5 L2|C=10；V4 评估 = E6 transfer:V0->V4
    e5 = common.read_csv(config.TABLE_DIR / "e5_path_folds.csv")
    e6 = common.read_csv(config.TABLE_DIR / "e6_folds.csv")
    chk = lambda a, b: np.allclose(a.sort_values("fold")["accuracy"].to_numpy(), b.sort_values("fold")["accuracy"].to_numpy(), atol=1e-12)
    assert chk(res[res.eval_text == "V0"], e5[e5.config == "L2|C=10"]), "P3 V0 != E5"
    assert chk(res[res.eval_text == "V4"], e6[e6.config == "transfer:V0->V4"]), "P3 V4 != E6 transfer"
    res.to_csv(PART / "p3_decomp_eval.csv", index=False)
    pd.concat(preds).to_csv(PART / "p3_oof.csv", index=False)


def job_retrain(dev, fcfg, C):
    d = load_masked(dev, "MQ")
    y = dev["y"].to_numpy()
    rows = []
    for k, tr, va in common.iter_folds(dev):
        _, (Xtr, Xva) = common.featurize(fcfg, d.iloc[tr], [d.iloc[tr], d.iloc[va]])
        clf = lr(C).fit(Xtr, y[tr])
        pred = clf.predict(Xva)
        rows.append({"exp_id": "P3", "config": "train:MQ", "eval_text": "MQ", "fold": k,
                     **common.compute_metrics(y[va], pred, clf.decision_function(Xva)), "n_train": len(tr), "n_val": len(va)})
    res = pd.DataFrame(rows)
    print(f"  same:MQ acc {res['accuracy'].mean():.4f} ± {res['accuracy'].std():.4f}")
    res.to_csv(PART / "p3_retrain.csv", index=False)


def decomposition(folds, label):
    """folds: 列 fold / eval_text / accuracy。分解定义写死（见任务说明）。"""
    a = folds.pivot(index="fold", columns="eval_text", values="accuracy")
    comp = {"content = acc(V0) - acc(M)": a["V0"] - a["M"],
            "quote = acc(V0) - acc(Q)": a["V0"] - a["Q"],
            "content+quote = acc(V0) - acc(MQ)": a["V0"] - a["MQ"],
            "artefact = acc(MQ) - acc(V4)": a["MQ"] - a["V4"],
            "total = acc(V0) - acc(V4)": a["V0"] - a["V4"]}
    rows = [{"model": label, "item": f"acc({v})", "kind": "accuracy", "mean": a[v].mean(), "std": a[v].std(ddof=1)}
            for v in [c for c in EVALS if c in a.columns]]
    rows += [{"model": label, "item": k, "kind": "drop", "mean": s.mean(), "std": s.std(ddof=1)} for k, s in comp.items()]
    return pd.DataFrame(rows)


def flips(oof, ref="V0", by=("eval_text",), label=""):
    base = oof[oof.eval_text == ref].set_index(["row_id"] + [b for b in by if b != "eval_text"])
    rows = []
    for v, d in oof.groupby("eval_text", sort=False):
        if v == ref:
            continue
        d = d.set_index(base.index.names).loc[base.index]
        pa, pb, yt = base["y_pred"].to_numpy(), d["y_pred"].to_numpy(), base["y_true"].to_numpy()
        f = pa != pb
        rows.append({"model": label, "eval_text": v, "n": len(yt), "n_flips": int(f.sum()),
                     "flips_pred_REAL_to_FAKE": int((f & (pa == 0)).sum()), "flips_pred_FAKE_to_REAL": int((f & (pa == 1)).sum()),
                     "flips_became_wrong": int((f & (pa == yt)).sum()), "flips_became_right": int((f & (pb == yt)).sum())})
    return pd.DataFrame(rows)


def job_assemble3():
    ev = common.read_csv(PART / "p3_decomp_eval.csv")
    rt = common.read_csv(PART / "p3_retrain.csv")
    common.save_table(pd.concat([ev, rt], ignore_index=True), "p3_decomp_folds")
    summ = decomposition(ev, "FINAL_LR (train V0)")
    summ = pd.concat([summ, pd.DataFrame([{"model": "FINAL config retrained on MQ", "item": "acc(same:MQ)",
                                           "kind": "accuracy", "mean": rt["accuracy"].mean(), "std": rt["accuracy"].std(ddof=1)}])],
                     ignore_index=True)
    summ[["mean", "std"]] = summ[["mean", "std"]].round(4)
    common.save_table(summ, "p3_decomp_summary")
    oof = common.read_csv(PART / "p3_oof.csv")
    fl = flips(oof, label="FINAL_LR (train V0)")
    common.save_table(fl, "p3_flip_direction")
    print(summ.to_string(index=False))
    print(fl.to_string(index=False))


# ------------------------------------------------------------------ P6
def job_p6():
    ns = common.load_dev()["cv_fold"].value_counts().sort_index()
    n = ns.sum()
    ratio = float(np.mean([ns[k] / (n - ns[k]) for k in ns.index]))
    K = config.N_FOLDS
    rows = []
    for src in ("e4_decisions", "e5_c_decisions", "p1_decisions", "p4_t3_vs_t1"):
        d = common.read_csv(config.TABLE_DIR / f"{src}.csv")
        for _, r in d.iterrows():
            s2 = (float(r["se"]) * np.sqrt(K)) ** 2          # se = s_d / sqrt(K)
            se_c = float(np.sqrt((1 / K + ratio) * s2))
            dm = float(r["d_mean"])
            win_c = bool(dm >= 0.002 and dm > 2 * se_c)
            win = str(r["b_wins"]).lower() == "true"
            rows.append({"source": src, "group": r.get("group", r.get("comparison", "")), "cfg_a": r["cfg_a"],
                         "cfg_b": r["cfg_b"], "d_mean": round(dm, 5), "se": round(float(r["se"]), 5),
                         "se_corrected": round(se_c, 5), "b_wins": win, "b_wins_corrected": win_c,
                         "changed": win != win_c})
    out = pd.DataFrame(rows)
    out.insert(0, "n_val_over_n_train_mean", round(ratio, 4))
    # 校正规则下顺序选择的结果（只作敏感性分析，不改变 F_best / C_best）
    def wins_c(folds, a, b):
        r = common.paired_compare(folds, a, b)
        s2 = (r["se"] * np.sqrt(K)) ** 2
        return r["d_mean"] >= 0.002 and r["d_mean"] > 2 * np.sqrt((1 / K + ratio) * s2)
    e4 = common.read_csv(config.TABLE_DIR / "e4_folds.csv")
    f_best = json.load(open(config.OUT_DIR / "f_best.json", encoding="utf-8"))
    import s06_features as s6
    implied = {}
    for g, cfgs in s6.GROUPS.items():
        names = [x[0] for x in cfgs]
        cur = names[0]
        for cand in names[1:]:
            if wins_c(e4[e4.group == g], cur, cand):
                cur = cand
        implied[g] = cur
    e5 = common.read_csv(config.TABLE_DIR / "e5_path_folds.csv")
    l2 = e5[e5.penalty == "L2"]
    names = [f"L2|C={c:.4g}" for c in sorted(l2["C"].unique())]
    means = l2.groupby("config")["accuracy"].mean()
    best = max(names, key=lambda c: means[c])
    chosen = best
    for j in range(names.index(best) - 1, -1, -1):
        if wins_c(l2, names[j], best):
            break
        chosen = names[j]
    imp = pd.DataFrame([{"what": f"E4 winner {g}", "original": f_best["winners"][g], "under_corrected_SE": implied[g]}
                        for g in s6.GROUPS] +
                       [{"what": "E5 C_best", "original": json.load(open(config.OUT_DIR / "c_best.json"))["config"],
                         "under_corrected_SE": chosen}])
    common.save_table(out, "p6_corrected_decisions")
    common.save_table(imp, "p6_implied_choices")
    print(out[["source", "cfg_a", "cfg_b", "d_mean", "se", "se_corrected", "b_wins", "b_wins_corrected", "changed"]].to_string(index=False))
    print(imp.to_string(index=False))


# ------------------------------------------------------------------ P7
def job_p7():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lr_ = common.read_csv(config.TABLE_DIR / "p3_decomp_summary.csv")
    bt = common.read_csv(config.TABLE_DIR / "p4_bert_decomp.csv")
    items = [("content = acc(V0) - acc(M)", "content cues\n(V0 - M)"), ("quote = acc(V0) - acc(Q)", "quote style\n(V0 - Q)"),
             ("artefact = acc(MQ) - acc(V4)", "spacing artefact\n(MQ - V4)"), ("total = acc(V0) - acc(V4)", "total\n(V0 - V4)")]
    series = [("TF-IDF + LR (FINAL)", lr_[lr_.model.str.startswith("FINAL_LR")], "#4f81bd"),
              ("DistilBERT T1 (head 510)", bt[bt.model == "T1cv"], "#c0504d"),
              ("DistilBERT T3 (head 128 + tail 382)", bt[bt.model == "T3cv"], "#f4b183")]
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.26
    for i, (name, d, col) in enumerate(series):
        d = d.set_index("item")
        m = [d.loc[k, "mean"] for k, _ in items]
        s = [d.loc[k, "std"] for k, _ in items]
        x = np.arange(len(items)) + (i - 1) * w
        ax.bar(x, m, w, yerr=s, capsize=3, color=col, label=name)
        for xi, mi in zip(x, m):
            ax.text(xi, mi + (0.004 if mi >= 0 else -0.007), f"{mi:.3f}", ha="center", fontsize=7)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylim(-0.018, ax.get_ylim()[1])
    ax.set_xticks(np.arange(len(items)))
    ax.set_xticklabels([b for _, b in items], fontsize=8)
    ax.set_ylabel("accuracy drop vs V0 (5-fold CV, mean ± std)")
    ax.set_title("Transfer-drop decomposition: model trained on V0, evaluated on modified validation text", fontsize=9)
    ax.legend(fontsize=8)
    common.save_fig(fig, "fig13_transfer_decomposition")
    print("fig13 saved")


# ------------------------------------------------------------------ key_numbers
def job_keynumbers():
    l3 = common.read_csv(config.TABLE_DIR / "p3_decomp_summary.csv").set_index("item")["mean"]
    b4 = common.read_csv(config.TABLE_DIR / "p4_bert_decomp.csv")
    t1 = b4[b4.model == "T1cv"].set_index("item")["mean"]
    t3 = b4[b4.model == "T3cv"].set_index("item")["mean"]
    p5 = common.read_csv(config.TABLE_DIR / "p5_summary.csv")
    e5 = common.read_csv(config.TABLE_DIR / "e5_path_summary.csv").set_index("config")["accuracy_mean"]
    p5best = p5.loc[p5["val_accuracy_mean"].idxmax()]
    e9 = common.read_csv(config.TABLE_DIR / "e9_summary.csv")
    rows = [
        ("P3: LR content+quote - (content + quote) [interaction]",
         l3["content+quote = acc(V0) - acc(MQ)"] - l3["content = acc(V0) - acc(M)"] - l3["quote = acc(V0) - acc(Q)"], "p3_decomp_summary"),
        ("P3: LR acc(same:MQ) - acc(V4 same-variant CV)",
         l3["acc(same:MQ)"] - common.read_csv(config.TABLE_DIR / "e6_summary.csv").set_index("config").loc["same:V4", "accuracy_mean"],
         "p3_decomp_summary, e6_summary"),
        ("P4: BERT T1cv content+quote - (content + quote) [interaction]",
         t1["content+quote = acc(V0) - acc(MQ)"] - t1["content = acc(V0) - acc(M)"] - t1["quote = acc(V0) - acc(Q)"], "p4_bert_decomp"),
        ("P4: BERT T3cv total drop - T1cv total drop", t3["total = acc(V0) - acc(V4)"] - t1["total = acc(V0) - acc(V4)"], "p4_bert_decomp"),
        ("P5: TextCNN best CV epoch accuracy - FINAL_LR CV (L2|C=10)", p5best["val_accuracy_mean"] - e5["L2|C=10"], "p5_summary, e5_path_summary"),
        ("P5: TextCNN best CV accuracy (20 epochs) - E9 CV accuracy at E*=8",
         p5best["val_accuracy_mean"] - e9["val_accuracy_mean"].max(), "p5_summary, e9_summary"),
    ]
    kn = common.read_csv(config.TABLE_DIR / "key_numbers.csv")
    kn = kn[~kn["name"].str.startswith(("P3:", "P4:", "P5:", "P6:"))]
    add = pd.DataFrame(rows, columns=["name", "value", "source_tables"])
    add["value"] = add["value"].astype(float).round(4)
    common.save_table(pd.concat([kn, add], ignore_index=True), "key_numbers")
    print(add.to_string(index=False))


def main():
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    assert "--jobs" in sys.argv, __doc__
    jobs = sys.argv[sys.argv.index("--jobs") + 1].split(",")
    PART.mkdir(parents=True, exist_ok=True)
    fcfg = json.load(open(config.OUT_DIR / "f_best.json", encoding="utf-8"))
    C = float(json.load(open(config.OUT_DIR / "c_best.json", encoding="utf-8"))["C_best"])
    for j in jobs:
        t0 = time.perf_counter()
        dev = common.load_dev() if j in ("p3_cache", "p3_decomp", "p3_retrain") else None
        {"p3_cache": lambda: job_cache(dev), "p3_decomp": lambda: job_decomp(dev, fcfg, C),
         "p3_retrain": lambda: job_retrain(dev, fcfg, C), "p3_assemble": job_assemble3, "p6": job_p6,
         "p7": job_p7, "keynumbers": job_keynumbers}[j]()
        common.record_runtime(f"s16_posthoc2[{j}]", time.perf_counter() - t0)
        print(f"  {j}: {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
