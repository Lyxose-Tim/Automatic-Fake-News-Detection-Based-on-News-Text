# -*- coding: utf-8 -*-
"""事后补充分析 P1–P2（设计冻结后新增）。只用开发集 CV 与已有预测文件；不调用 load_test()，不读测试集文本。
分批运行（单次前台 ≤ 10 分钟）：
  --jobs p1:20000,p1:100000,p1:None,p2_spacing,p2_flip,typo:V5,typo:V6,typo:V5->V6   各自缓存到 outputs/p_parts/
  --jobs assemble                                                                     汇总成 p_ 表并追加 key_numbers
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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import config
import common

PART_DIR = config.OUT_DIR / "p_parts"
P1_MF = {"20000": 20000, "100000": 100000, "None": None}
P1_C = [10, 100]
FBEST_CFG = "mf=20000|C=10"
SPACE_PUNCT = re.compile(r"[ \t][,.;:!?]")
QUOTES = {"“": '"', "”": '"', "‘": "'", "’": "'"}


def typo(s: str) -> str:
    """排版归一化 TYPO（在掩码之后执行，按顺序）。"""
    for k, v in QUOTES.items():
        s = s.replace(k, v)
    s = re.sub(r"[ \t]+([,.;:!?%)\]])", r"\1", s)
    s = re.sub(r"([(\[])[ \t]+", r"\1", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s


def typo_df(df: pd.DataFrame, variant: str) -> pd.DataFrame:
    """V5 = TYPO(V0)，V6 = TYPO(V4)：先按 variant 掩码，再做 TYPO。"""
    d = common.masked_df(df, variant)
    d["title"] = d["title"].astype(str).map(typo)
    d["text"] = d["text"].astype(str).map(typo)
    return d


def lr(c):
    return LogisticRegression(C=float(c), penalty="l2", **config.LR_KW)


def part(name):
    return PART_DIR / (re.sub(r"[^\w]+", "_", name) + ".csv")


# ------------------------------------------------------------------ P1
def job_p1(dev, fcfg, key):
    mf = P1_MF[key]
    kw = {k: (tuple(v) if k == "ngram_range" else v) for k, v in fcfg["vectorizer"].items()}
    kw["max_features"] = mf
    facs = {f"mf={key}|C={c}": (lambda c=c: lr(c)) for c in P1_C}
    folds = common.cv_evaluate(dev, common.full_text(dev, field=fcfg["field"]),
                               lambda: TfidfVectorizer(**kw), facs, "P1")   # 每折只向量化一次
    folds.insert(2, "max_features", key)
    folds.insert(3, "C", folds["config"].str.split("C=").str[1].astype(float))
    return folds


# ------------------------------------------------------------------ P2
def job_spacing(dev):
    rows = []
    variants = {"V0": common.masked_df(dev, "V0"), "V4": common.masked_df(dev, "V4"),
                "V5": typo_df(dev, "V0"), "V6": typo_df(dev, "V4")}
    for v, d in variants.items():
        txt = d["text"].astype(str)
        per_k = txt.map(lambda s: len(SPACE_PUNCT.findall(s)) / max(1, len(s)) * 1000)
        for lab in ("FAKE", "REAL"):
            m = (d["label"] == lab).to_numpy()
            x = per_k[m]
            rows.append({"variant": v, "label": lab, "n_docs": int(m.sum()),
                         "space_punct_per_1k_chars_mean": round(float(x.mean()), 4),
                         "space_punct_per_1k_chars_median": round(float(x.median()), 4),
                         "share_docs_with_any": round(float((x > 0).mean()), 4)})
    return pd.DataFrame(rows)


def flip_row(model, a, b):
    """a = 原文测试文本上的预测，b = V4 测试文本上的预测（同一模型）；只用预测与标签，不读文本。"""
    a = a.set_index("row_id").sort_index()
    b = b.set_index("row_id").loc[a.index]
    y = a["y_true"].to_numpy()
    pa, pb = a["y_pred"].to_numpy(), b["y_pred"].to_numpy()
    flip = pa != pb
    return {"model": model, "n_test": len(y), "n_flips": int(flip.sum()),
            "flips_pred_REAL_to_FAKE": int((flip & (pa == 0) & (pb == 1)).sum()),
            "flips_pred_FAKE_to_REAL": int((flip & (pa == 1) & (pb == 0)).sum()),
            "flips_became_wrong": int((flip & (pa == y)).sum()), "flips_became_right": int((flip & (pb == y)).sum()),
            "errors_V0": int((pa != y).sum()), "errors_V4": int((pb != y).sum()),
            "V0_true_REAL_pred_FAKE": int(((y == 0) & (pa == 1)).sum()),
            "V4_true_REAL_pred_FAKE": int(((y == 0) & (pb == 1)).sum()),
            "V0_true_FAKE_pred_REAL": int(((y == 1) & (pa == 0)).sum()),
            "V4_true_FAKE_pred_REAL": int(((y == 1) & (pb == 0)).sum())}


def job_flip():
    fp = common.read_csv(config.TABLE_DIR / "final_test_predictions.csv")
    bp = common.read_csv(config.OUT_DIR / "e10_parts" / "T1_s42_pred.csv")
    rows = [flip_row("FINAL_LR", fp[fp.name == "FINAL_LR"], fp[fp.name == "FINAL_LR_on_V4_test"]),
            flip_row("DistilBERT_T1_seed42", bp[bp.run == "T1_s42"], bp[bp.run == "T1_s42_on_V4"])]
    return pd.DataFrame(rows)


def job_typo(dev, fcfg, C, name):
    fit_v, val_v = {"typo:V5": ("V0", "V0"), "typo:V6": ("V4", "V4"), "typo:V5->V6": ("V0", "V4")}[name]
    fit_d, val_d = typo_df(dev, fit_v), typo_df(dev, val_v)
    y = dev["y"].to_numpy()
    rows = []
    for k, tr, va in common.iter_folds(dev):
        _, (Xtr, Xva) = common.featurize(fcfg, fit_d.iloc[tr], [fit_d.iloc[tr], val_d.iloc[va]])
        clf = lr(C)
        t0 = time.perf_counter()
        clf.fit(Xtr, y[tr])
        ft = time.perf_counter() - t0
        pred = clf.predict(Xva)
        rows.append({"exp_id": "P2", "config": {"typo:V5": "same:V5", "typo:V6": "same:V6",
                                                "typo:V5->V6": "transfer:V5->V6"}[name], "fold": k,
                     **common.compute_metrics(y[va], pred, clf.decision_function(Xva)),
                     "n_train": len(tr), "n_val": len(va), "n_features": Xtr.shape[1], "fit_time_s": round(ft, 3),
                     "train_accuracy": float((clf.predict(Xtr) == y[tr]).mean())})
    out = pd.DataFrame(rows)
    print(f"  {name}: acc {out['accuracy'].mean():.4f} ± {out['accuracy'].std():.4f}", flush=True)
    return out


# ------------------------------------------------------------------ 汇总
def assemble(C):
    # P1
    p1 = pd.concat([common.read_csv(part(f"p1:{k}")) for k in P1_MF], ignore_index=True)
    e5 = common.read_csv(config.TABLE_DIR / "e5_path_folds.csv")
    ref = e5[e5.config == "L2|C=10"].sort_values("fold")["accuracy"].to_numpy()
    got = p1[p1.config == FBEST_CFG].sort_values("fold")["accuracy"].to_numpy()
    assert np.allclose(ref, got, atol=1e-12), "P1 F_best != E5 L2|C=10"
    common.save_table(p1, "p1_interaction_folds")
    s1 = common.summarize(p1, ["max_features", "C", "config"])
    common.save_table(s1, "p1_interaction_summary")
    dec = pd.DataFrame([common.paired_compare(p1, FBEST_CFG, c) for c in p1["config"].unique() if c != FBEST_CFG])
    common.save_table(dec, "p1_decisions")

    # P2
    common.save_table(common.read_csv(part("p2_spacing")), "p2_spacing_stats")
    common.save_table(common.read_csv(part("p2_flip")), "p2_flip_direction")
    e6 = common.read_csv(config.TABLE_DIR / "e6_folds.csv")
    old = e6[e6.config.isin(["same:V0", "same:V4", "transfer:V0->V4"])].copy()
    new = pd.concat([common.read_csv(part(n)) for n in ("typo:V5", "typo:V6", "typo:V5->V6")], ignore_index=True)
    p2 = pd.concat([old, new], ignore_index=True)
    common.save_table(p2, "p2_typo_folds")
    s2 = common.summarize(p2, "config")
    common.save_table(s2, "p2_typo_summary")

    # 追加 key_numbers（先去掉旧的 P 行，可重复运行）
    a1 = s1.set_index("config")["accuracy_mean"]
    a2 = s2.set_index("config")["accuracy_mean"]
    best = a1.idxmax()
    rows = [
        (f"P1: best config ({best}) - F_best (mf=20000|C=10)", a1[best] - a1[FBEST_CFG], "p1_interaction_summary"),
        ("P2: V0 - transfer V0->V4 (CV, original masks)", a2["same:V0"] - a2["transfer:V0->V4"], "p2_typo_summary"),
        ("P2: V5 - transfer V5->V6 (CV, after TYPO)", a2["same:V5"] - a2["transfer:V5->V6"], "p2_typo_summary"),
        ("P2: transfer drop V0->V4 minus transfer drop V5->V6",
         (a2["same:V0"] - a2["transfer:V0->V4"]) - (a2["same:V5"] - a2["transfer:V5->V6"]), "p2_typo_summary"),
        ("P2: V5 - V0 (same-variant CV)", a2["same:V5"] - a2["same:V0"], "p2_typo_summary"),
        ("P2: V6 - V4 (same-variant CV)", a2["same:V6"] - a2["same:V4"], "p2_typo_summary"),
        ("P2: V5 - V6 (same-variant CV)", a2["same:V5"] - a2["same:V6"], "p2_typo_summary"),
    ]
    kn = common.read_csv(config.TABLE_DIR / "key_numbers.csv")
    kn = kn[~kn["name"].str.startswith(("P1:", "P2:"))]
    add = pd.DataFrame(rows, columns=["name", "value", "source_tables"])
    add["value"] = add["value"].astype(float).round(4)
    kn = pd.concat([kn, add], ignore_index=True)
    common.save_table(kn, "key_numbers")

    print(s1[["config", "accuracy_mean", "accuracy_std", "n_features_mean"]].round(4).to_string(index=False))
    print(dec.round(5).to_string(index=False))
    print(common.read_csv(part("p2_spacing")).to_string(index=False))
    print(common.read_csv(part("p2_flip")).T.to_string())
    print(s2[["config", "accuracy_mean", "accuracy_std"]].round(4).to_string(index=False))
    print(add.to_string(index=False))


def main():
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    assert "--jobs" in sys.argv, __doc__
    jobs = sys.argv[sys.argv.index("--jobs") + 1].split(",")
    PART_DIR.mkdir(parents=True, exist_ok=True)
    fcfg = json.load(open(config.OUT_DIR / "f_best.json", encoding="utf-8"))
    C = float(json.load(open(config.OUT_DIR / "c_best.json", encoding="utf-8"))["C_best"])
    dev = None
    for j in jobs:
        t0 = time.perf_counter()
        if j == "assemble":
            assemble(C)
            continue
        if part(j).exists():
            print(f"  {j}: cached")
            continue
        if dev is None and j != "p2_flip":
            dev = common.load_dev()          # 只读开发集
        if j.startswith("p1:"):
            res = job_p1(dev, fcfg, j.split(":")[1])
        elif j == "p2_spacing":
            res = job_spacing(dev)
        elif j == "p2_flip":
            res = job_flip()
        elif j.startswith("typo:"):
            res = job_typo(dev, fcfg, C, j)
        else:
            raise ValueError(j)
        res.to_csv(part(j), index=False, encoding="utf-8")
        common.record_runtime(f"s14_posthoc[{j}]", time.perf_counter() - t0)
        print(f"  {j}: done in {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
