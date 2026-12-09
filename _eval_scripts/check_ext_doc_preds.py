# -*- coding: utf-8 -*-
"""P34：只用公开的外部逐篇预测 outputs/ext/x1_doc_predictions.csv.gz 复算 X1 / Y1（新编号 P21 / P23）的结果表，
与存档逐项比对。不需要外部新闻正文，也不需要模型权重。
用法：python -I _eval_scripts/check_ext_doc_preds.py
比对：x1_results、x1b_seed_results（逐 model × seed × input 的 accuracy、bootstrap CI、macro-F1、两类召回、AUC、n、错误数）、
      x1_calibration（ECE、Brier、覆盖率、接纳准确率、拒判数）、x1_mcnemar、x1b_seed_mcnemar（不一致计数与精确 p）。
浮点绝对差 < 1e-9、计数相等即通过；退出码 0 = 全部通过。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd

import common
import opt_lib as ol

EXT = ROOT / "outputs" / "ext"
TOL = 1e-9


def metrics_row(y, pred, p):
    m = common.compute_metrics(y, pred, p)
    lo, hi = common.bootstrap_ci(y, pred)
    rec_real = float(((pred == 0) & (y == 0)).sum() / max(1, (y == 0).sum()))
    return {"accuracy": m["accuracy"], "acc_ci_low": lo, "acc_ci_high": hi, "f1_macro": m["f1_macro"],
            "recall_fake": m["recall_fake"], "recall_real": rec_real, "roc_auc": m["roc_auc"], "n": len(y),
            "n_errors": int((pred != y).sum())}


def compare(ref: pd.DataFrame, new: dict, keys, name, fails, counts):
    for _, r in ref.iterrows():
        k = tuple(str(r[c]) for c in keys)
        if k not in new:
            continue
        counts[name] = counts.get(name, 0) + 1
        for c, v in new[k].items():
            if c not in r.index:
                continue
            a, b = float(r[c]), float(v)
            if not (abs(a - b) < TOL or (np.isnan(a) and np.isnan(b))):
                fails.append(f"{name} {k} {c}: stored {a!r} recomputed {b!r}")


def main() -> int:
    P = pd.read_csv(EXT / "x1_doc_predictions.csv.gz", dtype={"seed": str})
    P["abstain"] = pd.to_numeric(P["abstain"], errors="coerce")
    res, cal, groups = {}, {}, {}
    for (m, s, f), d in P.groupby(["model", "seed", "input"], sort=False):
        y, pred, p = d.y_true.to_numpy(), d.y_pred.to_numpy(), d.p_fake.to_numpy()
        res[(m, s, f)] = metrics_row(y, pred, p)
        groups[(m, s, f)] = d.set_index("ext_id")
        if m == "DETECTOR" and d.abstain.notna().all() and d.p_raw.notna().all():
            keep = d.abstain.to_numpy() == 0
            cal[(m, s, f)] = {"ece_raw": ol.ece(d.p_raw, y), "ece_calibrated": ol.ece(p, y), "brier_raw": ol.brier(d.p_raw, y),
                              "brier_calibrated": ol.brier(p, y), "coverage": float(keep.mean()),
                              "accuracy_non_abstained": float((pred[keep] == y[keep]).mean()), "n_abstained": int((~keep).sum())}
    fails, counts = [], {}
    for fn in ("x1_results", "x1b_seed_results"):
        ref = pd.read_csv(EXT / f"{fn}.csv", dtype={"seed": str})
        ref = ref[~ref.seed.isin(["mean", "std"])]
        compare(ref, res, ["model", "seed", "input"], fn, fails, counts)
    ref = pd.read_csv(EXT / "x1_calibration.csv", dtype={"seed": str})
    compare(ref, cal, ["model", "seed", "input"], "x1_calibration", fails, counts)

    def pair(f, ma, sa, mb, sb):
        a, b = groups[(ma, sa, f)], groups[(mb, sb, f)].loc[groups[(ma, sa, f)].index]
        y = a.y_true.to_numpy()
        pa, pb = a.y_pred.to_numpy(), b.y_pred.to_numpy()
        ra, rb = pa == y, pb == y
        return {"acc_a": ra.mean(), "acc_b": rb.mean(), "a_right_b_wrong": int((ra & ~rb).sum()),
                "a_wrong_b_right": int((~ra & rb).sum()), "mcnemar_p": common.mcnemar_p(y, pa, pb)}
    seed_of = lambda m: "-" if m == "LR" else "42"
    new = {}
    ref = pd.read_csv(EXT / "x1_mcnemar.csv")
    for _, r in ref.iterrows():
        new[(r.input, r.model_a, r.model_b)] = pair(r.input, r.model_a, seed_of(r.model_a), r.model_b, seed_of(r.model_b))
    compare(ref, new, ["input", "model_a", "model_b"], "x1_mcnemar", fails, counts)
    ref = pd.read_csv(EXT / "x1b_seed_mcnemar.csv", dtype={"detector_seed": str, "std_seed": str})
    new = {}
    for _, r in ref.iterrows():
        q = pair(r.input, "DETECTOR", r.detector_seed, "STD", r.std_seed)
        new[(r.input, r.detector_seed, r.std_seed)] = {"acc_detector": q["acc_a"], "acc_std": q["acc_b"],
                                                       "detector_right_std_wrong": q["a_right_b_wrong"],
                                                       "detector_wrong_std_right": q["a_wrong_b_right"], "mcnemar_p": q["mcnemar_p"]}
    compare(ref, new, ["input", "detector_seed", "std_seed"], "x1b_seed_mcnemar", fails, counts)
    print("rows compared:", counts)
    if fails:
        print(f"FAIL ({len(fails)})")
        print("\n".join(fails[:40]))
        return 1
    print("PASS: all stored external results reproduced from per-document predictions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
