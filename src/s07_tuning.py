# -*- coding: utf-8 -*-
"""Task 7 / E5：L2 / L1 正则路径与学习曲线（特征 F_best），按 A3 正则化规则（配对比较）选 C_best。"""
import sys
import json
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

import config
import common

L2_CS = np.logspace(-2, 3, 11)
L1_CS = np.logspace(-1, 3, 9)
FRACS = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]


def cname(pen, c):
    return f"{pen}|C={c:.4g}"


def fit_eval(clf, Xtr, ytr, Xva, yva):
    t0 = time.perf_counter()
    clf.fit(Xtr, ytr)
    ft = time.perf_counter() - t0
    pred = clf.predict(Xva)
    m = common.compute_metrics(yva, pred, clf.decision_function(Xva))
    return {**m, "fit_time_s": round(ft, 3), "train_accuracy": float((clf.predict(Xtr) == ytr).mean()),
            "n_nonzero": int(np.count_nonzero(clf.coef_))}


def main():
    t0 = time.perf_counter()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    dev = common.load_dev()
    y = dev["y"].to_numpy()
    fcfg = json.load(open(config.OUT_DIR / "f_best.json", encoding="utf-8"))

    rows = []
    for k, tr, va in common.iter_folds(dev):
        _, (Xtr, Xva) = common.featurize(fcfg, dev.iloc[tr], [dev.iloc[tr], dev.iloc[va]])
        for pen, cs in (("L2", L2_CS), ("L1", L1_CS)):
            for c in cs:
                clf = LogisticRegression(C=float(c), penalty=pen.lower(), **config.LR_KW)
                rows.append({"exp_id": "E5", "penalty": pen, "C": float(c), "config": cname(pen, c), "fold": k,
                             **fit_eval(clf, Xtr, y[tr], Xva, y[va]), "n_train": len(tr), "n_val": len(va),
                             "n_features": Xtr.shape[1]})
        print(f"  fold {k} path done", flush=True)
    folds = pd.DataFrame(rows)
    summ = common.summarize(folds, ["penalty", "C", "config"])
    common.save_table(folds, "e5_path_folds")
    common.save_table(summ, "e5_path_summary")

    l2names = [cname("L2", c) for c in L2_CS]
    c_choice, c_best_mean, log = common.choose_c(folds[folds.penalty == "L2"], l2names)
    C_best = float(folds.loc[folds.config == c_choice, "C"].iloc[0])
    dec = pd.DataFrame(log)
    common.save_table(dec, "e5_c_decisions")

    # 通过标准 1：L2 训练 accuracy 随 C 增大单调不减（允许 0.002 抖动）
    tr_acc = summ[summ.penalty == "L2"].sort_values("C")["train_accuracy_mean"].to_numpy()
    assert (np.diff(tr_acc) >= -0.002).all(), tr_acc

    # 学习曲线
    lc = []
    for k, tr, va in common.iter_folds(dev):
        for frac in FRACS:
            sub = tr if frac == 1.0 else train_test_split(tr, train_size=frac, stratify=y[tr], random_state=config.SEED)[0]
            _, (Xs, Xva) = common.featurize(fcfg, dev.iloc[sub], [dev.iloc[sub], dev.iloc[va]])
            clf = LogisticRegression(C=C_best, penalty="l2", **config.LR_KW)
            lc.append({"exp_id": "E5", "fold": k, "frac": frac, "n_train": len(sub), "n_features": Xs.shape[1],
                       **fit_eval(clf, Xs, y[sub], Xva, y[va])})
    lc = pd.DataFrame(lc)
    lc_s = common.summarize(lc.assign(config=lc["frac"].astype(str)), ["frac"])
    lc_s.insert(1, "n_train_mean", lc.groupby("frac")["n_train"].mean().to_numpy())
    common.save_table(lc, "e5_learning_curve_folds")
    common.save_table(lc_s, "e5_learning_curve")

    # 通过标准 2：学习曲线 100% 点 == 路径上 C_best 的验证 accuracy
    full = lc[lc.frac == 1.0].sort_values("fold")["accuracy"].to_numpy()
    path = folds[folds.config == c_choice].sort_values("fold")["accuracy"].to_numpy()
    assert np.allclose(full, path, atol=1e-12), (full, path)

    json.dump({"C_best": C_best, "config": c_choice, "best_mean_config": c_best_mean,
               "rule": "start at the C with the highest mean CV accuracy on the L2 path; compare it pairwise with each "
                       "smaller C in turn; stop when the best C is clearly better (d_mean >= 0.002 and d_mean > 2*SE); "
                       "choose the smallest C that was not clearly worse (A3/C4).",
               "decisions": log}, open(config.OUT_DIR / "c_best.json", "w", encoding="utf-8"), indent=2)

    # 图
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    s2 = summ[summ.penalty == "L2"].sort_values("C")
    a1.errorbar(s2["C"], s2["train_accuracy_mean"], yerr=s2["train_accuracy_std"], marker="o", label="train", capsize=2)
    a1.errorbar(s2["C"], s2["accuracy_mean"], yerr=s2["accuracy_std"], marker="o", label="validation", capsize=2)
    a1.axvline(C_best, color="grey", ls="--", lw=1, label=f"C_best={C_best:.4g}")
    a1.set_xscale("log"); a1.set_xlabel("C (inverse regularisation)"); a1.set_ylabel("accuracy")
    a1.set_title("L2 logistic regression: train vs validation"); a1.legend(fontsize=8)
    s1 = summ[summ.penalty == "L1"].sort_values("C")
    a2.errorbar(s1["C"], s1["accuracy_mean"], yerr=s1["accuracy_std"], marker="o", color="C1", capsize=2)
    a2.set_xscale("log"); a2.set_xlabel("C"); a2.set_ylabel("validation accuracy", color="C1")
    b2 = a2.twinx()
    b2.plot(s1["C"], s1["n_nonzero_mean"], marker="s", color="C2")
    b2.set_yscale("log"); b2.set_ylabel("non-zero coefficients", color="C2")
    a2.set_title("L1 logistic regression: accuracy vs sparsity")
    common.save_fig(fig, "fig05_validation_curve")

    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.errorbar(lc_s["n_train_mean"], lc_s["train_accuracy_mean"], yerr=lc_s["train_accuracy_std"], marker="o", label="train", capsize=2)
    ax.errorbar(lc_s["n_train_mean"], lc_s["accuracy_mean"], yerr=lc_s["accuracy_std"], marker="o", label="validation", capsize=2)
    ax.set_xlabel("training documents"); ax.set_ylabel("accuracy")
    ax.set_title(f"Learning curve (L2 LR, C={C_best:.4g})"); ax.legend()
    common.save_fig(fig, "fig06_learning_curve")

    common.record_runtime("s07_tuning", time.perf_counter() - t0)
    print(summ[["config", "accuracy_mean", "accuracy_std", "train_accuracy_mean", "n_nonzero_mean"]].round(4).to_string(index=False))
    print(dec.round(5).to_string(index=False))
    print(f"C_best = {C_best} ({c_choice}); highest-mean config = {c_best_mean}")
    print(lc_s[["frac", "n_train_mean", "accuracy_mean", "accuracy_std", "train_accuracy_mean"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
