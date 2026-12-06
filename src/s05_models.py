# -*- coding: utf-8 -*-
"""Task 5 / E3：模型对比（特征固定为 REF），20 个配置共用每折的 REF 矩阵。"""
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC

import config
import common

try:
    with warnings.catch_warnings(record=True) as _w:
        warnings.simplefilter("always")
        from sklearn.linear_model import PassiveAggressiveClassifier
    PA_WARN = [str(x.message) for x in _w]
except ImportError:
    PassiveAggressiveClassifier = None
    PA_WARN = ["ImportError"]

S = config.SEED


def factories():
    f = {}
    for c in (0.1, 1, 10, 100):
        f[f"LR|C={c}"] = (lambda c=c: LogisticRegression(C=c, **config.LR_KW))
    for a in (0.01, 0.1, 1):
        f[f"MultinomialNB|alpha={a}"] = (lambda a=a: MultinomialNB(alpha=a))
    for c in (0.01, 0.1, 1, 10):
        f[f"LinearSVC|C={c}"] = (lambda c=c: LinearSVC(C=c, random_state=S))
    if PassiveAggressiveClassifier is not None:
        for c in (0.01, 0.1, 1):
            f[f"PassiveAggressive|C={c}"] = (lambda c=c: PassiveAggressiveClassifier(C=c, max_iter=1000, random_state=S))
    for mf in ("sqrt", "log2"):
        f[f"RandomForest|max_features={mf}"] = (
            lambda mf=mf: RandomForestClassifier(n_estimators=300, max_features=mf, n_jobs=-1, random_state=S))
    for k in (1, 5, 15, 51):
        f[f"kNN|n_neighbors={k}"] = (lambda k=k: KNeighborsClassifier(n_neighbors=k, metric="cosine"))
    return f


def main():
    t0 = time.perf_counter()
    dev = common.load_dev()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        folds = common.cv_evaluate(dev, common.full_text(dev), lambda: TfidfVectorizer(**config.REF_TFIDF),
                                   factories(), "E3")
    folds.insert(2, "model", folds["config"].str.split("|").str[0])
    summ = common.summarize(folds, ["model", "config"])
    common.save_table(folds, "e3_folds")
    common.save_table(summ, "e3_summary")

    best = summ.loc[summ.groupby("model", sort=False)["accuracy_mean"].idxmax()].reset_index(drop=True)
    best.insert(2, "hyperparam", best["config"].str.split("|").str[1])
    common.save_table(best, "e3_best")

    # 通过标准
    assert len(summ) == (20 if PassiveAggressiveClassifier is not None else 17), len(summ)
    e1 = common.read_csv(config.TABLE_DIR / "e1_folds.csv")
    b2 = e1[e1.config == "B2_REF_LR_C1"].sort_values("fold")["accuracy"].to_numpy()
    lr1 = folds[folds.config == "LR|C=1"].sort_values("fold")["accuracy"].to_numpy()
    assert np.allclose(lr1, b2, atol=1e-12), "LR C=1 != B2"

    fig, ax = plt.subplots(figsize=(7, 3.8))
    order = best.sort_values("accuracy_mean")
    ax.barh(order["config"], order["accuracy_mean"], xerr=order["accuracy_std"], color="#4f81bd", capsize=3)
    for i, (m, s) in enumerate(zip(order["accuracy_mean"], order["accuracy_std"])):
        ax.text(m + s + 0.003, i, f"{m:.3f}", va="center", fontsize=8)
    ax.set_xlim(max(0.5, order["accuracy_mean"].min() - 0.08), 1.0)
    ax.set_xlabel("5-fold grouped CV accuracy (mean ± std)")
    ax.set_title("E3 model comparison (REF TF-IDF features, best hyper-parameter per model)")
    common.save_fig(fig, "fig03_model_comparison")

    common.record_runtime("s05_models", time.perf_counter() - t0)
    print("PassiveAggressive import warnings:", PA_WARN)
    print(summ[["config", "accuracy_mean", "accuracy_std", "fit_time_s_mean"]].round(4).to_string(index=False))
    mx = summ["accuracy_mean"].max()
    if mx >= 0.99:
        print(f"STOP-CHECK TRIGGERED: a config reached CV accuracy {mx:.4f} >= 0.99")
        sys.exit(2)
    print(f"STOP-CHECK OK: max CV accuracy {mx:.4f}")


if __name__ == "__main__":
    main()
