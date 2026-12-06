# -*- coding: utf-8 -*-
"""Task 9 / E7：候选名单在整个开发集上重训，测试集只评估一次。结果已存在时拒绝运行（除非 --force）。"""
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
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_curve
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import config
import common
from s03_baselines import style_features

S = config.SEED


def make_estimator(f):
    p = f["params"]
    e = f["estimator"]
    if e == "LR":
        return LogisticRegression(C=float(p["C"]), penalty=p.get("penalty", "l2"), **config.LR_KW)
    if e == "MultinomialNB":
        return MultinomialNB(alpha=float(p["alpha"]))
    if e == "LinearSVC":
        return LinearSVC(C=float(p["C"]), random_state=S)
    if e == "PassiveAggressive":
        from sklearn.linear_model import PassiveAggressiveClassifier
        return PassiveAggressiveClassifier(C=float(p["C"]), max_iter=1000, random_state=S)
    if e == "RandomForest":
        return RandomForestClassifier(n_estimators=300, max_features=p["max_features"], n_jobs=-1, random_state=S)
    if e == "kNN":
        return KNeighborsClassifier(n_neighbors=int(p["n_neighbors"]), metric="cosine")
    raise ValueError(e)


def main():
    out_path = config.TABLE_DIR / "final_test.csv"
    if out_path.exists() and "--force" not in sys.argv:
        print(f"REFUSED: {out_path.name} already exists; the test set has been evaluated once. Use --force to rerun.")
        sys.exit(3)
    t0 = time.perf_counter()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    fin = json.load(open(config.OUT_DIR / "finalists.json", encoding="utf-8"))
    dev = common.load_dev()
    test = common.load_test(tag="E7 final evaluation (all finalists)")
    ydev, yte = dev["y"].to_numpy(), test["y"].to_numpy()

    preds = {}
    final_cache = None
    for f in fin:
        t1 = time.perf_counter()
        if f["kind"] == "dummy":
            clf = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(dev), 1)), ydev)
            pred = clf.predict(np.zeros((len(test), 1)))
            score = clf.predict_proba(np.zeros((len(test), 1)))[:, 1]
        elif f["kind"] == "style":
            sc = StandardScaler().fit(style_features(dev))
            clf = LogisticRegression(C=1.0, **config.LR_KW).fit(sc.transform(style_features(dev)), ydev)
            Xte = sc.transform(style_features(test))
            pred, score = clf.predict(Xte), clf.decision_function(Xte)
        elif f.get("same_model_as") == "FINAL_LR":
            clf, Xte = final_cache
            pred, score = clf.predict(Xte), clf.decision_function(Xte)
        else:
            if f["name"] == "FINAL_LR":
                _, (Xdev, Xte, Xte_v4) = common.featurize(f["features"], dev, [dev, (test, "V0"), (test, "V4")],
                                                          fit_variant=f["train_variant"])
            else:
                _, (Xdev, Xte) = common.featurize(f["features"], dev, [dev, (test, f["test_variant"])],
                                                  fit_variant=f["train_variant"])
            clf = make_estimator(f).fit(Xdev, ydev)
            pred, score = clf.predict(Xte), common.score_of(clf, Xte)
            if f["name"] == "FINAL_LR":
                final_cache = (clf, Xte_v4)
        preds[f["name"]] = (pred, score, time.perf_counter() - t1)
        print(f"  {f['name']}: test acc {(pred == yte).mean():.4f}", flush=True)

    fpred = preds["FINAL_LR"][0]
    rows, long = [], []
    for f in fin:
        pred, score, sec = preds[f["name"]]
        m = common.compute_metrics(yte, pred, score)
        lo, hi = common.bootstrap_ci(yte, pred)
        rows.append({"name": f["name"], "train_variant": f["train_variant"], "test_variant": f["test_variant"], **m,
                     "acc_ci_low": lo, "acc_ci_high": hi, "n_errors": int((pred != yte).sum()),
                     "mcnemar_p_vs_FINAL_LR": 1.0 if f["name"] == "FINAL_LR" else common.mcnemar_p(yte, fpred, pred),
                     "fit_eval_seconds": round(sec, 1)})
        long.append(pd.DataFrame({"name": f["name"], "row_id": test["row_id"], "y_true": yte, "y_pred": pred,
                                  "y_score": score if score is not None else np.nan}))
    res = pd.DataFrame(rows)
    common.save_table(res, "final_test")
    common.save_table(pd.concat(long, ignore_index=True), "final_test_predictions")

    # 通过标准：B0 的测试 accuracy == 测试集中开发集多数类的占比
    maj = int(pd.Series(ydev).mode()[0])
    b0 = res.loc[res.name == "B0_dummy", "accuracy"].item()
    assert abs(b0 - (yte == maj).mean()) < 1e-12, (b0, (yte == maj).mean())

    # 图 8：最终模型混淆矩阵 + 各候选 ROC
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    cm = confusion_matrix(yte, fpred, labels=[0, 1])
    a1.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            a1.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    a1.set_xticks([0, 1]); a1.set_xticklabels(["REAL", "FAKE"]); a1.set_yticks([0, 1]); a1.set_yticklabels(["REAL", "FAKE"])
    a1.set_xlabel("predicted"); a1.set_ylabel("true"); a1.set_title(f"FINAL_LR on test (n={len(yte)})")
    for name in ["FINAL_LR", "DESHORTCUT_LR_V4", "FINAL_LR_on_V4_test", "E3_MultinomialNB", "E3_RandomForest", "B1_style6_LR"]:
        if name in preds and preds[name][1] is not None:
            fpr, tpr, _ = roc_curve(yte, preds[name][1])
            auc = res.loc[res.name == name, "roc_auc"].item()
            a2.plot(fpr, tpr, label=f"{name} (AUC {auc:.3f})", lw=1.2)
    a2.plot([0, 1], [0, 1], color="grey", ls=":", lw=1)
    a2.set_xlabel("false positive rate (REAL predicted FAKE)"); a2.set_ylabel("true positive rate (FAKE)")
    a2.set_title("Test ROC curves"); a2.legend(fontsize=7, loc="lower right")
    common.save_fig(fig, "fig08_confusion_roc")

    common.record_runtime("s09_final_test", time.perf_counter() - t0)
    print(res[["name", "test_variant", "accuracy", "acc_ci_low", "acc_ci_high", "f1_macro", "roc_auc",
               "n_errors", "mcnemar_p_vs_FINAL_LR"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
