# -*- coding: utf-8 -*-
"""P13 第 4 步（D14）：图表质检后的重绘。只读 outputs/tables/ 中已有的结果表（含已保存的测试集预测与指标），
不调用 load_test()、不读任何文本、不写任何表。统一配色：LR FINAL 蓝、LR_matched 紫、BERT T1 红、BERT T3 橙、TextCNN 绿；
FAKE / REAL 类别用红 / 蓝；V4（去捷径）一律用斜线填充表示。重绘 fig01、fig03–fig12。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.metrics import roc_curve

import config
import common

T = lambda f: common.read_csv(config.TABLE_DIR / f"{f}.csv")
LR, LRM, B1, B3, CNN, GREY, LGREY = "#4f81bd", "#8064a2", "#c0504d", "#f4b183", "#9bbb59", "#7f7f7f", "#bfbfbf"
FAKE, REAL = "#c0504d", "#4f81bd"
SD = "error bars = ±1 SD over 5 folds"
plt.rcParams.update({"font.size": 9})


def lbl(ax, x, top, txt, fs=7.5):
    ax.text(x, top + 0.002, txt, ha="center", va="bottom", fontsize=fs)


def fig01():
    lc = T("eda_label_counts")
    piv = lc.pivot(index="stage", columns="label", values="count").loc[["raw", "after_drop_empty", "clean"]]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    x = np.arange(3)
    for i, (lab, col) in enumerate((("FAKE", FAKE), ("REAL", REAL))):
        b = ax.bar(x + (i - 0.5) * 0.36, piv[lab], 0.36, color=col, label=lab)
        ax.bar_label(b, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(["raw", "after dropping\nempty bodies", "after de-duplication\n(clean)"])
    ax.set_ylim(0, 3700)
    ax.set_ylabel("number of documents")
    ax.set_title("Label counts before / after cleaning")
    ax.legend(ncol=2, loc="upper center", fontsize=8)
    common.save_fig(fig, "fig01_label_counts")


def fig03():
    b = T("e3_best").sort_values("accuracy_mean")
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    cols = [LR if m == "LR" else GREY for m in b["model"]]
    ax.barh(b["config"], b["accuracy_mean"], xerr=b["accuracy_std"], color=cols, capsize=3)
    for i, (m, s) in enumerate(zip(b["accuracy_mean"], b["accuracy_std"])):
        ax.text(m + s + 0.002, i, f"{m:.4f}", va="center", fontsize=8)
    ax.set_xlim(0.8, 0.975)
    ax.set_xlabel(f"5-fold grouped CV accuracy (mean; {SD})")
    ax.set_title("E3 model comparison (REF word TF-IDF, best hyper-parameter per model; blue = logistic regression)", fontsize=9)
    common.save_fig(fig, "fig03_model_comparison")


def fig04():
    import json
    s = T("e4_summary")
    win = json.load(open(config.OUT_DIR / "f_best.json", encoding="utf-8"))["winners"]
    groups = list(dict.fromkeys(s["group"]))
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.9), sharey=True)
    for ax, g in zip(axes, groups):
        d = s[s.group == g]
        ax.bar(range(len(d)), d["accuracy_mean"], yerr=d["accuracy_std"], capsize=3,
               color=[LR if c == win[g] else LGREY for c in d["config"]])
        ax.set_xticks(range(len(d)))
        ax.set_xticklabels([c.split(":", 1)[1] for c in d["config"]], rotation=35, ha="right", fontsize=8)
        ax.set_title(g, fontsize=9)
    axes[0].set_ylim(0.72, 0.97)
    axes[0].set_ylabel("5-fold CV accuracy (mean ± 1 SD)")
    fig.suptitle("E4 feature ablation (LR, C=100); blue = chosen by the paired simplest-first rule, grey = alternatives", fontsize=10)
    common.save_fig(fig, "fig04_feature_ablation")


def fig05():
    s = T("e5_path_summary")
    cb = 10.0
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.9))
    s2 = s[s.penalty == "L2"].sort_values("C")
    a1.errorbar(s2["C"], s2["train_accuracy_mean"], yerr=s2["train_accuracy_std"], marker="o", color=GREY, capsize=2, label="training folds")
    a1.errorbar(s2["C"], s2["accuracy_mean"], yerr=s2["accuracy_std"], marker="o", color=LR, capsize=2, label="validation fold")
    a1.axvline(cb, color="black", ls="--", lw=1, label="C_best = 10")
    a1.set_xscale("log")
    a1.set_xlabel("C (inverse regularisation strength, log scale)")
    a1.set_ylabel("accuracy (mean ± 1 SD over 5 folds)")
    a1.set_title("L2 logistic regression: training vs validation")
    a1.legend(fontsize=8)
    s1 = s[s.penalty == "L1"].sort_values("C")
    a2.errorbar(s1["C"], s1["accuracy_mean"], yerr=s1["accuracy_std"], marker="o", color=LR, capsize=2)
    a2.set_xscale("log")
    a2.set_xlabel("C (log scale)")
    a2.set_ylabel("validation accuracy (mean ± 1 SD)", color=LR)
    b2 = a2.twinx()
    b2.plot(s1["C"], s1["n_nonzero_mean"], marker="s", color=GREY)
    b2.set_yscale("log")
    b2.set_ylabel("non-zero coefficients (mean over folds, log scale)", color=GREY)
    a2.set_title("L1 logistic regression: accuracy vs sparsity")
    common.save_fig(fig, "fig05_validation_curve")


def fig06():
    s = T("e5_learning_curve")
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.errorbar(s["n_train_mean"], s["train_accuracy_mean"], yerr=s["train_accuracy_std"], marker="o", color=GREY, capsize=2, label="training folds")
    ax.errorbar(s["n_train_mean"], s["accuracy_mean"], yerr=s["accuracy_std"], marker="o", color=LR, capsize=2, label="validation fold")
    ax.set_xlabel("number of training documents per fold")
    ax.set_ylabel("accuracy (mean ± 1 SD over 5 folds)")
    ax.set_title("Learning curve (FINAL configuration: char_wb(3,5), L2 LR, C=10)", fontsize=9)
    ax.legend(loc="lower right")
    common.save_fig(fig, "fig06_learning_curve")


def fig07():
    s = T("e6_summary").set_index("config")
    order = ["same:V0", "same:V1", "same:V2", "same:V3", "same:V4", "transfer:V0->V4"] + [f"truncate:{n}" for n in (50, 100, 200, 400)]
    names = ["V0", "V1", "V2", "V3", "V4", "train V0 →\nvalidate V4", "first 50", "first 100", "first 200", "first 400"]
    fig, ax = plt.subplots(figsize=(8.5, 3.9))
    for i, c in enumerate(order):
        m, sd = s.loc[c, "accuracy_mean"], s.loc[c, "accuracy_std"]
        kw = dict(color=LR, edgecolor="white")
        if c.startswith("transfer"):
            kw["hatch"] = "//"
        if c.startswith("truncate"):
            kw["alpha"] = 0.5
        ax.bar(i, m, yerr=sd, capsize=3, **kw)
        lbl(ax, i, m + sd, f"{m:.3f}")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylim(0.85, 0.97)
    ax.set_ylabel("5-fold CV accuracy (mean ± 1 SD)")
    ax.legend(handles=[Patch(color=LR, label="same-variant train / validate (V0–V4)"),
                       Patch(facecolor=LR, hatch="//", edgecolor="white", label="train on V0, validate on V4"),
                       Patch(color=LR, alpha=0.5, label="body truncated to first N words (V0)")], fontsize=7.5, loc="upper right")
    ax.set_title("E6 shortcut ablation, FINAL configuration (LR)", fontsize=9)
    common.save_fig(fig, "fig07_shortcut_ablation")


def fig08():
    from sklearn.metrics import confusion_matrix
    p = T("final_test_predictions")
    ft = T("final_test").set_index("name")
    f = p[p.name == "FINAL_LR"]
    cm = confusion_matrix(f["y_true"], f["y_pred"], labels=[0, 1])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    a1.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            a1.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    a1.set_xticks([0, 1]); a1.set_xticklabels(["REAL", "FAKE"]); a1.set_yticks([0, 1]); a1.set_yticklabels(["REAL", "FAKE"])
    a1.set_xlabel("predicted label"); a1.set_ylabel("true label"); a1.set_title(f"FINAL_LR on the test set (n = {len(f)})")
    styles = {"FINAL_LR": (LR, "-"), "DESHORTCUT_LR_V4": (LR, "--"), "FINAL_LR_on_V4_test": (LR, ":"),
              "E3_MultinomialNB": (GREY, "-"), "E3_RandomForest": (LGREY, "-"), "B1_style6_LR": ("black", "-.")}
    for name, (col, ls) in styles.items():
        d = p[p.name == name]
        fpr, tpr, _ = roc_curve(d["y_true"], d["y_score"].astype(float))
        a2.plot(fpr, tpr, color=col, ls=ls, lw=1.3, label=f"{name} (AUC {ft.loc[name, 'roc_auc']:.3f})")
    a2.plot([0, 1], [0, 1], color=LGREY, ls=":", lw=1)
    a2.set_xlabel("false positive rate (REAL predicted as FAKE)"); a2.set_ylabel("true positive rate (FAKE detected)")
    a2.set_title("Test-set ROC curves"); a2.legend(fontsize=7, loc="lower right")
    common.save_fig(fig, "fig08_confusion_roc")


def fig09():
    top = T("e8_top_coefs")
    show = lambda s: s.replace(" ", "␣")
    fig, axes = plt.subplots(1, 2, figsize=(11, 7.5))
    for ax, d, col in ((axes[0], "FAKE", FAKE), (axes[1], "REAL", REAL)):
        t = top[top.direction == d].iloc[::-1]
        ax.barh([f"{r}. {show(f)}" for r, f in zip(t["rank"], t["feature"])], t["coef"], color=col)
        ax.set_title(f"Top 30 character n-grams pushing towards {d}")
        ax.set_xlabel("logistic-regression coefficient (FINAL_LR, trained on all dev data)")
        ax.tick_params(axis="y", labelsize=8)
    fig.suptitle("E8: largest FINAL_LR coefficients (␣ = space; char_wb n-grams are padded with spaces at word edges)", fontsize=9)
    common.save_fig(fig, "fig09_top_coefficients")


def fig10():
    bk = T("e6_length_buckets")
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    ax.bar(bk["bucket"].astype(str), bk["accuracy"], color=LR)
    for i, (a, n) in enumerate(zip(bk["accuracy"], bk["n"])):
        ax.text(i, a + 0.004, f"{a:.3f}\n(n = {int(float(n))})", ha="center", fontsize=8)
    ax.set_ylim(0.8, 1.0)
    ax.set_xlabel("body length (regex word tokens)")
    ax.set_ylabel("out-of-fold accuracy (5-fold CV)")
    ax.set_title("FINAL configuration: accuracy by body length (V0, dev set)", fontsize=9)
    common.save_fig(fig, "fig10_accuracy_by_length")


def fig11():
    ep, s = T("e9_cv_epochs"), T("e9_summary")
    fig, a1 = plt.subplots(figsize=(6.3, 3.9))
    for _, d in ep.groupby("fold"):
        a1.plot(d["epoch"], d["val_accuracy"], color=CNN, alpha=0.35, lw=1)
    a1.errorbar(s["epoch"], s["val_accuracy_mean"], yerr=s["val_accuracy_std"], color=CNN, marker="o", capsize=2,
                label="validation accuracy (mean ± 1 SD; thin lines = folds)")
    a1.axvline(8, color="black", ls="--", lw=1, label="E* = 8 (= epoch budget)")
    a1.set_xlabel("epoch"); a1.set_ylabel("validation accuracy")
    b1 = a1.twinx()
    b1.plot(s["epoch"], s["train_loss_mean"], color=GREY, marker="s", label="training loss (mean)")
    b1.set_ylabel("training loss (BCE)", color=GREY)
    h1, l1 = a1.get_legend_handles_labels()
    h2, l2 = b1.get_legend_handles_labels()
    a1.legend(h1 + h2, l1 + l2, loc="center right", fontsize=7.5)
    a1.set_title("E9 TextCNN 5-fold CV curves (8-epoch budget; see fig15 for 60 epochs)", fontsize=9)
    common.save_fig(fig, "fig11_textcnn_curve")


def fig12():
    ft = T("final_test").set_index("name")
    cnn = T("final_test_textcnn")
    cr = cnn[cnn.seed.astype(str).isin(["42", "43", "44"])]["accuracy"].astype(float)
    e10 = T("e10_summary").set_index("setting")
    bars = [("TF-IDF + LR\n(FINAL_LR)", ft.loc["FINAL_LR", "accuracy"], 0, LR, None),
            ("FINAL_LR\non V4 text", ft.loc["FINAL_LR_on_V4_test", "accuracy"], 0, LR, "//"),
            ("LR trained\non V4", ft.loc["DESHORTCUT_LR_V4", "accuracy"], 0, LR, "xx"),
            ("TextCNN\n(8 epochs)", cr.mean(), cr.std(ddof=1), CNN, None),
            ("DistilBERT T1\n(head 510)", e10.loc["T1", "accuracy_mean"], e10.loc["T1", "accuracy_std"], B1, None),
            ("DistilBERT T1\non V4 text", e10.loc["T1->V4 test", "accuracy_mean"], e10.loc["T1->V4 test", "accuracy_std"], B1, "//"),
            ("DistilBERT T2\n(trained on V4)", e10.loc["T2", "accuracy_mean"], e10.loc["T2", "accuracy_std"], B1, "xx"),
            ("DistilBERT T3\n(head+tail)", e10.loc["T3", "accuracy_mean"], e10.loc["T3", "accuracy_std"], B3, None)]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for i, (n, m, sd, col, h) in enumerate(bars):
        ax.bar(i, m, yerr=sd, capsize=3, color=col, hatch=h, edgecolor="white")
        lbl(ax, i, m + sd, f"{m:.3f}", fs=8)
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels([b[0] for b in bars], fontsize=7.5)
    ax.set_ylim(0.85, 1.0)
    ax.set_ylabel("test accuracy (n = 1212)")
    ax.legend(handles=[Patch(color="grey", label="trained and tested on original text (V0)"),
                       Patch(facecolor="grey", hatch="//", edgecolor="white", label="trained on V0, tested on V4"),
                       Patch(facecolor="grey", hatch="xx", edgecolor="white", label="trained and tested on V4")],
              fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    ax.set_title("E7 / E9 / E10: held-out test accuracy (V4 = shortcut-masked text; error bars = ±1 SD over 3 seeds, "
                 "LR is deterministic)", fontsize=9)
    common.save_fig(fig, "fig12_bert_vs_lr")


if __name__ == "__main__":
    for f in (fig01, fig03, fig04, fig05, fig06, fig07, fig08, fig09, fig10, fig11, fig12):
        f()
        print("redrawn", f.__name__)
