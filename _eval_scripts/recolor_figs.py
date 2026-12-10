# -*- coding: utf-8 -*-
"""D25：报告用数据图换用明亮配色（不训练、不预测、不改任何结果表）。
1) 像素级换色：原图由 src/ 中各脚本用 Office 2007 配色（#4f81bd 等）与 matplotlib 默认 tab10 画出。
   把每个像素看作"某个旧色 × a + 白 × w（其余为黑）"，按最小二乘求 a、w，残差足够小时换成同样比例的新色。
   抗锯齿边缘、半透明填充、白色斜线都按同一比例换色；灰、黑、白像素（文字、坐标轴、网格）不动。
   只对 src/ 脚本画出的原图运行一次（--backup-dir 保留原图）；已更接近新色的像素不动，对已换色的图重复运行只会改动极少数边缘像素。
2) fig03–fig05、fig29、fig31 含灰色数据元素（灰色像素无法与文字区分），按已存结果表重画，绘图代码与
   s21_figure_qc.py（fig03–fig05）、s31_plan_fill_bert.py（fig29）、s30_plan_fill.py（fig31）相同，只改颜色
   （fig03、fig04 标题中的颜色说明随之改为 dark blue / light blue）。
   数据只读 outputs/tables/e3_best、e4_summary、e5_path_summary、outputs/f_best.json，
   outputs/plan_fill/z1_attr_share、z1_attr_test、z3_summary、z3_clusters。
用法（base 环境）：python -I _eval_scripts/recolor_figs.py [--backup-dir DIR]
"""
import sys
import shutil
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "outputs" / "figures"
PF = ROOT / "outputs" / "plan_fill"

# 旧色 → 新色（与 report_build/drawio/make_drawio.py 的流程图配色一致）
MAP = {"#4f81bd": "#0072BD", "#1f77b4": "#0072BD",       # 蓝
       "#c0504d": "#D95319", "#ff7f0e": "#D95319",       # 红 → 朱红
       "#9bbb59": "#77AC30", "#2ca02c": "#77AC30",       # 绿
       "#f4b183": "#EDB120",                             # 浅橙 → 金黄
       "#9dc3e6": "#4DBEEE",                             # 浅蓝 → 青
       "#8064a2": "#7E2F8E"}                             # 紫
NEW = {"BLUE": "#0072BD", "VERM": "#D95319", "GREEN": "#77AC30", "GOLD": "#EDB120", "CYAN": "#4DBEEE", "PURPLE": "#7E2F8E"}

PIXEL_FIGS = ["fig07_shortcut_ablation",
              "fig09_top_coefficients", "fig12_bert_vs_lr", "fig13_transfer_decomposition", "fig15_textcnn_60_epochs",
              "fig16_bert_truncation_cv", "fig19_o1_stress_test", "fig20_reliability", "fig21_risk_coverage",
              "fig22_error_breakdown", "fig23_external_stress", "fig24_external_by_group", "fig25_external_seeds"]


def rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float) / 255


def recolor(path, tol=0.03, amin=0.04):
    im = Image.open(path)
    mode = im.mode
    arr = np.asarray(im.convert("RGBA")).astype(float) / 255
    P = arr[..., :3].reshape(-1, 3)
    best = np.full(len(P), np.inf)
    out = P.copy()
    chroma = P.max(1) - P.min(1)
    # 已经更接近某个新色的像素不动（保证重复运行不再改变）
    for c in sorted(set(MAP.values())):
        A = np.stack([rgb(c), np.ones(3)], 1)
        coef = P @ np.linalg.pinv(A).T
        res = np.abs(coef @ A.T - P).max(1)
        best = np.minimum(best, np.where(coef[:, 0] >= amin, res, np.inf))
    guard = best.copy()
    for old, new in MAP.items():
        A = np.stack([rgb(old), np.ones(3)], 1)          # 3×2：旧色、白
        coef = P @ np.linalg.pinv(A).T                   # (n,2)：a, w
        res = np.abs(coef @ A.T - P).max(1)
        a, w = coef[:, 0], coef[:, 1]
        ok = (res < tol) & (a >= amin) & (w >= -0.03) & (a + w <= 1.03) & (chroma > 0.03) & (res < best)
        out[ok] = np.clip(a[ok, None] * rgb(new) + w[ok, None], 0, 1)
        best[ok] = res[ok]
    n = int((best < guard).sum())
    arr[..., :3] = out.reshape(arr.shape[:2] + (3,))
    res_im = Image.fromarray((arr * 255 + 0.5).astype(np.uint8), "RGBA")
    if mode != "RGBA":
        res_im = res_im.convert(mode)
    res_im.save(path, dpi=im.info.get("dpi", (200, 200)))
    return n


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.clf()


def s21_figs():
    """fig03–fig05，代码同 s21_figure_qc.py（font.size 9）。"""
    import json
    plt = _plt()
    T = lambda f: pd.read_csv(ROOT / "outputs" / "tables" / f"{f}.csv")
    SD = "error bars = ±1 SD over 5 folds"
    with plt.rc_context({"font.size": 9}):
        b = T("e3_best").sort_values("accuracy_mean")
        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        cols = [NEW["BLUE"] if m == "LR" else NEW["CYAN"] for m in b["model"]]
        ax.barh(b["config"], b["accuracy_mean"], xerr=b["accuracy_std"], color=cols, capsize=3)
        for i, (m, s) in enumerate(zip(b["accuracy_mean"], b["accuracy_std"])):
            ax.text(m + s + 0.002, i, f"{m:.4f}", va="center", fontsize=8)
        ax.set_xlim(0.8, 0.975)
        ax.set_xlabel(f"5-fold grouped CV accuracy (mean; {SD})")
        ax.set_title("E3 model comparison (REF word TF-IDF, best hyper-parameter per model; dark blue = logistic regression)", fontsize=9)
        _save(fig, "fig03_model_comparison"); plt.close(fig)

        s = T("e4_summary")
        win = json.load(open(ROOT / "outputs" / "f_best.json", encoding="utf-8"))["winners"]
        groups = list(dict.fromkeys(s["group"]))
        fig, axes = plt.subplots(1, 5, figsize=(16, 3.9), sharey=True)
        for ax, g in zip(axes, groups):
            d = s[s.group == g]
            ax.bar(range(len(d)), d["accuracy_mean"], yerr=d["accuracy_std"], capsize=3,
                   color=[NEW["BLUE"] if c == win[g] else NEW["CYAN"] for c in d["config"]])
            ax.set_xticks(range(len(d)))
            ax.set_xticklabels([c.split(":", 1)[1] for c in d["config"]], rotation=35, ha="right", fontsize=8)
            ax.set_title(g, fontsize=9)
        axes[0].set_ylim(0.72, 0.97)
        axes[0].set_ylabel("5-fold CV accuracy (mean ± 1 SD)")
        fig.suptitle("E4 feature ablation (LR, C=100); dark blue = chosen by the paired simplest-first rule, light blue = alternatives", fontsize=10)
        _save(fig, "fig04_feature_ablation"); plt.close(fig)

        s = T("e5_path_summary")
        cb = 10.0
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.9))
        s2 = s[s.penalty == "L2"].sort_values("C")
        a1.errorbar(s2["C"], s2["train_accuracy_mean"], yerr=s2["train_accuracy_std"], marker="o", color=NEW["VERM"], capsize=2, label="training folds")
        a1.errorbar(s2["C"], s2["accuracy_mean"], yerr=s2["accuracy_std"], marker="o", color=NEW["BLUE"], capsize=2, label="validation fold")
        a1.axvline(cb, color="black", ls="--", lw=1, label="C_best = 10")
        a1.set_xscale("log")
        a1.set_xlabel("C (inverse regularisation strength, log scale)")
        a1.set_ylabel("accuracy (mean ± 1 SD over 5 folds)")
        a1.set_title("L2 logistic regression: training vs validation")
        a1.legend(fontsize=8)
        s1 = s[s.penalty == "L1"].sort_values("C")
        a2.errorbar(s1["C"], s1["accuracy_mean"], yerr=s1["accuracy_std"], marker="o", color=NEW["BLUE"], capsize=2)
        a2.set_xscale("log")
        a2.set_xlabel("C (log scale)")
        a2.set_ylabel("validation accuracy (mean ± 1 SD)", color=NEW["BLUE"])
        b2 = a2.twinx()
        b2.plot(s1["C"], s1["n_nonzero_mean"], marker="s", color=NEW["VERM"])
        b2.set_yscale("log")
        b2.set_ylabel("non-zero coefficients (mean over folds, log scale)", color=NEW["VERM"])
        a2.set_title("L1 logistic regression: accuracy vs sparsity")
        _save(fig, "fig05_validation_curve"); plt.close(fig)


def fig29():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    M = pd.read_csv(PF / "z1_attr_share.csv")
    T = pd.read_csv(PF / "z1_attr_test.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axes[0]
    data = [M.lr_share, M.share_std, M.share_det]
    bp = ax.boxplot(data, showfliers=False, widths=0.5, patch_artist=True)
    for p, c in zip(bp["boxes"], [NEW["PURPLE"], NEW["BLUE"], NEW["VERM"]]):
        p.set_facecolor(c)
        p.set_alpha(0.6)
    for k, v in enumerate(data):
        ax.scatter(np.full(len(v), k + 1) + np.random.default_rng(k).uniform(-0.15, 0.15, len(v)), v, s=3, alpha=0.25, color="k")
        ax.text(k + 1, 1.02, f"mean {np.mean(v):.3f}", ha="center", fontsize=8, transform=ax.get_xaxis_transform())
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["LR baseline\n(linear SHAP, reference)", "STD\n(integrated gradients)", "detector\n(integrated gradients)"], fontsize=8)
    ax.set_ylabel("share of |attribution| on shortcut tokens")
    ax.set_title("(a) Shortcut-token attribution share per document (dev fold 0)", fontsize=9, pad=16)
    ax.grid(axis="y", alpha=0.3)
    ax = axes[1]
    ax.scatter(M.share_std, M.share_det, s=6, alpha=0.4, color=NEW["BLUE"])
    lim = max(M.share_std.max(), M.share_det.max()) * 1.05
    ax.plot([0, lim], [0, lim], "k--", lw=0.8)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("STD share")
    ax.set_ylabel("detector share")
    t0_ = T.iloc[0]
    ax.set_title(f"(b) Paired shares (below the diagonal: detector lower)\nWilcoxon p = {t0_.p_value:.2g}, n = {int(t0_.n)}", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig29_attr_share.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig31():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Z = pd.read_csv(PF / "z3_summary.csv")
    S = Z[Z.table == "summary"]
    PC = Z[Z.table == "per_cluster"].copy()
    PC["cluster"] = PC.cluster.astype(int)
    CL = pd.read_csv(PF / "z3_clusters.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.6]})
    ax = axes[0]
    keys = [("FINAL_LR", "V0"), ("STD", "V0"), ("detector", "V0"), ("detector", "MQ")]
    keys = [k for k in keys if ((S.model == k[0]) & (S.input == k[1])).any()]
    x = np.arange(len(keys))
    for j, (s, col) in enumerate((("original", NEW["BLUE"]), ("topic", NEW["VERM"]))):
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
    cols = [NEW["PURPLE"], NEW["BLUE"], NEW["VERM"], NEW["GOLD"]]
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
    fig.savefig(FIG / "fig31_topic_split.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backup-dir")
    a = ap.parse_args()
    if a.backup_dir:
        bd = Path(a.backup_dir)
        bd.mkdir(parents=True, exist_ok=True)
        for f in PIXEL_FIGS + ["fig03_model_comparison", "fig04_feature_ablation", "fig05_validation_curve",
                               "fig29_attr_share", "fig31_topic_split"]:
            shutil.copy2(FIG / f"{f}.png", bd / f"{f}.png")
    for f in PIXEL_FIGS:
        print(f, recolor(FIG / f"{f}.png"), "pixels recoloured")
    s21_figs()
    fig29()
    fig31()
    print("fig03, fig04, fig05, fig29, fig31 redrawn")
