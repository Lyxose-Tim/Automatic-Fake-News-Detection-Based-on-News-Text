# -*- coding: utf-8 -*-
"""D26：报告用数据图的中文版重绘（不训练、不预测、不改任何结果表、不读测试文本）。
在 D25 明亮配色的基础上：图中文字改为中文；去掉图内的解释性标题与备注（图题由报告给出）；
字号按报告中的实际宽度放大。绘图逻辑与数据来源同原脚本：
  fig03–fig05、fig07、fig09、fig12  ← src/s21_figure_qc.py（outputs/tables 中的 e3_best、e4_summary、f_best.json、
                                      e5_path_summary、e6_summary、e8_top_coefs、final_test、final_test_textcnn、e10_summary）
  fig13、fig16                      ← src/s18_posthoc3.py（p8_shapley_summary、p9_shapley、p4_bert_cv_summary、e6_summary）
  fig15                             ← src/s20_textcnn_converge.py（p12_summary、e5_path_folds）
  fig19–fig22                       ← src/s26_opt.py、src/s26b_opt_post.py（o1_summary、o1_oof、o3_abstention、o4_errors_by_group）
  fig23–fig25                       ← src/s28_ext.py（x1_results、x1_by_group、x1b_seed_results）
  fig29、fig31                      ← src/s31_plan_fill_bert.py、src/s30_plan_fill.py（z1_attr_share、z1_attr_test、z3_summary、z3_clusters）
本脚本取代 D25 的 recolor_figs.py。CUMCM 环境（fig20 需要 opt_lib）：python -I _eval_scripts/redraw_zh_figs.py
"""
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import config
import common
import opt_lib as ol
import s26b_opt_post as s26b

FIG = config.FIG_DIR
TAB = config.TABLE_DIR
BLUE, VERM, GREEN, GOLD, CYAN, PURPLE = "#0072BD", "#D95319", "#77AC30", "#EDB120", "#4DBEEE", "#7E2F8E"
INK, GRID = "#1F2937", "#9CA3AF"
FORM_COL = {"V0": BLUE, "Q": CYAN, "M": GOLD, "MQ": VERM}
FORMS = ("V0", "Q", "M", "MQ")
plt.rcParams.update({
    "font.family": ["Arial", "Microsoft YaHei", "DejaVu Sans"], "font.size": 10, "axes.titlesize": 10,
    "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
    "axes.edgecolor": "#4B5563", "axes.linewidth": 0.8, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "legend.frameon": False, "hatch.linewidth": 1.0})
T = lambda f: common.read_csv(TAB / f"{f}.csv")
HATCH_LEGEND = [Patch(facecolor="white", edgecolor=INK, label="原文训练、原文测试"),
                Patch(facecolor="white", edgecolor=INK, hatch="///", label="原文训练、去捷径文本测试"),
                Patch(facecolor="white", edgecolor=INK, hatch="xxx", label="去捷径文本训练与测试")]


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("redrawn", name)


def ygrid(ax):
    ax.grid(axis="y", color=GRID, alpha=0.35, lw=0.6)
    ax.set_axisbelow(True)


def vlabel(ax, x, top, txt, fs=8.5, dy=0.002):
    ax.text(x, top + dy, txt, ha="center", va="bottom", fontsize=fs)


# ------------------------------------------------------------------ 附图 E1–E3
def fig03():
    b = T("e3_best").sort_values("accuracy_mean")
    zh = {"LR": "逻辑回归", "MultinomialNB": "多项式朴素贝叶斯", "LinearSVC": "线性 SVM",
          "PassiveAggressive": "被动攻击算法", "RandomForest": "随机森林", "kNN": "k 近邻"}
    names = [f"{zh[m]}（{c.split('|', 1)[1]}）" for m, c in zip(b["model"], b["config"])]
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    ax.barh(names, b["accuracy_mean"], xerr=b["accuracy_std"], color=[BLUE if m == "LR" else CYAN for m in b["model"]],
            capsize=3, height=0.62)
    for i, (m, s) in enumerate(zip(b["accuracy_mean"], b["accuracy_std"])):
        ax.text(m + s + 0.002, i, f"{m:.4f}", va="center", fontsize=8.5)
    ax.set_xlim(0.8, 0.975)
    ax.set_xlabel("5 折分组 CV 准确率（均值 ± SD）")
    ax.grid(axis="x", color=GRID, alpha=0.35, lw=0.6); ax.set_axisbelow(True)
    save(fig, "fig03_model_comparison")


def fig04():
    s = T("e4_summary")
    win = json.load(open(config.OUT_DIR / "f_best.json", encoding="utf-8"))["winners"]
    title = {"A_field": "输入字段", "B_weighting": "加权方式", "C_ngram": "n-gram 类型", "D_max_features": "词表大小",
             "E_stopwords": "停用词"}
    tick = {"title": "标题", "text": "正文", "title+text": "标题\n+正文", "title+text+consistency": "标题\n+正文\n+一致性",
            "binary": "二值", "count": "词频", "tfidf": "TF-IDF", "tfidf+sublinear": "TF-IDF\n（次线性）",
            "unlimited": "不限", "none": "保留", "english": "去除英文\n停用词",
            "word(1,1)": "词\n(1,1)", "word(1,2)": "词\n(1,2)", "word(1,3)": "词\n(1,3)", "char_wb(3,5)": "字符\n(3,5)"}
    fig, axes = plt.subplots(1, 5, figsize=(10.0, 3.3), sharey=True, gridspec_kw={"width_ratios": [4, 4, 4, 4, 2.4]})
    for ax, g in zip(axes, list(dict.fromkeys(s["group"]))):
        d = s[s.group == g]
        ax.bar(range(len(d)), d["accuracy_mean"], yerr=d["accuracy_std"], capsize=3, width=0.68,
               color=[BLUE if c == win[g] else CYAN for c in d["config"]])
        ax.set_xticks(range(len(d)))
        ax.set_xticklabels([tick.get(c.split(":", 1)[1], c.split(":", 1)[1]) for c in d["config"]], fontsize=8.5)
        ax.set_title(title[g])
        ax.set_ylim(0.72, 0.97)
        ygrid(ax)
    axes[0].set_ylabel("5 折 CV 准确率（均值 ± SD）")
    fig.legend(handles=[Patch(color=BLUE, label="按规则选中"), Patch(color=CYAN, label="其他候选")], loc="upper center",
               bbox_to_anchor=(0.5, 0.0), ncol=2)
    fig.tight_layout()
    save(fig, "fig04_feature_ablation")


def fig05():
    s = T("e5_path_summary")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.8, 3.4))
    s2 = s[s.penalty == "L2"].sort_values("C")
    a1.errorbar(s2["C"], s2["train_accuracy_mean"], yerr=s2["train_accuracy_std"], marker="o", ms=4, color=VERM, capsize=2, label="训练折")
    a1.errorbar(s2["C"], s2["accuracy_mean"], yerr=s2["accuracy_std"], marker="o", ms=4, color=BLUE, capsize=2, label="验证折")
    a1.axvline(10.0, color=INK, ls="--", lw=1, label="选定 C = 10")
    a1.set_xscale("log"); a1.set_xlabel("C（对数坐标）"); a1.set_ylabel("准确率（5 折均值 ± SD）")
    a1.set_title("(a) L2 正则"); a1.legend(loc="lower right"); a1.grid(color=GRID, alpha=0.35, lw=0.6)
    s1 = s[s.penalty == "L1"].sort_values("C")
    a2.errorbar(s1["C"], s1["accuracy_mean"], yerr=s1["accuracy_std"], marker="o", ms=4, color=BLUE, capsize=2)
    a2.set_xscale("log"); a2.set_xlabel("C（对数坐标）"); a2.set_ylabel("验证准确率", color=BLUE)
    b2 = a2.twinx()
    b2.plot(s1["C"], s1["n_nonzero_mean"], marker="s", ms=4, color=VERM)
    b2.set_yscale("log"); b2.set_ylabel("非零系数个数（对数坐标）", color=VERM)
    a2.set_title("(b) L1 正则"); a2.grid(color=GRID, alpha=0.35, lw=0.6)
    fig.tight_layout()
    save(fig, "fig05_validation_curve")


# ------------------------------------------------------------------ 正文图 4–6
def fig07():
    s = T("e6_summary").set_index("config")
    order = ["same:V0", "same:V1", "same:V2", "same:V3", "same:V4", "transfer:V0->V4"] + [f"truncate:{n}" for n in (50, 100, 200, 400)]
    names = ["V0", "V1", "V2", "V3", "V4", "V0 训练\nV4 验证", "前 50", "前 100", "前 200", "前 400"]
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    for i, c in enumerate(order):
        m, sd = s.loc[c, "accuracy_mean"], s.loc[c, "accuracy_std"]
        col = CYAN if c.startswith("truncate") else BLUE
        ax.bar(i, m, yerr=sd, capsize=3, color=col, edgecolor="white", hatch="///" if c.startswith("transfer") else None, width=0.7)
        vlabel(ax, i, m + sd, f"{m:.3f}")
    ax.set_xticks(range(len(order))); ax.set_xticklabels(names)
    ax.set_ylim(0.85, 0.97); ax.set_ylabel("5 折 CV 准确率（均值 ± SD）")
    ax.legend(handles=[Patch(color=BLUE, label="同一变体训练与验证"),
                       Patch(facecolor=BLUE, hatch="///", edgecolor="white", label="V0 训练、V4 验证"),
                       Patch(color=CYAN, label="正文截断为前 N 词（V0）")], loc="upper right", fontsize=8.5)
    ygrid(ax)
    save(fig, "fig07_shortcut_ablation")


def fig09():
    top = T("e8_top_coefs")
    show = lambda s: s.replace(" ", "␣")
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 6.2))
    for ax, d, col, tt in ((axes[0], "FAKE", VERM, "(a) 推向 FAKE 的前 30 个"), (axes[1], "REAL", BLUE, "(b) 推向 REAL 的前 30 个")):
        t = top[top.direction == d].iloc[::-1]
        ax.barh([f"{r}. {show(f)}" for r, f in zip(t["rank"], t["feature"])], t["coef"], color=col, height=0.7)
        ax.set_title(tt); ax.set_xlabel("逻辑回归系数")
        ax.tick_params(axis="y", labelsize=8.5)
        ax.grid(axis="x", color=GRID, alpha=0.35, lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "fig09_top_coefficients")


def fig12():
    ft = T("final_test").set_index("name")
    cnn = T("final_test_textcnn")
    cr = cnn[cnn.seed.astype(str).isin(["42", "43", "44"])]["accuracy"].astype(float)
    e10 = T("e10_summary").set_index("setting")
    bars = [("LR 基线", ft.loc["FINAL_LR", "accuracy"], 0, BLUE, None),
            ("LR 基线", ft.loc["FINAL_LR_on_V4_test", "accuracy"], 0, BLUE, "///"),
            ("LR 基线", ft.loc["DESHORTCUT_LR_V4", "accuracy"], 0, BLUE, "xxx"),
            ("TextCNN", cr.mean(), cr.std(ddof=1), GREEN, None),
            ("DistilBERT\n只取开头", e10.loc["T1", "accuracy_mean"], e10.loc["T1", "accuracy_std"], VERM, None),
            ("DistilBERT\n只取开头", e10.loc["T1->V4 test", "accuracy_mean"], e10.loc["T1->V4 test", "accuracy_std"], VERM, "///"),
            ("DistilBERT\n只取开头", e10.loc["T2", "accuracy_mean"], e10.loc["T2", "accuracy_std"], VERM, "xxx"),
            ("DistilBERT\n头尾截断", e10.loc["T3", "accuracy_mean"], e10.loc["T3", "accuracy_std"], GOLD, None)]
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    for i, (n, m, sd, col, h) in enumerate(bars):
        ax.bar(i, m, yerr=sd, capsize=3, color=col, hatch=h, edgecolor="white", width=0.72)
        vlabel(ax, i, m + sd, f"{m:.3f}")
    ax.set_xticks(range(len(bars))); ax.set_xticklabels([b[0] for b in bars], fontsize=8.5)
    ax.set_ylim(0.85, 1.0); ax.set_ylabel("测试集准确率（n = 1212）")
    ax.legend(handles=HATCH_LEGEND, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    ygrid(ax)
    save(fig, "fig12_bert_vs_lr")


def fig13():
    sh = pd.concat([T("p8_shapley_summary"), T("p9_shapley")[lambda d: d.model == "LR_matched"]], ignore_index=True)
    items = [("phi_content", "内容线索\n（Shapley φ_A）"), ("phi_quote", "引号风格\n（Shapley φ_B）"), ("artefact (MQ-V4)", "空格伪影\n（MQ − V4）")]
    models = [("LR FINAL", "LR 基线", BLUE), ("LR_matched", "LR（输入与 BERT 对齐）", PURPLE),
              ("BERT T1", "DistilBERT 只取开头", VERM), ("BERT T3", "DistilBERT 头尾截断", GOLD)]
    fig, ax = plt.subplots(figsize=(7.6, 3.5))
    w = 0.2
    for i, (m, lab, col) in enumerate(models):
        d = sh[sh.model == m].set_index("item")
        x = np.arange(len(items)) + (i - 1.5) * w
        ms, ss = [d.loc[k, "mean"] for k, _ in items], [d.loc[k, "std"] for k, _ in items]
        ax.bar(x, ms, w, yerr=ss, capsize=3, color=col, label=lab)
        for xi, mi, si in zip(x, ms, ss):
            ax.text(xi, mi + si + 0.002 if mi >= 0 else mi - si - 0.007, f"{mi:.3f}", ha="center", fontsize=7.5)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(np.arange(len(items))); ax.set_xticklabels([b for _, b in items])
    ax.set_ylabel("相对 V0 的准确率下降")
    ax.set_ylim(-0.015, 0.062)
    ax.legend(loc="upper right", fontsize=8.5)
    ygrid(ax)
    save(fig, "fig13_transfer_decomposition")


# ------------------------------------------------------------------ 附图 E4、E5
def fig15():
    s = T("p12_summary")
    e5 = T("e5_path_folds")
    lr = e5[e5.config == "L2|C=10"]["accuracy"].mean()
    e_star, plateau = int(s["E_star"].iloc[0]), int(s["plateau_epoch"].iloc[0])
    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    ax.fill_between(s["epoch"], s["val_accuracy_mean"] - s["val_accuracy_std"], s["val_accuracy_mean"] + s["val_accuracy_std"],
                    color=GREEN, alpha=0.22, lw=0, label="±1 SD（5 折）")
    ax.plot(s["epoch"], s["val_accuracy_mean"], color=GREEN, marker="o", ms=3, label="TextCNN 验证准确率")
    ax.axhline(lr, color=BLUE, ls="--", lw=1.2, label=f"LR 基线 CV = {lr:.3f}")
    ax.axvline(8, color=PURPLE, ls=":", lw=1.2, label="原预算 8 个 epoch")
    ax.axvline(e_star, color=VERM, ls="--", lw=1.2, label=f"峰值 E* = {e_star}")
    ax.axvline(plateau, color=INK, ls=":", lw=1.2, label=f"平台起点 = {plateau}")
    ax.set_xlabel("epoch"); ax.set_ylabel("5 折 CV 准确率")
    ax.set_ylim(0.8, 0.97)
    ax.legend(loc="lower right", fontsize=8.5)
    ygrid(ax)
    save(fig, "fig15_textcnn_60_epochs")


def fig16():
    p4 = T("p4_bert_cv_summary").set_index(["config", "eval_text"])
    e6 = T("e6_summary").set_index("config")
    groups = [("原文训练与验证（V0）", [(e6.loc["same:V0", "accuracy_mean"], e6.loc["same:V0", "accuracy_std"]),
                                     (p4.loc[("T1cv", "V0"), "accuracy_mean"], p4.loc[("T1cv", "V0"), "accuracy_std"]),
                                     (p4.loc[("T3cv", "V0"), "accuracy_mean"], p4.loc[("T3cv", "V0"), "accuracy_std"])]),
              ("去捷径文本训练与验证（V4）", [(e6.loc["same:V4", "accuracy_mean"], e6.loc["same:V4", "accuracy_std"]),
                                           (p4.loc[("T2cv", "V4"), "accuracy_mean"], p4.loc[("T2cv", "V4"), "accuracy_std"]),
                                           (p4.loc[("T4cv", "V4"), "accuracy_mean"], p4.loc[("T4cv", "V4"), "accuracy_std"])])]
    labs = [("LR 基线", BLUE), ("DistilBERT 只取开头", VERM), ("DistilBERT 头尾截断", GOLD)]
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    w = 0.26
    for gi, (gname, bars) in enumerate(groups):
        for bi, ((mu, sd), (lab, col)) in enumerate(zip(bars, labs)):
            x = gi + (bi - 1) * w
            ax.bar(x, mu, w, yerr=sd, capsize=3, color=col, hatch="///" if gi == 1 else None, edgecolor="white",
                   label=lab if gi == 0 else None)
            vlabel(ax, x, mu + sd, f"{mu:.3f}", fs=8)
    ax.set_xticks([0, 1]); ax.set_xticklabels([g for g, _ in groups])
    ax.set_ylim(0.88, 0.99); ax.set_ylabel("5 折 CV 准确率（均值 ± SD）")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    ygrid(ax)
    save(fig, "fig16_bert_truncation_cv")


# ------------------------------------------------------------------ 正文图 7、8、10
def fig19():
    summ = common.read_csv(ol.OPT_DIR / "o1_summary.csv")
    names = {"P1": "STD", "P2": "STD-Q", "P3": "ROB-M", "P4": "ROB-Q", "P5": "QN", "P6": "MIX", "P7": "MIX-M"}
    sc = list(names)
    fig, ax = plt.subplots(figsize=(8.0, 3.4))
    w = 0.2
    for j, inp in enumerate(FORMS):
        d = summ[summ.input == inp].set_index("scheme").loc[sc]
        ax.bar(np.arange(len(sc)) + (j - 1.5) * w, d["accuracy_mean"], w, yerr=d["accuracy_std"], capsize=2,
               color=FORM_COL[inp], label=f"输入 {inp}")
    ax.set_xticks(range(len(sc))); ax.set_xticklabels([names[s] for s in sc])
    ax.set_ylim(0.84, 1.0); ax.set_ylabel("5 折 CV 准确率（均值 ± SD）")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ygrid(ax)
    save(fig, "fig19_o1_stress_test")


def fig20_21():
    o, sel, bb = s26b.final_oof("V0")
    y = o.y_true.to_numpy()
    T_cf, _ = s26b.crossfit(o)
    p0, p_cf = ol.sigmoid(o.z), ol.sigmoid(o.z / T_cf)
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4))
    edges = np.linspace(0, 1, 16)
    for ax, (nm, p) in zip(axes, (("校准前（T = 1）", p0), ("交叉拟合温度缩放后", p_cf))):
        conf = np.maximum(p, 1 - p)
        pred = (p > 0.5).astype(int)
        idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, 14)
        xs, ys, ns = [], [], []
        for b in range(15):
            mm = idx == b
            if mm.any():
                xs.append(conf[mm].mean()); ys.append((pred[mm] == y[mm]).mean()); ns.append(int(mm.sum()))
        ax.plot([0.5, 1], [0.5, 1], "--", color=GRID, lw=1)
        ax.plot(xs, ys, "o-", color=VERM, ms=4)
        for x_, y_, n_ in zip(xs, ys, ns):
            ax.annotate(str(n_), (x_, y_), textcoords="offset points", xytext=(0, -12), fontsize=7.5, ha="center")
        ax.set_xlim(0.5, 1.0); ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("箱内平均置信度"); ax.set_ylabel("箱内准确率")
        ax.set_title(f"{nm}\nECE = {ol.ece(p, y):.4f}，Brier = {ol.brier(p, y):.4f}")
        ax.grid(color=GRID, alpha=0.35, lw=0.6)
    fig.tight_layout()
    save(fig, "fig20_reliability")
    ab = common.read_csv(ol.OPT_DIR / "o3_abstention.csv")
    cv = ab[ab.section == "curve (deliver T)"]
    dl = ab[ab.section == "deliver"].iloc[0]
    d_all, cov_d, acc_d = float(dl.delta), float(dl.coverage), float(dl.accuracy_non_abstained)
    fig, ax = plt.subplots(figsize=(5.0, 3.3))
    ax.plot(pd.to_numeric(cv.coverage, errors="coerce"), pd.to_numeric(cv.accuracy_non_abstained, errors="coerce"), "-", color=BLUE, lw=1.6)
    ax.axhline(0.99, ls="--", color=GRID, lw=1)
    ax.plot([cov_d], [acc_d], "o", color=VERM, ms=6)
    ax.annotate(f"δ = {d_all:.3f}", (cov_d, acc_d), textcoords="offset points", xytext=(10, -16), fontsize=9)
    ax.set_xlabel("覆盖率（未拒判比例）"); ax.set_ylabel("未拒判部分的准确率")
    ax.invert_xaxis(); ax.grid(color=GRID, alpha=0.35, lw=0.6)
    save(fig, "fig21_risk_coverage")


def fig22():
    eg = common.read_csv(ol.OPT_DIR / "o4_errors_by_group.csv")
    allr = eg[eg.dimension == "all"].iloc[0]
    order = [("length (n_tok)", "正文长度（词）"), ("true class", "真实类别"), ("hits any V1-V3 mask rule", "命中 V1–V3 掩码规则"),
             ("contains curly quotes", "含弯引号")]
    tick = {"yes": "是", "no": "否", ">=1000": "≥1000"}
    fig, axes = plt.subplots(1, 4, figsize=(9.0, 3.0), sharey=True, gridspec_kw={"width_ratios": [1.6, 1, 1, 1]})
    ymax = float(eg[eg.dimension != "all"].error_rate.max()) * 1.2
    for ax, (dname, tt) in zip(axes, order):
        d = eg[eg.dimension == dname]
        ax.bar(range(len(d)), d.error_rate, color=VERM, width=0.68)
        for i, r in enumerate(d.itertuples()):
            ax.text(i, r.error_rate + 0.0012, f"{r.n_errors}/{r.n}", ha="center", fontsize=7.5)
        ax.axhline(float(allr.error_rate), ls="--", color=INK, lw=0.9)
        ax.set_xticks(range(len(d))); ax.set_xticklabels([tick.get(str(g), str(g)) for g in d.group], fontsize=8.5)
        ax.set_title(tt); ax.set_ylim(0, ymax); ygrid(ax)
    axes[0].set_ylabel("错误率（折外，V0 输入）")
    fig.tight_layout()
    save(fig, "fig22_error_breakdown")


# ------------------------------------------------------------------ 正文图 9、附图 E6
def fig23():
    res = pd.read_csv(config.OUT_DIR / "ext" / "x1_results.csv", dtype={"seed": str})
    order = [("DETECTOR", "mean"), ("STD", "42"), ("ROBUST", "42"), ("LR", "-")]
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    w = 0.2
    for j, f in enumerate(FORMS):
        vals, errs = [], []
        for mname, sd in order:
            vals.append(float(res[(res.model == mname) & (res.seed == sd) & (res.input == f)].accuracy.iloc[0]))
            errs.append(float(res[(res.model == mname) & (res.seed == "std") & (res.input == f)].accuracy.iloc[0]) if mname == "DETECTOR" else 0)
        x = np.arange(len(order)) + (j - 1.5) * w
        ax.bar(x, vals, w, yerr=errs, capsize=2, color=FORM_COL[f], label=f"输入 {f}")
        for xi, v, e_ in zip(x, vals, errs):
            ax.text(xi, v + e_ + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(["detector\n（3 个种子均值）", "STD（种子 42）", "ROBUST（种子 42）", "LR 基线"])
    ax.set_ylim(0.55, 1.05); ax.set_ylabel("ISOT 样本准确率（n = 6000）")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    ygrid(ax)
    save(fig, "fig23_external_stress")


def fig24():
    gbt = pd.read_csv(config.OUT_DIR / "ext" / "x1_by_group.csv", dtype={"seed": str, "group": str})
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"width_ratios": [1, 2]})
    for ax, gname, tt in zip(axes, ["year", "subject"], ["按年份", "按 ISOT 主题类别"]):
        d = gbt[(gbt.group_type == gname) & (gbt.input == "MQ")]
        gs = sorted(d.group.unique(), key=lambda v: (d[d.group == v].n_fake.iloc[0] > 0, v))
        x = np.arange(len(gs))
        for k, (mname, lab, col) in enumerate((("DETECTOR", "detector", VERM), ("STD", "STD", CYAN), ("ROBUST", "ROBUST", GOLD),
                                                ("LR", "LR 基线", BLUE))):
            v = [float(d[(d.model == mname) & (d.group == g)].accuracy.iloc[0]) for g in gs]
            ax.bar(x + (k - 1.5) * 0.2, v, 0.2, color=col, label=lab)
        ns = [int(d[d.group == g].n.iloc[0]) for g in gs]
        cls = {g: ("REAL" if d[d.group == g].n_fake.iloc[0] == 0 else "FAKE") for g in gs}
        ax.set_xticks(x)
        ax.set_xticklabels([f"{'未知' if g == 'unknown' else g.replace(' ', chr(10))}\nn={n_}" + (f"\n{cls[g]}" if gname == "subject" else "")
                            for g, n_ in zip(gs, ns)], fontsize=8)
        ax.set_ylim(0, 1.05); ax.set_title(tt); ygrid(ax)
    axes[0].set_ylabel("MQ 输入准确率（种子 42）")
    axes[1].legend(ncol=4, loc="upper center", bbox_to_anchor=(0.3, -0.24))
    fig.tight_layout()
    save(fig, "fig24_external_by_group")


def fig25():
    res = pd.read_csv(config.OUT_DIR / "ext" / "x1b_seed_results.csv", dtype={"seed": str})
    x1 = pd.read_csv(config.OUT_DIR / "ext" / "x1_results.csv", dtype={"seed": str})
    mean = res[res.seed == "mean"].set_index(["model", "input"])["accuracy"]
    cols = {"DETECTOR": VERM, "STD": CYAN, "ROBUST": GOLD}
    fig, axes = plt.subplots(1, 4, figsize=(9.0, 3.1), sharey=True)
    off = {"42": -0.13, "43": 0.0, "44": 0.13}
    for ax, f in zip(axes, FORMS):
        for k, mname in enumerate(cols):
            d = res[(res.model == mname) & (res.input == f) & res.seed.isin(["42", "43", "44"])]
            ax.scatter([k + off[x_] for x_ in d.seed], d.accuracy, color=cols[mname], edgecolor=INK, lw=0.6, s=34, zorder=3)
            for _, r in d.iterrows():
                ax.annotate(r.seed, (k + off[r.seed], r.accuracy), xytext=(0, 5), textcoords="offset points", fontsize=6.5, ha="center")
            ax.hlines(mean[(mname, f)], k - 0.27, k + 0.27, color=INK, lw=2)
        la = float(x1[(x1.model == "LR") & (x1.input == f)].accuracy.iloc[0])
        ax.axhline(la, ls="--", color=BLUE, lw=1)
        ax.text(2.45, la + 0.005, "LR 基线", fontsize=7.5, color=BLUE, ha="right")
        ax.set_xticks(range(3)); ax.set_xticklabels(["detector", "STD", "ROBUST"], fontsize=8.5)
        ax.set_title(f"输入 {f}"); ygrid(ax); ax.set_xlim(-0.5, 2.5)
    axes[0].set_ylabel("ISOT 样本准确率")
    fig.tight_layout()
    save(fig, "fig25_external_seeds")


# ------------------------------------------------------------------ 附图 H1、H2
def fig29():
    M = pd.read_csv(config.OUT_DIR / "plan_fill" / "z1_attr_share.csv")
    Tt = pd.read_csv(config.OUT_DIR / "plan_fill" / "z1_attr_test.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), gridspec_kw={"width_ratios": [1, 1.05]})
    ax = axes[0]
    data = [M.lr_share, M.share_std, M.share_det]
    bp = ax.boxplot(data, showfliers=False, widths=0.5, patch_artist=True, medianprops={"color": INK})
    for p, c in zip(bp["boxes"], [PURPLE, BLUE, VERM]):
        p.set_facecolor(c); p.set_alpha(0.6)
    for k, v in enumerate(data):
        ax.scatter(np.full(len(v), k + 1) + np.random.default_rng(k).uniform(-0.15, 0.15, len(v)), v, s=3, alpha=0.25, color=INK)
        ax.text(k + 1, 1.02, f"均值 {np.mean(v):.3f}", ha="center", fontsize=8.5, transform=ax.get_xaxis_transform())
    ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["LR 基线\n（线性 SHAP）", "STD\n（积分梯度）", "detector\n（积分梯度）"])
    ax.set_ylabel("捷径 token 的归因占比")
    ax.set_title("(a)", loc="left", pad=16); ygrid(ax)
    ax = axes[1]
    ax.scatter(M.share_std, M.share_det, s=6, alpha=0.4, color=BLUE)
    lim = max(M.share_std.max(), M.share_det.max()) * 1.05
    ax.plot([0, lim], [0, lim], "--", color=INK, lw=0.8)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("STD 的占比"); ax.set_ylabel("detector 的占比")
    t0 = Tt.iloc[0]
    ax.set_title(f"(b)  Wilcoxon p = {t0.p_value:.2g}，n = {int(t0.n)}", loc="left")
    ax.grid(color=GRID, alpha=0.35, lw=0.6)
    fig.tight_layout()
    save(fig, "fig29_attr_share")


def fig31():
    Z = pd.read_csv(config.OUT_DIR / "plan_fill" / "z3_summary.csv")
    S = Z[Z.table == "summary"]
    PC = Z[Z.table == "per_cluster"].copy()
    PC["cluster"] = PC.cluster.astype(int)
    CL = pd.read_csv(config.OUT_DIR / "plan_fill" / "z3_clusters.csv")
    keys = [("FINAL_LR", "V0"), ("STD", "V0"), ("detector", "V0"), ("detector", "MQ")]
    keys = [k for k in keys if ((S.model == k[0]) & (S.input == k[1])).any()]
    disp = lambda m: "LR 基线" if m == "FINAL_LR" else m
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7), gridspec_kw={"width_ratios": [1, 1.7]})
    ax = axes[0]
    x = np.arange(len(keys))
    for j, (s, col, lab) in enumerate((("original", BLUE, "原分组 CV"), ("topic", VERM, "按主题簇划分"))):
        v = [S[(S.model == m) & (S.input == i) & (S.split == s)] for m, i in keys]
        ax.bar(x + (j - 0.5) * 0.38, [r.accuracy_mean.iloc[0] for r in v], 0.38, yerr=[r.accuracy_sd.iloc[0] for r in v],
               capsize=2, color=col, label=lab)
    ax.set_xticks(x); ax.set_xticklabels([f"{disp(m)}\n（{i}）" for m, i in keys], fontsize=8.5)
    ax.set_ylim(0.75, 1.0); ax.set_ylabel("5 折准确率（均值 ± SD）")
    ax.set_title("(a)", loc="left"); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8.5); ygrid(ax)
    ax = axes[1]
    cls = CL.sort_values("cluster")
    xc = np.arange(len(cls))
    w = 0.8 / len(keys)
    for j, ((m, i), col) in enumerate(zip(keys, [PURPLE, BLUE, VERM, GOLD])):
        v = PC[(PC.model == m) & (PC.input == i) & (PC.split == "topic")].set_index("cluster").reindex(cls.cluster)
        ax.bar(xc + (j - (len(keys) - 1) / 2) * w, v.accuracy, w, color=col, label=f"{disp(m)}（{i}）")
    ax.set_xticks(xc)
    ax.set_xticklabels([f"C{c}\n{t.split()[0]}\n{t.split()[1]}\nn={n}\nF={f:.2f}" for c, t, n, f in
                        zip(cls.cluster, cls.top_terms, cls.n, cls.fake_share)], fontsize=7)
    ax.set_ylim(0.5, 1.0); ax.set_ylabel("该簇作为验证集时的准确率")
    ax.set_title("(b)", loc="left"); ax.legend(fontsize=8.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.3)); ygrid(ax)
    fig.tight_layout()
    save(fig, "fig31_topic_split")


if __name__ == "__main__":
    for f in (fig03, fig04, fig05, fig07, fig09, fig12, fig13, fig15, fig16, fig19, fig20_21, fig22, fig23, fig24, fig25, fig29, fig31):
        f()
