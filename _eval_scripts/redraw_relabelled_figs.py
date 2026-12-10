# -*- coding: utf-8 -*-
"""D22：只改图中的实验代号，按已存结果表重画 fig19–fig23、fig25（不训练、不预测、不改任何结果表）。
旧代号 → 新编号：O1 → P16，O3 → P18，O4 → P19，X1 → P21，Y1 → P23；方案代号 P1–P7 → 方案名（STD … MIX-M）。
绘图代码与 s26_opt.py（fig19）、s26b_opt_post.py（fig20–fig22）、s28_ext.py（fig23、fig25）中的相同（标题已同步修改），
数据只读 outputs/opt/o1_summary、o1_oof、o3_abstention、o4_errors_by_group，outputs/ext/x1_results、x1b_seed_results。
CUMCM 环境（与原图相同的绘图环境）。用法：python -I _eval_scripts/redraw_relabelled_figs.py [--backup-dir DIR]
"""
import sys
import shutil
import hashlib
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
import common
import opt_lib as ol
import s26_opt as s26
import s26b_opt_post as s26b

FIGS = ["fig19_o1_stress_test", "fig20_reliability", "fig21_risk_coverage", "fig22_error_breakdown",
        "fig23_external_stress", "fig25_external_seeds"]
FORMS = ("V0", "Q", "M", "MQ")


def fig19():
    s26.fig19(common.read_csv(ol.OPT_DIR / "o1_summary.csv"))


def fig20_21():
    o, sel, bb = s26b.final_oof("V0")
    y = o.y_true.to_numpy()
    T_cf, _ = s26b.crossfit(o)
    p0 = ol.sigmoid(o.z)
    p_cf = ol.sigmoid(o.z / T_cf)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    edges = np.linspace(0, 1, 16)
    for ax, (nm, p) in zip(axes, (("before calibration (T = 1)", p0), (f"after cross-fit temperature scaling", p_cf))):
        conf = np.maximum(p, 1 - p)
        pred = (p > 0.5).astype(int)
        idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, 14)
        xs, ys, ns = [], [], []
        for b in range(15):
            mm = idx == b
            if mm.any():
                xs.append(conf[mm].mean()); ys.append((pred[mm] == y[mm]).mean()); ns.append(int(mm.sum()))
        ax.plot([0.5, 1], [0.5, 1], "--", color="gray", lw=1)
        ax.plot(xs, ys, "o-", color="#c0504d")
        for x_, y_, n_ in zip(xs, ys, ns):
            ax.annotate(str(n_), (x_, y_), textcoords="offset points", xytext=(0, -11), fontsize=6, ha="center")
        ax.set_xlim(0.5, 1.0); ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("mean confidence in bin"); ax.set_ylabel("accuracy in bin")
        ax.set_title(f"{nm}\nECE = {ol.ece(p, y):.4f}, Brier = {ol.brier(p, y):.4f}", fontsize=9)
        ax.grid(alpha=0.3)
    fig.suptitle(f"P18 reliability diagram, {s26.FIG_NAMES[sel]} scheme ({bb}), out-of-fold V0 input, 15 bins (numbers = samples per bin)",
                 fontsize=9, y=1.04)
    common.save_fig(fig, "fig20_reliability")
    ab = common.read_csv(ol.OPT_DIR / "o3_abstention.csv")
    cv = ab[ab.section == "curve (deliver T)"]
    dl = ab[ab.section == "deliver"].iloc[0]
    T_all, d_all, cov_d, acc_d = float(dl["T"]), float(dl.delta), float(dl.coverage), float(dl.accuracy_non_abstained)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(pd.to_numeric(cv.coverage, errors="coerce"), pd.to_numeric(cv.accuracy_non_abstained, errors="coerce"), "-", color="#4f81bd")
    ax.axhline(0.99, ls="--", color="gray", lw=1)
    ax.plot([cov_d], [acc_d], "o", color="#c0504d")
    ax.annotate(f"deliver δ = {d_all:.3f}\ncoverage {cov_d:.3f}, acc {acc_d:.4f}", (cov_d, acc_d), textcoords="offset points",
                xytext=(15, -35), fontsize=8)
    ax.set_xlabel("coverage (share not abstained)"); ax.set_ylabel("accuracy on non-abstained")
    ax.set_title(f"P18 risk–coverage curve (deliver T = {T_all:.3f}; dashed = target 0.99)", fontsize=9)
    ax.invert_xaxis(); ax.grid(alpha=0.3)
    common.save_fig(fig, "fig21_risk_coverage")


def fig22():
    sel, bb = s26b.final_choice()
    eg = common.read_csv(ol.OPT_DIR / "o4_errors_by_group.csv")
    allr = eg[eg.dimension == "all"].iloc[0]
    order = ["length (n_tok)", "true class", "hits any V1-V3 mask rule", "contains curly quotes"]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4), sharey=True)
    for ax, dname in zip(axes, order):
        d = eg[eg.dimension == dname]
        ax.bar(range(len(d)), d.error_rate, color="#c0504d")
        for i, r in enumerate(d.itertuples()):
            ax.text(i, r.error_rate + 0.002, f"{r.n_errors}/{r.n}", ha="center", fontsize=7)
        ax.axhline(float(allr.error_rate), ls="--", color="gray", lw=1)
        ax.set_xticks(range(len(d))); ax.set_xticklabels(d.group.astype(str), fontsize=8)
        ax.set_title(dname, fontsize=9); ax.grid(axis="y", alpha=0.3)
        ax.set_ylim(0, float(eg[eg.dimension != "all"].error_rate.max()) * 1.18)
    axes[0].set_ylabel("error rate (out-of-fold, V0 input)")
    fig.suptitle(f"P19 error breakdown, {s26.FIG_NAMES[sel]} scheme ({bb}); labels = errors / samples; dashed = overall error rate", fontsize=9)
    common.save_fig(fig, "fig22_error_breakdown")


def fig23():
    res = pd.read_csv(config.OUT_DIR / "ext" / "x1_results.csv", dtype={"seed": str})
    order = [("DETECTOR", "mean"), ("STD", "42"), ("ROBUST", "42"), ("LR", "-")]
    cols = {"V0": "#4f81bd", "Q": "#9dc3e6", "M": "#f4b183", "MQ": "#c0504d"}
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.2
    lo = 1
    for j, f in enumerate(FORMS):
        vals, errs = [], []
        for mname, sd in order:
            vals.append(float(res[(res.model == mname) & (res.seed == sd) & (res.input == f)].accuracy.iloc[0]))
            errs.append(float(res[(res.model == mname) & (res.seed == "std") & (res.input == f)].accuracy.iloc[0]) if mname == "DETECTOR" else 0)
        x = np.arange(len(order)) + (j - 1.5) * w
        ax.bar(x, vals, w, yerr=errs, capsize=2, color=cols[f], label=f"input {f}")
        for xi, v, e_ in zip(x, vals, errs):
            ax.text(xi, v + e_ + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
        lo = min(lo, min(vals))
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(["DETECTOR\n(mean of 3 seeds)", "STD (seed 42)", "ROBUST (seed 42)", "FINAL_LR"], fontsize=8)
    ax.set_ylim(max(0, lo - 0.1), 1.05)
    ax.set_ylabel("accuracy on ISOT sample (n = 6000)")
    ax.set_title("P21 cross-source evaluation (ISOT; evaluation only, no training). V0 may be shortcut-driven: (Reuters) in 99% of REAL", fontsize=8.5)
    ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)
    ax.grid(axis="y", alpha=0.3)
    common.save_fig(fig, "fig23_external_stress")


def fig25():
    res = pd.read_csv(config.OUT_DIR / "ext" / "x1b_seed_results.csv", dtype={"seed": str})
    x1 = pd.read_csv(config.OUT_DIR / "ext" / "x1_results.csv", dtype={"seed": str})
    mean = res[res.seed == "mean"].set_index(["model", "input"])["accuracy"]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.6), sharey=True)
    cols = {"DETECTOR": "#c0504d", "STD": "#9dc3e6", "ROBUST": "#f4b183"}
    for ax, f in zip(axes, FORMS):
        for k, mname in enumerate(cols):
            d = res[(res.model == mname) & (res.input == f) & res.seed.isin(["42", "43", "44"])]
            off = {"42": -0.12, "43": 0.0, "44": 0.12}
            ax.scatter([k + off[x_] for x_ in d.seed], d.accuracy, color=cols[mname], edgecolor="k", s=36, zorder=3)
            for _, r in d.iterrows():
                ax.annotate(r.seed, (k + off[r.seed], r.accuracy), xytext=(0, 5), textcoords="offset points", fontsize=6, ha="center")
            ax.hlines(mean[(mname, f)], k - 0.25, k + 0.25, color="k", lw=2)
        la = float(x1[(x1.model == "LR") & (x1.input == f)].accuracy.iloc[0])
        ax.axhline(la, ls="--", color="#4f81bd", lw=1)
        ax.text(2.45, la + 0.004, "FINAL_LR", fontsize=6.5, color="#4f81bd", ha="right")
        ax.set_xticks(range(3)); ax.set_xticklabels(list(cols), fontsize=8)
        ax.set_title(f"input {f}", fontsize=9); ax.grid(axis="y", alpha=0.3); ax.set_xlim(-0.5, 2.5)
    axes[0].set_ylabel("accuracy on ISOT sample (n = 6000)")
    fig.suptitle("P23 seed-level view of the external evaluation: dots = seeds 42 / 43 / 44, black bar = mean (post hoc, descriptive)", fontsize=9)
    common.save_fig(fig, "fig25_external_seeds")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backup-dir")
    a = ap.parse_args()
    before = {}
    for f in FIGS:
        p = config.FIG_DIR / f"{f}.png"
        before[f] = hashlib.sha256(p.read_bytes()).hexdigest()
        if a.backup_dir:
            Path(a.backup_dir).mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, Path(a.backup_dir) / p.name)
    fig19(); fig20_21(); fig22(); fig23(); fig25()
    for f in FIGS:
        after = hashlib.sha256((config.FIG_DIR / f"{f}.png").read_bytes()).hexdigest()
        print(f"{f}: {before[f][:12]} -> {after[:12]}")


if __name__ == "__main__":
    main()
