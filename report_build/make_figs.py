# -*- coding: utf-8 -*-
"""报告用图（base 环境，matplotlib + PIL）：
  1) 新画 fig26 研究框架图、fig27 数据处理与评估流程图、fig28 detector 训练与推理流程图 → fake_news/outputs/figures/
  2) 报告专用拼图（只拼接已有 PNG，不改原图）→ report_build/media/
用法: python -I make_figs.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "outputs" / "figures"
MEDIA = HERE / "media"
MEDIA.mkdir(exist_ok=True)
BLUE, LBLUE, RED, ORANGE, GREEN, GREY = "#4f81bd", "#dce6f2", "#c0504d", "#f4b183", "#9bbb59", "#7f7f7f"


def box(ax, x, y, w, h, title, body="", fc=LBLUE, ec=BLUE, tsize=9, bsize=7.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02", fc=fc, ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h - 0.035, title, ha="center", va="top", fontsize=tsize, fontweight="bold")
    if body:
        ax.text(x + w / 2, y + h - 0.035 - 0.055 * (1 + title.count("\n")), body, ha="center", va="top", fontsize=bsize, linespacing=1.35)


def arrow(ax, x1, y1, x2, y2, label="", color=GREY, lsize=7, loff=(0, 0.02), rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, color=color, lw=1.3,
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text((x1 + x2) / 2 + loff[0], (y1 + y2) / 2 + loff[1], label, ha="center", va="bottom", fontsize=lsize,
                color="#404040", style="italic")


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- fig26 研究框架
def fig26():
    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    ax.set_xlim(-0.015, 1.015); ax.set_ylim(-0.02, 1.0); ax.axis("off")
    mods = [
        ("1  Data & leakage\nprotocol", "Q: is the evaluation\nfree of leakage?\n\nDecision: drop index column,\nde-duplicate, grouped\n5-fold CV, locked test set"),
        ("2  Classical baseline\n(TF-IDF + LR)", "Q: how far does an\ninterpretable model go?\n\nDecision: char n-gram\nTF-IDF + L2 LR\n(LR baseline)"),
        ("3  Deep model\n(DistilBERT)", "Q: is a pre-trained\nmodel more accurate?\n\nDecision: fine-tune,\nhead 128 + tail 382\ntokens (STD)"),
        ("4  Shortcut audit", "Q: does the model use\nnon-content cues?\n\nDecision: quote style and\nsource / date cues found;\nmasked inputs V1-V4, Q, M, MQ"),
        ("5  Anti-shortcut\ndetector", "Q: accurate without\nthese cues?\n\nDecision: mixed training\n(original / masked text) +\nquote normalisation"),
        ("6  Calibration &\nabstention", "Q: can the probabilities\nbe trusted?\n\nDecision: temperature\nscaling + UNCERTAIN band\n(fitted on dev OOF only)"),
        ("7  Cross-source\nevaluation", "Q: does it work on\nanother source?\n\nDecision: evaluation only\non ISOT, pre-registered\nreading rules"),
    ]
    w, h = 0.19, 0.38
    xs = [0.0, 0.27, 0.54, 0.81]
    pos = [(xs[0], 0.555), (xs[1], 0.555), (xs[2], 0.555), (xs[3], 0.555), (xs[3], 0.085), (xs[2], 0.085), (xs[1], 0.085)]
    cols = [(LBLUE, BLUE)] * 3 + [("#fbe5d6", RED)] + [("#e2efda", GREEN)] * 3
    for (t, b), (x, y), (fc, ec) in zip(mods, pos, cols):
        box(ax, x, y, w, h, t, b, fc=fc, ec=ec)
    yt = 0.555 + h / 2
    arrow(ax, xs[0] + w + 0.005, yt, xs[1] - 0.005, yt)
    arrow(ax, xs[1] + w + 0.005, yt, xs[2] - 0.005, yt)
    arrow(ax, xs[2] + w + 0.005, yt, xs[3] - 0.005, yt)
    lab = dict(ha="center", fontsize=7.5, color="#404040", style="italic")
    ax.text((xs[1] + w + xs[2]) / 2, 0.975, "LR 0.942", va="bottom", **lab)
    ax.text((xs[2] + w + xs[3]) / 2, 0.975, "BERT 0.981, but 0.882\non masked text", va="bottom", **lab)
    arrow(ax, xs[3] + w / 2, 0.555, xs[3] + w / 2, 0.085 + h)
    ax.text(xs[3] + w / 2 - 0.012, 0.52, "relies on quotes,\nsources, dates", ha="right", va="center", fontsize=7.5, color="#404040", style="italic")
    yb = 0.085 + h / 2
    arrow(ax, xs[3] - 0.005, yb, xs[2] + w + 0.005, yb)
    arrow(ax, xs[2] - 0.005, yb, xs[1] + w + 0.005, yb)
    ax.text((xs[2] + w + xs[3]) / 2, -0.015, "quote-invariant, better\non masked text", va="bottom", **lab)
    ax.text((xs[1] + w + xs[2]) / 2, -0.015, "calibrated\ndetector", va="bottom", **lab)
    ax.text(0.095, 0.25, "Grey arrows: the finding that\nmotivates the next step.\nBlue: protocol and models;\nred: audit; green: proposed model\nand its evaluation.",
            ha="center", va="center", fontsize=7.5, color="#404040",
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#bfbfbf"))
    save(fig, "fig26_research_framework")


# ---------------------------------------------------------------- fig27 数据处理与评估流程
def fig27():
    fig, ax = plt.subplots(figsize=(12.5, 5.4))
    ax.set_xlim(-0.015, 1.015); ax.set_ylim(-0.02, 1.0); ax.axis("off")
    bw, bh = 0.14, 0.2
    steps = [("news.csv", "6335 articles\n(title, text, label)"),
             ("Drop index\ncolumn", "alone gives\naccuracy 1.000"),
             ("Drop empty\nbodies", "36 removed\n(all FAKE)"),
             ("Drop duplicate\nbodies", "241 removed\n-> 6058 articles"),
             ("Group near-\nduplicates", "same body prefix or\nsame title -> 5981 groups")]
    for i, (t, b) in enumerate(steps):
        x = 0.01 + i * 0.2
        box(ax, x, 0.74, bw, bh, t, b)
        if i:
            arrow(ax, x - 0.06, 0.84, x, 0.84)
    # 划分
    arrow(ax, 0.88, 0.74, 0.70, 0.56)
    arrow(ax, 0.88, 0.74, 0.93, 0.56)
    box(ax, 0.60, 0.33, 0.20, 0.22, "Development set", "4846 articles\ngrouped stratified\n5-fold CV", fc="#e2efda", ec=GREEN)
    box(ax, 0.83, 0.33, 0.16, 0.22, "Test set (locked)", "1212 articles\nused only in pre-registered\nevaluation lists\n(14 accesses in total)", fc="#fbe5d6", ec=RED, bsize=7)
    box(ax, 0.30, 0.33, 0.24, 0.22, "All model selection", "features, C, truncation, scheme,\nbackbone, temperature T and\nabstention band: dev CV only", fc="#e2efda", ec=GREEN)
    arrow(ax, 0.60, 0.44, 0.54, 0.44)
    box(ax, 0.30, 0.04, 0.24, 0.2, "Final models", "trained on the full\ndevelopment set\n(3 seeds for BERT models)", fc=LBLUE, ec=BLUE)
    arrow(ax, 0.42, 0.33, 0.42, 0.24)
    arrow(ax, 0.54, 0.14, 0.91, 0.33, "confirmatory evaluation", loff=(0.02, -0.07))
    box(ax, 0.01, 0.04, 0.24, 0.2, "External data (ISOT)", "de-duplicated against news.csv,\n3000 per class, evaluation only\n(no training, no tuning)", fc="#f2f2f2", ec=GREY, bsize=7)
    arrow(ax, 0.30, 0.14, 0.25, 0.14)
    ax.text(0.13, 0.40, "Vectorisers and scalers are fitted\ninside training folds only;\nsplits are fixed by an MD5-checked file.", ha="center",
            va="center", fontsize=7.5, color="#404040", bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#bfbfbf"))
    save(fig, "fig27_data_evaluation_flow")


# ---------------------------------------------------------------- fig28 detector 训练与推理
def fig28():
    fig, ax = plt.subplots(figsize=(12.5, 5.6))
    ax.set_xlim(-0.015, 1.015); ax.set_ylim(-0.02, 1.0); ax.axis("off")
    ax.text(0.005, 0.97, "Training (development set, 3 epochs, seeds 42 / 43 / 44)", fontsize=10, fontweight="bold", va="top")
    box(ax, 0.01, 0.55, 0.14, 0.3, "Article", "title + \". \" + body")
    box(ax, 0.21, 0.70, 0.17, 0.17, "Q(V0)", "original text,\nquotes unified", fc="#e2efda", ec=GREEN)
    box(ax, 0.21, 0.50, 0.17, 0.17, "MQ", "sources, web traces and\ndates masked; quotes unified", fc="#fbe5d6", ec=RED, bsize=7)
    arrow(ax, 0.15, 0.73, 0.21, 0.78)
    arrow(ax, 0.15, 0.67, 0.21, 0.59)
    box(ax, 0.44, 0.55, 0.17, 0.3, "Per-sample coin flip", "each epoch, each article:\np = 0.5 -> Q(V0)\notherwise -> MQ\n(seeded by seed and epoch)", bsize=7.5)
    arrow(ax, 0.38, 0.78, 0.44, 0.74)
    arrow(ax, 0.38, 0.59, 0.44, 0.64)
    box(ax, 0.67, 0.55, 0.15, 0.3, "Tokenise", "head 128 +\ntail 382 tokens\n+ [CLS] / [SEP]")
    arrow(ax, 0.61, 0.70, 0.67, 0.70)
    box(ax, 0.86, 0.55, 0.13, 0.3, "Fine-tune\nDistilBERT", "AdamW, lr 2e-5,\nbatch 16, fp16")
    arrow(ax, 0.82, 0.70, 0.86, 0.70)
    ax.plot([0, 1], [0.47, 0.47], ls="--", color="#bfbfbf", lw=1)
    ax.text(0.005, 0.44, "Inference (delivered detector, seed 42)", fontsize=10, fontweight="bold", va="top")
    chain = [("Input article", "any quote style", LBLUE, BLUE),
             ("Unify quotes", "curly -> straight\n(before tokenising)", "#e2efda", GREEN),
             ("Head 128 +\ntail 382", "same truncation\nas training", LBLUE, BLUE),
             ("DistilBERT", "logit difference z", LBLUE, BLUE),
             ("Temperature", "p = sigmoid(z / T)\nT = 1.445", "#fff2cc", "#bf9000"),
             ("Decision", "|p - 0.5| <= 0.465\n-> UNCERTAIN\nelse FAKE / REAL", "#fff2cc", "#bf9000")]
    for i, (t, b, fc, ec) in enumerate(chain):
        x = 0.01 + i * 0.165
        box(ax, x, 0.05, 0.135, 0.3, t, b, fc=fc, ec=ec, bsize=7.5)
        if i:
            arrow(ax, x - 0.03, 0.20, x, 0.20)
    save(fig, "fig28_detector_pipeline")


# ---------------------------------------------------------------- 报告拼图
def stack(files, labels, out, gap=30, scales=None):
    ims = [Image.open(FIG / f).convert("RGB") for f in files]
    W = max(i.width for i in ims)
    scales = scales or [1.0] * len(ims)
    ims = [i.resize((int(W * s), int(i.height * W * s / i.width)), Image.LANCZOS) for i, s in zip(ims, scales)]
    H = sum(i.height for i in ims) + gap * (len(ims) - 1)
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(matplotlib.font_manager.findfont(matplotlib.font_manager.FontProperties(family="Arial", weight="bold")), max(28, W // 55))
    y = 0
    for im, lab in zip(ims, labels):
        canvas.paste(im, ((W - im.width) // 2, y))
        d.text((8, y + 4), lab, fill="black", font=font)
        y += im.height + gap
    canvas.save(MEDIA / out, dpi=(200, 200))


if __name__ == "__main__":
    fig26(); fig27(); fig28()
    stack(["fig07_shortcut_ablation.png", "fig13_transfer_decomposition.png"], ["(a)", "(b)"], "comp_shortcut.png")
    stack(["fig20_reliability.png", "fig21_risk_coverage.png"], ["(a)", "(b)"], "comp_calibration.png", scales=[1.0, 0.55])
    stack(["fig23_external_stress.png", "fig25_external_seeds.png"], ["(a)", "(b)"], "comp_external.png")
    print("done")
