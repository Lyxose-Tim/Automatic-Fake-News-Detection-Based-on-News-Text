# -*- coding: utf-8 -*-
"""报告用图（base 环境，matplotlib + PIL）：
  1) fig26–fig28 流程 / 框架图：draw.io 源文件在 report_build/drawio/，由 drawio/make_drawio.py 生成并用本机
     draw.io 导出 PNG → fake_news/outputs/figures/（找不到 draw.io 时保留已有 PNG）
  2) 报告专用拼图（只拼接已有 PNG，不改原图）→ report_build/media/
用法: python -I make_figs.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "outputs" / "figures"
MEDIA = HERE / "media"
MEDIA.mkdir(exist_ok=True)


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
    import os, subprocess, sys
    exe = os.environ.get("DRAWIO_EXE", r"C:\Program Files\draw.io\draw.io.exe")
    subprocess.run([sys.executable, "-I", str(HERE / "drawio" / "make_drawio.py")] + (["--export", "--drawio", exe] if Path(exe).exists() else []), check=True)
    stack(["fig07_shortcut_ablation.png", "fig13_transfer_decomposition.png"], ["(a)", "(b)"], "comp_shortcut.png")
    stack(["fig20_reliability.png", "fig21_risk_coverage.png"], ["(a)", "(b)"], "comp_calibration.png", scales=[1.0, 0.55])
    stack(["fig23_external_stress.png", "fig25_external_seeds.png"], ["(a)", "(b)"], "comp_external.png")
    print("done")
