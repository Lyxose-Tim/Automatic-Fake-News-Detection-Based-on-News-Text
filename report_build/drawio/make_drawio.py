# -*- coding: utf-8 -*-
"""生成报告的三张流程 / 框架图的 draw.io 源文件（可在 draw.io 中直接编辑），并用本机 draw.io 导出 PNG。
  fig26_research_framework.drawio  研究框架
  fig27_data_evaluation_flow.drawio 数据处理与评估流程
  fig28_detector_pipeline.drawio   detector 训练与推理流程
图中文字为中文（D26），数字均取自 RESULTS.md / 报告正文（与旧版 matplotlib 图相同）。
用法: python -I make_drawio.py [--export] [--drawio "C:/Program Files/draw.io/draw.io.exe"]
  --export：导出 PNG 到 fake_news/outputs/figures/（scale 3，白底）。draw.io 路径也可用环境变量 DRAWIO_EXE 指定。"""
import os
import sys
import argparse
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
FIG = HERE.parents[1] / "outputs" / "figures"

FONT = "fontFamily=Microsoft YaHei;"
INK, EDGE = "#1F2937", "#374151"
# 与数据图相同的明亮配色
BLUE, VERM, GREEN, PURPLE, CRIMSON, GOLD = "#0072BD", "#D95319", "#5E9E2B", "#7E2F8E", "#A2142F", "#EDB120"
TINT = {BLUE: "#E6F1FA", VERM: "#FBEBE3", GREEN: "#EDF5E4", PURPLE: "#F4E9F6", CRIMSON: "#F9E6E9", GOLD: "#FDF4DC"}


def q(s):
    return escape(s, {'"': "&quot;"})


class Diagram:
    def __init__(self):
        self.cells = []
        self.n = 1

    def _id(self, p):
        self.n += 1
        return f"{p}{self.n}"

    def stage(self, x, y, w, h, label, color):
        sid = self._id("s")
        st = (f"rounded=1;absoluteArcSize=1;arcSize=20;html=1;whiteSpace=wrap;fillColor={TINT[color]};strokeColor=none;"
              f"align=left;verticalAlign=top;spacingLeft=12;spacingTop=5;fontStyle=1;fontSize=14;fontColor={"#A87600" if color == GOLD else color};{FONT}")
        self.cells.append(f'<mxCell id="{sid}" value="{q(label)}" style="{st}" vertex="1" parent="1">'
                          f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
        return sid

    def card(self, x, y, w, h, title, body, color, head=30, bsize=14):
        cid = self._id("c")
        fc = "#2B2100" if color == GOLD else "#FFFFFF"
        st = (f"swimlane;rounded=1;absoluteArcSize=1;arcSize=14;startSize={head};html=1;whiteSpace=wrap;collapsible=0;"
              f"fillColor={color};swimlaneFillColor=#FFFFFF;strokeColor={color};strokeWidth=1.6;swimlaneLine=0;"
              f"fontColor={fc};fontStyle=1;fontSize=15;{FONT}")
        self.cells.append(f'<mxCell id="{cid}" value="{q(title)}" style="{st}" vertex="1" parent="1">'
                          f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
        tid = self._id("t")
        tst = f"text;html=1;whiteSpace=wrap;align=center;verticalAlign=middle;fontSize={bsize};fontColor={INK};{FONT}spacing=4;"
        self.cells.append(f'<mxCell id="{tid}" value="{q(body)}" style="{tst}" vertex="1" parent="{cid}">'
                          f'<mxGeometry x="6" y="{head}" width="{w - 12}" height="{h - head - 2}" as="geometry"/></mxCell>')
        return cid

    def text(self, x, y, w, h, value, size=13, align="center", italic=True, color=EDGE, extra=""):
        tid = self._id("x")
        st = (f"text;html=1;whiteSpace=wrap;align={align};verticalAlign=middle;fontSize={size};fontColor={color};"
              f"fontStyle={2 if italic else 0};{FONT}{extra}")
        self.cells.append(f'<mxCell id="{tid}" value="{q(value)}" style="{st}" vertex="1" parent="1">'
                          f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
        return tid

    def edge(self, s, t, label="", ex=None, en=None, pts=(), dashed=False, color=EDGE, ortho=False):
        eid = self._id("e")
        st = (f"html=1;endArrow=block;endFill=1;endSize=7;strokeColor={color};strokeWidth=1.8;rounded=1;"
              f"fontSize=13;fontStyle=2;fontColor={EDGE};{FONT}labelBackgroundColor=none;verticalAlign=bottom;")
        st += "edgeStyle=orthogonalEdgeStyle;" if ortho else "edgeStyle=none;"
        if dashed:
            st += "dashed=1;dashPattern=6 4;"
        if ex:
            st += f"exitX={ex[0]};exitY={ex[1]};exitDx=0;exitDy=0;"
        if en:
            st += f"entryX={en[0]};entryY={en[1]};entryDx=0;entryDy=0;"
        geo = '<mxGeometry relative="1" as="geometry">'
        if pts:
            geo += '<Array as="points">' + "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in pts) + "</Array>"
        geo += "</mxGeometry>"
        self.cells.append(f'<mxCell id="{eid}" value="{q(label)}" style="{st}" edge="1" parent="1" source="{s}" target="{t}">'
                          f"{geo}</mxCell>")
        return eid

    def model(self):
        return ('<mxGraphModel dx="1200" dy="800" grid="0" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" '
                'fold="1" page="0" pageScale="1" math="0" shadow="0" adaptiveColors="none">'
                '<root><mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(self.cells) + "</root></mxGraphModel>")

    def save(self, name):
        xml = f'<mxfile host="drawio"><diagram id="{name}" name="{name}">{self.model()}</diagram></mxfile>\n'
        (HERE / f"{name}.drawio").write_text(xml, encoding="utf-8")
        return HERE / f"{name}.drawio"


R, C = (1, 0.5), (0, 0.5)   # 右边中点、左边中点


# ---------------------------------------------------------------- fig26 研究框架
def fig26():
    d = Diagram()
    W, G = 162, 90
    xs = [i * (W + G) for i in range(4)]            # 0, 252, 504, 756
    d.stage(-14, 0, 3 * W + 2 * G + 28, 196, "阶段一  ·  防泄漏协议下的基线", BLUE)
    d.stage(xs[3] - 14, 0, W + 28, 196, "阶段二  ·  捷径审计", VERM)
    d.stage(-14, 242, 4 * W + 3 * G + 28, 178, "阶段三  ·  抗捷径识别模型", GREEN)
    top = [("1  数据协议", "删除行号列、去重；<br>分组 5 折 CV，<br>测试集隔离", BLUE),
           ("2  LR 基线", "字符 n-gram TF-IDF<br>+ L2 逻辑回归", BLUE),
           ("3  DistilBERT", "头 128 + 尾 382 个<br>子词微调（STD）", BLUE),
           ("4  捷径审计", "掩码引号风格、来源、<br>网页痕迹与时间词<br>（V1–V4、Q、M、MQ）", VERM)]
    t = [d.card(x, 40, W, 140, a, b, c, bsize=13) for x, (a, b, c) in zip(xs, top)]
    B = (4 * W + 3 * G - 2 * G) / 3                  # 底行三张卡片等宽
    xb = [0, B + G, 2 * (B + G)]
    bot = [("7  跨来源评估", "ISOT 数据只评估、不训练；<br>解读规则事先写定"),
           ("6  校准与拒判", "温度缩放 + UNCERTAIN 区间，<br>只用开发集折外预测拟合"),
           ("5  抗捷径识别模型", "原文与去捷径文本逐样本<br>混合训练，推理前统一引号")]
    b = [d.card(round(x), 282, round(B), 122, a, s, GREEN) for x, (a, s) in zip(xb, bot)]
    d.edge(t[0], t[1], "", R, C)
    d.edge(t[1], t[2], "LR 0.942", R, C)
    d.edge(t[2], t[3], "STD 0.981<br>去捷径后<br>0.898", R, C)
    cx = xs[3] + W / 2
    d.edge(t[3], b[2], "", (0.5, 1), (round((cx - xb[2]) / B, 4), 0))
    d.text(cx - 280, 201, 268, 36, "依赖引号、来源与时间线索", align="right")
    d.edge(b[2], b[1], "对引号不变，<br>去捷径文本<br>上更好", C, R)
    d.edge(b[1], b[0], "概率<br>已校准", C, R)
    return d.save("fig26_research_framework")


# ---------------------------------------------------------------- fig27 数据处理与评估流程
def fig27():
    d = Diagram()
    W, G = 150, 42
    xs = [i * (W + G) for i in range(5)]            # 0 … 768
    d.stage(-14, 0, 5 * W + 4 * G + 28, 136, "清洗与分组  ·  news.csv", BLUE)
    row1 = [("原始数据", "news.csv<br>6335 篇"),
            ("删除行号列", "单独即可达到<br>准确率 1.000"),
            ("删除空正文", "36 篇<br>（全部为 FAKE）"),
            ("正文去重", "删除 241 篇<br>→ 6058 篇"),
            ("分组", "同标题或同正文<br>前缀 → 5981 组")]
    r1 = [d.card(x, 38, W, 84, a, b, BLUE, bsize=13) for x, (a, b) in zip(xs, row1)]
    for i in range(4):
        d.edge(r1[i], r1[i + 1], "", R, C)
    dev = d.stage(-14, 178, 3 * W + 2 * G + 28, 200, "开发集  ·  4846 篇", GREEN)
    row2 = [("分组 CV", "按组分层 5 折，<br>折划分固定"),
            ("模型选择", "特征、C、截断、<br>方案、T 与 δ：<br>只用开发集 CV"),
            ("最终模型", "在全部开发集上<br>训练（BERT 类<br>3 个种子）")]
    r2 = [d.card(x, 216, W, 148, a, b, GREEN, bsize=13) for x, (a, b) in zip(xs[:3], row2)]
    d.edge(r2[0], r2[1], "", R, C)
    d.edge(r2[1], r2[2], "", R, C)
    ev = d.card(xs[3], 216, W, 148, "评估", "测试集：准确率、<br>bootstrap CI、<br>McNemar 检验<br>ISOT：只评估，<br>不训练、不调参", GOLD, bsize=13)
    test = d.card(xs[4], 216, W, 70, "测试集（隔离）", "1212 篇，访问 14 次", CRIMSON, head=28, bsize=13)
    isot = d.card(xs[4], 294, W, 70, "外部数据 ISOT", "去重后每类 3000 篇", PURPLE, head=28, bsize=13)
    d.edge(r1[4], test, "", (0.5, 1), (0.5, 0))
    d.edge(r1[4], dev, "", (0.22, 1), (0.5, 0), pts=[(xs[4] + 0.22 * W, 157), ((3 * W + 2 * G) / 2, 157)], ortho=True)
    d.text(xs[1] + 60, 136, 300, 20, "冻结划分（文件经 MD5 校验）", size=12)
    d.edge(r2[2], ev, "", R, C)
    d.edge(test, ev, "", C, (1, 0.3))
    d.edge(isot, ev, "", C, (1, 0.7))
    return d.save("fig27_data_evaluation_flow")


# ---------------------------------------------------------------- fig28 detector 训练与推理
def fig28():
    d = Diagram()
    d.stage(-14, 0, 946, 218, "训练  ·  开发集，3 个 epoch，种子 42 / 43 / 44", BLUE)
    art = d.card(0, 64, 120, 124, "文章", '标题 + ". "<br>+ 正文', BLUE)
    qv = d.card(164, 40, 182, 78, "Q(V0)", "原文，引号统一", GREEN, head=28, bsize=13)
    mq = d.card(164, 130, 182, 80, "MQ", "掩码来源、网页痕迹<br>与时间词；引号统一", VERM, head=28, bsize=13)
    mix = d.card(390, 64, 170, 124, "逐样本混合", "每个 epoch 每篇文章<br>以 p = 0.5 取 Q(V0)，<br>否则取 MQ", PURPLE, bsize=13)
    tok = d.card(604, 64, 138, 124, "分词与截断", "头 128 +<br>尾 382 个子词", BLUE, bsize=13)
    ft = d.card(786, 64, 132, 124, "微调", "DistilBERT<br>AdamW<br>lr 2e-5<br>batch 16，fp16", BLUE, bsize=13)
    d.edge(art, qv, "", (1, 0.3), C)
    d.edge(art, mq, "", (1, 0.7), C)
    d.edge(qv, mix, "", R, (0, 0.3))
    d.edge(mq, mix, "", R, (0, 0.7))
    d.edge(mix, tok, "", R, C)
    d.edge(tok, ft, "", R, C)
    d.stage(-14, 262, 946, 178, "推理  ·  交付的 detector（种子 42）", GOLD)
    W = 130
    G = (918 - 6 * W) / 5
    chain = [("输入文章", "任意引号风格", BLUE),
             ("统一引号", "弯引号 → 直引号", GREEN),
             ("截断", "头 128 + 尾 382<br>（与训练相同）", BLUE),
             ("DistilBERT", "输出 logit 差 z", BLUE),
             ("温度缩放", "p = σ(z / T)<br>T = 1.445", GOLD),
             ("判定", "|p − 0.5| ≤ 0.465<br>→ UNCERTAIN；<br>否则 FAKE / REAL", GOLD)]
    cs = [d.card(round(i * (W + G), 1), 302, W, 122, a, b, c, bsize=13) for i, (a, b, c) in enumerate(chain)]
    for i in range(5):
        d.edge(cs[i], cs[i + 1], "", R, C)
    xm = 3 * (W + G) + W / 2
    d.edge(ft, cs[3], "", (0.5, 1), (0.5, 0), pts=[(852, 240), (xm, 240)], dashed=True, color=BLUE, ortho=True)
    d.text(xm + 12, 220, 250, 18, "微调权重（种子 42）", size=12, align="left", color=BLUE)
    return d.save("fig28_detector_pipeline")


def export(paths, exe):
    for p in paths:
        out = FIG / (p.stem + ".png")
        subprocess.run([exe, "--export", "--format", "png", "--scale", "3", "--border", "12", "--output", str(out), str(p)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("exported", out.name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--drawio", default=os.environ.get("DRAWIO_EXE", r"C:\Program Files\draw.io\draw.io.exe"))
    a = ap.parse_args()
    ps = [fig26(), fig27(), fig28()]
    print("written", ", ".join(p.name for p in ps))
    if a.export:
        if not Path(a.drawio).exists():
            sys.exit(f"draw.io not found: {a.drawio}")
        export(ps, a.drawio)
