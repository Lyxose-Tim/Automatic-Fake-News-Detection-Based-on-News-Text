# -*- coding: utf-8 -*-
"""生成 X2 高置信错误人工抽查表（给抽查人填写）。base 环境（pandas、openpyxl）。
输出：文稿目录（仓库的上一级目录，或环境变量 REPORT_DOC_DIR）下的 X2_抽查表.xlsx。该文件含新闻正文片段，不进代码仓库。
用法: python -I make_x2_sheet.py [--force]
填好后由 import_x2_review.py 导入。"""
import os
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

HERE = Path(__file__).resolve().parent
FN = HERE.parent
sys.path.insert(0, str(FN / "src"))
import common  # noqa: E402

DOC = Path(os.environ.get("REPORT_DOC_DIR", FN.parent)).resolve()
OUT = DOC / "X2_抽查表.xlsx"

# 与报告附录 F 中的定义完全一致（附录 F："类别：A 疑似标签噪声；B 观点或评论类，真假边界模糊；C 模型错误；D 正文过短或残缺。"）
CATEGORIES = [("A", "疑似标签噪声", "例如：主流媒体稿件被不可靠网站原文转载后标为 FAKE（站点级标签造成的错误标签）"),
              ("B", "观点或评论类，真假边界模糊", "例如：专栏、评论、党派化改写，内容本身难以按真 / 假判断"),
              ("C", "模型错误", "从内容可以判断真假，但模型判错（例如煽动性党派文章被判为 REAL）"),
              ("D", "正文过短或残缺", "正文只有一两句、只有链接或图片说明，无法从正文判断")]
COLUMNS = ["编号", "row_id", "来源模型", "真实标签", "预测标签", "置信度", "标题", "正文前 800 字符",
           "模型标注类别", "模型标注理由", "抽查类别（A/B/C/D）", "是否同意（是/否）", "备注", "A 类证据（原报道链接或出处）"]
FILL_COLS = COLUMNS[-4:]
FONT = "Arial"


def rows():
    rv = pd.read_csv(FN / "outputs" / "ext" / "x2_error_review.csv", keep_default_na=False)
    dev = common.load_dev().set_index("row_id")
    out = []
    for k, (rid, g) in enumerate(rv.groupby("row_id", sort=False), start=1):
        models = "、".join(s.split(" ")[0].replace("DETECTOR", "detector").replace("FINAL_LR", "LR 基线") for s in g.source_model)
        conf = "；".join(f"{s.split(' ')[0].replace('DETECTOR', 'detector').replace('FINAL_LR', 'LR 基线')} {float(c):.3f}"
                        for s, c in zip(g.source_model, g.confidence))
        r = g.iloc[0]
        text = str(dev.loc[rid, "text"])
        out.append([k, int(rid), models, r.true_label, r.pred_label, conf, str(dev.loc[rid, "title"]),
                    text[:800] + ("……" if len(text) > 800 else ""), r.category, r.reason, None, None, None, None])
    assert len(out) == 30, len(out)
    return out


def main():
    if OUT.exists() and "--force" not in sys.argv:
        sys.exit(f"{OUT} 已存在（可能已有填写内容）；确需重新生成请加 --force")
    wb = Workbook()
    thin = Side(style="thin", color="BFBFBF")
    box = Border(left=thin, right=thin, top=thin, bottom=thin)
    fill_in = PatternFill("solid", fgColor="FFF2CC")
    head = PatternFill("solid", fgColor="DDEBF7")

    ws = wb.active
    ws.title = "说明"
    lines = [("X2 高置信错误人工抽查表", True),
             ("", False),
             ("目的", True),
             ("报告第 3.8 节与附录 F 中 30 篇高置信错误的类别是模型辅助标注的。请逐篇阅读并给出你自己的判断，结果将作为报告中的正式统计（证据等级由 D 改为 C）。", False),
             ("", False),
             ("类别定义（与报告附录 F 完全一致）", True)]
    for c, name, hint in CATEGORIES:
        lines.append((f"{c}  {name}　　（{hint}）", False))
    lines += [("", False),
              ("填写方法", True),
              ("1. 打开工作表\"抽查\"。只填写黄色底色的四列：\"抽查类别（A/B/C/D）\"、\"是否同意（是/否）\"、\"备注\"、\"A 类证据（原报道链接或出处）\"；其他列不要修改，也不要增删行或调整顺序。", False),
              ("2. 阅读标题与正文前 800 字符（必要时可按 row_id 在开发集中查看全文），先独立判断类别，再看模型标注类别与理由。", False),
              ("3. \"抽查类别\"从下拉框选 A / B / C / D；\"是否同意\"表示你的类别是否与模型标注类别相同：相同选\"是\"，不同选\"否\"。", False),
              ("4. \"备注\"可选；选\"否\"时请用一句话写明理由。", False),
              ("4b. 判为 A 类且认为是转载时，请在\"A 类证据（原报道链接或出处）\"列给出原报道的链接或可核对的出处（媒体、日期、标题）。没有出处也可以选 A，但报告只把给出出处的篇目写作\"转载\"。", False),
              ("5. 30 行都填完后保存（文件名不变），交给 yx Lee，由他运行 import_x2_review.py 导入。导入脚本会检查是否填写完整、\"是否同意\"与类别是否矛盾。", False),
              ("", False),
              ("预计用时", True),
              ("每篇约 2 分钟，30 篇共约 60 分钟。", False),
              ("", False),
              ("填写示例（虚构，只说明格式，不是真实数据）", True)]
    for i, (t, bold) in enumerate(lines, start=1):
        cell = ws.cell(row=i, column=1, value=t)
        cell.font = Font(name=FONT, bold=bold, size=14 if i == 1 else 11)
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 120
    r0 = len(lines) + 1
    ex_head = ["模型标注类别", "抽查类别（A/B/C/D）", "是否同意（是/否）", "备注", "A 类证据（原报道链接或出处）"]
    ex_rows = [["B", "B", "是", "", ""], ["C", "A", "否", "正文与某主流媒体报道逐字相同，应为转载造成的标签噪声", "示例媒体，2016-10-01，《示例标题》（虚构）"]]
    for j, h in enumerate(ex_head):
        c = ws.cell(row=r0, column=1 + j, value=h)
        c.font = Font(name=FONT, bold=True)
        c.fill = head
        c.border = box
    for i, er in enumerate(ex_rows, start=1):
        for j, v in enumerate(er):
            c = ws.cell(row=r0 + i, column=1 + j, value=v)
            c.font = Font(name=FONT, italic=True, color="7F7F7F")
            c.border = box
    for col, w in zip("BCDE", (22, 20, 60, 40)):
        ws.column_dimensions[col].width = w

    ws2 = wb.create_sheet("抽查")
    widths = [6, 8, 16, 9, 9, 22, 36, 80, 10, 40, 14, 14, 30, 40]
    for j, (h, w) in enumerate(zip(COLUMNS, widths), start=1):
        c = ws2.cell(row=1, column=j, value=h)
        c.font = Font(name=FONT, bold=True)
        c.fill = fill_in if h in FILL_COLS else head
        c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
        c.border = box
        ws2.column_dimensions[c.column_letter].width = w
    data = rows()
    for i, r in enumerate(data, start=2):
        for j, v in enumerate(r, start=1):
            c = ws2.cell(row=i, column=j, value=v)
            c.font = Font(name=FONT, size=10)
            c.alignment = Alignment(wrap_text=True, vertical="top")
            c.border = box
            if COLUMNS[j - 1] in FILL_COLS:
                c.fill = fill_in
        ws2.row_dimensions[i].height = 150
    n = len(data) + 1
    dv1 = DataValidation(type="list", formula1='"A,B,C,D"', allow_blank=True, showErrorMessage=True,
                         errorTitle="类别", error="请从 A / B / C / D 中选择")
    dv2 = DataValidation(type="list", formula1='"是,否"', allow_blank=True, showErrorMessage=True,
                         errorTitle="是否同意", error="请选择 是 或 否")
    ws2.add_data_validation(dv1)
    ws2.add_data_validation(dv2)
    dv1.add(f"K2:K{n}")
    dv2.add(f"L2:L{n}")
    ws2.freeze_panes = "C2"
    ws2.auto_filter.ref = f"A1:N{n}"
    wb.active = 1
    wb.save(OUT)
    print("written", OUT, "rows", len(data))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
