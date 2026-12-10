# -*- coding: utf-8 -*-
"""pandoc 生成的 docx 的版式修正（在 Word 后处理之前运行）：
1) 题注：参考模板没有 pandoc 用的 TableCaption / ImageCaption / CaptionedFigure 样式，题注因此沿用正文格式
   （首行缩进、小四）。这里补上三种样式：题注居中、不缩进、五号（10.5 磅，比正文小一号），表题与表格同页；
   图所在段落居中、不缩进、与图题同页。
2) 表格列宽：按单元格内容估算每列的"最长不可断片段"（下限）与"整行展开宽度"（上限），
   在版心宽度内按 CSS 自动表格布局的方式分配（先满足下限，余量按上限与下限之差分配），
   让长文字列拿到更多宽度、短列不留大片空白。列宽写入 tblGrid 与每个单元格的 tcW，表格布局固定。
   表格单元格改用 TableText 样式（五号、单倍行距、不缩进）：模板没有 pandoc 的 Compact 样式，单元格原先按正文小四排版。
3) 对齐：数字列与短文字列（含表头）水平居中，长文字列左对齐；单元格内容垂直居中。
只改格式属性，不改任何文字；脚本最后核对去掉标记后的全文不变。
用法: python -I format_docx.py <in.docx> [out.docx]（缺省原地修改）"""
import io
import re
import sys
import zipfile
import unicodedata
from pathlib import Path

TEXT_W = 9638            # 版心宽度（twips）：A4 11906 − 左右页边距 1134 × 2
UNIT = 118               # 表格正文五号（10.5 磅），半角字符约 5.25 磅 = 105 twips，另留 12% 余量
PAD = 140                # 单元格左右内边距合计（twips；tblCellMar 左右各 70）

CAPTION_STYLES = """<w:style w:type="paragraph" w:customStyle="1" w:styleId="TableCaption"><w:name w:val="Table Caption"/><w:basedOn w:val="Normal"/><w:qFormat/><w:pPr><w:keepNext/><w:spacing w:before="120" w:after="60" w:line="240" w:lineRule="auto"/><w:ind w:left="0" w:right="0" w:firstLine="0" w:firstLineChars="0"/><w:jc w:val="center"/></w:pPr><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="宋体"/><w:sz w:val="21"/><w:szCs w:val="21"/></w:rPr></w:style><w:style w:type="paragraph" w:customStyle="1" w:styleId="ImageCaption"><w:name w:val="Image Caption"/><w:basedOn w:val="Normal"/><w:qFormat/><w:pPr><w:spacing w:before="60" w:after="120" w:line="240" w:lineRule="auto"/><w:ind w:left="0" w:right="0" w:firstLine="0" w:firstLineChars="0"/><w:jc w:val="center"/></w:pPr><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="宋体"/><w:sz w:val="21"/><w:szCs w:val="21"/></w:rPr></w:style><w:style w:type="paragraph" w:customStyle="1" w:styleId="TableText"><w:name w:val="Table Text"/><w:basedOn w:val="Normal"/><w:pPr><w:snapToGrid w:val="0"/><w:spacing w:before="20" w:after="20" w:line="240" w:lineRule="auto"/><w:ind w:left="0" w:right="0" w:firstLine="0" w:firstLineChars="0"/></w:pPr><w:rPr><w:sz w:val="21"/><w:szCs w:val="21"/></w:rPr></w:style><w:style w:type="paragraph" w:customStyle="1" w:styleId="CaptionedFigure"><w:name w:val="Captioned Figure"/><w:basedOn w:val="Normal"/><w:pPr><w:keepNext/><w:spacing w:before="120" w:after="0" w:line="240" w:lineRule="auto"/><w:ind w:left="0" w:right="0" w:firstLine="0" w:firstLineChars="0"/><w:jc w:val="center"/></w:pPr></w:style>"""

TBL = re.compile(r"<w:tbl>.*?</w:tbl>", re.S)
ROW = re.compile(r"<w:tr>.*?</w:tr>|<w:tr .*?</w:tr>", re.S)
CELL = re.compile(r"<w:tc>.*?</w:tc>", re.S)
NUMERIC = re.compile(r"^[\s\d.,±+\-−–—<>≤≥=%/×\[\]()（）pnSDV]*$")


def plain(xml):
    return "".join(re.findall(r"<w:t(?: [^>]*)?>([^<]*)</w:t>", xml))


NARROW = set(" .,:;'|!()[]/ijlft")


def cw(ch):
    """以 Times New Roman 数字宽度为 1 的字宽估计；汉字与全角符号为 2。"""
    if unicodedata.east_asian_width(ch) in "WF":
        return 2
    if ch in NARROW:
        return 0.55
    if ch in "MWmw":
        return 1.6
    if ch.isupper():
        return 1.35
    return 1


def width(s):
    return sum(cw(c) for c in s)


def min_token(s):
    """最长不可断片段：CJK 字符可在任意处断行，拉丁 / 数字片段按空格断行；"a ± b"、"a → b" 视为一个整体。"""
    s = re.sub(r"\s*([±→])\s*", r"\1", s)
    s = re.sub(r"(?<=\d)\s*/\s*(?=[\d−-])", "/", s)
    best, cur = 0, 0
    for c in s:
        if c.isspace() or cw(c) == 2:
            best = max(best, cur)
            cur = 0
            if cw(c) == 2:
                best = max(best, 2)
        else:
            cur += cw(c)
    return max(best, cur)


def layout(cols_text):
    n = len(cols_text)
    avail = TEXT_W / UNIT - n * PAD / UNIT
    mins, maxs = [], []
    for j, col in enumerate(cols_text):
        head, body = col[0], col[1:] or [""]
        mn = max(max(min_token(t) for t in col), min(width(head), 8)) + 0.6   # 表头至少横排 4 个汉字
        mx = max(max(width(t) for t in body), mn) + 0.6       # 表头可以折行，不参与上限
        mx = max(mx, mn)
        if mx <= 21:                     # 10 个汉字以内的短列整行放下，不折行
            mn = mx
        mins.append(mn)
        maxs.append(mx)
    smin, smax = sum(mins), sum(maxs)
    if smax <= avail:
        w = [m + (avail - smax) * m / smax for m in maxs]
    elif smin <= avail:
        w = [a + (b - a) * (avail - smin) / (smax - smin) for a, b in zip(mins, maxs)]
    else:
        w = [a * avail / smin for a in mins]
    tw = [x * UNIT + PAD for x in w]
    k = TEXT_W / sum(tw)
    tw = [int(round(x * k)) for x in tw]
    tw[-1] += TEXT_W - sum(tw)
    return tw


def centred(j, col):
    body = [t.strip() for t in col[1:] if t.strip()]
    if not body:
        return False
    if all(NUMERIC.match(t) for t in body) and max(width(t) for t in body) <= 26:
        return True
    lim = 6 if j == 0 else 14
    return max(width(t) for t in body) <= lim


def set_jc(cell, centre):
    def fix(m):
        ppr = m.group(0)
        ppr = re.sub(r"<w:jc [^>]*/>", "", ppr)
        return ppr.replace("</w:pPr>", f'<w:jc w:val="{"center" if centre else "left"}"/></w:pPr>')
    cell = re.sub(r"<w:pPr>.*?</w:pPr>", fix, cell, flags=re.S)
    return cell


def fix_table(tbl):
    rows = ROW.findall(tbl)
    cells = [CELL.findall(r) for r in rows]
    n = len(cells[0]) if cells else 0
    if n < 2 or any(len(c) != n for c in cells) or "gridSpan" in tbl or "vMerge" in tbl:
        return tbl
    cols = [[plain(r[j]) for r in cells] for j in range(n)]
    tw = layout(cols)
    cen = [centred(j, cols[j]) for j in range(n)]
    if "<w:tblCellMar>" not in tbl:
        tbl = tbl.replace("<w:tblLook ", '<w:tblCellMar><w:left w:w="70" w:type="dxa"/><w:right w:w="70" w:type="dxa"/></w:tblCellMar><w:tblLook ', 1)
    tbl = re.sub(r"<w:tblGrid>.*?</w:tblGrid>", "<w:tblGrid>" + "".join(f'<w:gridCol w:w="{w}"/>' for w in tw) + "</w:tblGrid>",
                 tbl, count=1, flags=re.S)
    out = tbl
    for r, row_cells in zip(rows, cells):
        new_row = r
        for j, c in enumerate(row_cells):
            tcpr = f'<w:tcPr><w:tcW w:w="{tw[j]}" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
            c2 = re.sub(r"<w:tcPr\s*/>|<w:tcPr>.*?</w:tcPr>", tcpr, c, count=1, flags=re.S)
            c2 = set_jc(c2, cen[j]).replace('<w:pStyle w:val="Compact" />', '<w:pStyle w:val="TableText" />')
            new_row = new_row.replace(c, c2, 1)
        out = out.replace(r, new_row, 1)
    return out


def process(doc, styles):
    if 'w:styleId="TableCaption"' not in styles:
        styles = styles.replace("</w:styles>", CAPTION_STYLES + "</w:styles>")
    n = 0

    def rep(m):
        nonlocal n
        n += 1
        return fix_table(m.group(0))

    new = TBL.sub(rep, doc)
    assert plain(new) == plain(doc), "table text changed"
    return new, styles, n


def main(src, dst=None):
    src = Path(src)
    dst = Path(dst) if dst else src
    with zipfile.ZipFile(src) as z:
        items = [(i, z.read(i.filename)) for i in z.infolist()]
    d = {i.filename: data for i, data in items}
    doc, styles, n = process(d["word/document.xml"].decode("utf-8"), d["word/styles.xml"].decode("utf-8"))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for info, data in items:
            if info.filename == "word/document.xml":
                data = doc.encode("utf-8")
            elif info.filename == "word/styles.xml":
                data = styles.encode("utf-8")
            z.writestr(info, data)
    dst.write_bytes(buf.getvalue())
    print(f"tables laid out: {n}; caption styles added")


if __name__ == "__main__":
    main(*sys.argv[1:3])
