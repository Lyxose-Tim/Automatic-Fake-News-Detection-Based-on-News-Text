# -*- coding: utf-8 -*-
"""给 pandoc 生成的 docx 中的独立公式（m:oMathPara）加编号：公式居中，编号 (1)、(2)… 右侧顶格。
做法：Word 原生的"#"公式编号——把公式包进单行公式数组 m:eqArr（maxDist=1），公式与编号之间放 "#"；
Word 显示时公式居中、"#" 后的编号右对齐到版心右边缘，公式仍是显示模式（分式、求和不缩小）。
段落去掉首行缩进，保证居中以版心为准。
用法: python -I number_equations.py <in.docx> [out.docx]（缺省原地修改）"""
import io
import re
import sys
import zipfile
from pathlib import Path

PARA = re.compile(r"<w:p>(<w:pPr>(?:(?!</w:pPr>|<w:p>).)*</w:pPr>)?(<m:oMathPara>(?:(?!</w:p>|<w:p>).)*?</m:oMathPara>)</w:p>", re.S)
INNER = re.compile(r"<m:oMathPara>(?:<m:oMathParaPr>.*?</m:oMathParaPr>)?<m:oMath>(.*)</m:oMath></m:oMathPara>", re.S)
PPR = ('<w:pPr><w:pStyle w:val="BodyText" /><w:spacing w:before="60" w:after="60" />'
       '<w:ind w:left="0" w:right="0" w:firstLine="0" w:firstLineChars="0" /><w:jc w:val="center" /></w:pPr>')


def number(xml):
    n = 0

    def rep(m):
        nonlocal n
        inner = INNER.fullmatch(m.group(2))
        if not inner or "<m:eqArr>" in inner.group(1):
            return m.group(0)
        n += 1
        body = inner.group(1)
        eq = ('<m:oMathPara><m:oMathParaPr><m:jc m:val="center" /></m:oMathParaPr><m:oMath><m:eqArr>'
              '<m:eqArrPr><m:maxDist m:val="1" /><m:ctrlPr /></m:eqArrPr><m:e>'
              f'{body}<m:r><m:t>#</m:t></m:r><m:d><m:dPr><m:ctrlPr /></m:dPr><m:e><m:r><m:rPr><m:sty m:val="p" /></m:rPr>'
              f'<m:t>{n}</m:t></m:r></m:e></m:d></m:e></m:eqArr></m:oMath></m:oMathPara>')
        return f"<w:p>{PPR}{eq}</w:p>"

    out = PARA.sub(rep, xml)
    # 只改公式段落：去掉 XML 标记后的正文文字必须与原来一致（公式编号除外）
    strip = lambda t: re.sub(r"<m:oMathPara>.*?</m:oMathPara>", "", t, flags=re.S)
    assert re.sub(r"<[^>]+>", "", strip(out)) == re.sub(r"<[^>]+>", "", strip(xml)), "non-equation text changed"
    assert out.count("<w:p>") == xml.count("<w:p>"), "paragraph count changed"
    return out, n


def main(src, dst=None):
    src = Path(src)
    dst = Path(dst) if dst else src
    with zipfile.ZipFile(src) as z:
        items = [(i, z.read(i.filename)) for i in z.infolist()]
    buf = io.BytesIO()
    n = 0
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for info, data in items:
            if info.filename == "word/document.xml":
                xml, n = number(data.decode("utf-8"))
                data = xml.encode("utf-8")
            z.writestr(info, data)
    dst.write_bytes(buf.getvalue())
    print(f"numbered equations: {n}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
