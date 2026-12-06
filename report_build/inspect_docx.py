# -*- coding: utf-8 -*-
"""查看 docx 的段落样式、字体与页面设置（只读）。用法: python -I inspect_docx.py <file.docx> [max_paragraphs]"""
import re
import sys
import zipfile

z = zipfile.ZipFile(sys.argv[1])
lim = int(sys.argv[2]) if len(sys.argv) > 2 else 200
doc = z.read("word/document.xml").decode("utf8")
n = 0
for m in re.finditer(r"<w:p[ >].*?</w:p>", doc, re.S):
    p = m.group(0)
    st = re.search(r'<w:pStyle w:val="([^"]+)"', p)
    t = "".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", p))
    fonts = sorted(set(re.findall(r'w:(?:eastAsia|ascii)="([^"]+)"', p)))
    sz = sorted(set(re.findall(r'<w:sz w:val="(\d+)"', p)))
    jc = re.search(r'<w:jc w:val="(\w+)"', p)
    if t.strip() or st:
        print(st.group(1) if st else "-", "|", jc.group(1) if jc else "", "|", fonts, sz, "|", t[:80])
        n += 1
        if n >= lim:
            break
sty = z.read("word/styles.xml").decode("utf8")
for m in re.finditer(r'<w:style [^>]*w:styleId="([^"]+)"[^>]*>(.*?)</w:style>', sty, re.S):
    name = re.search(r'<w:name w:val="([^"]+)"', m.group(2))
    f = sorted(set(re.findall(r'w:(?:eastAsia|ascii|hAnsi)="([^"]+)"', m.group(2))))
    sz = re.findall(r'<w:sz w:val="(\d+)"', m.group(2))
    print("STYLE", m.group(1), "=", name.group(1) if name else "?", f, sz)
dd = re.search(r"<w:docDefaults>.*?</w:docDefaults>", sty, re.S)
print("DEFAULTS", dd.group(0)[:600] if dd else None)
print(re.search(r"<w:sectPr.*?</w:sectPr>", doc, re.S).group(0)[:900])
