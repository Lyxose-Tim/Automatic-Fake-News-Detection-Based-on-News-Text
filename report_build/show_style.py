# -*- coding: utf-8 -*-
"""打印 docx 中指定样式的 XML 定义（只读）。用法: python -I show_style.py <file.docx> <styleId>..."""
import re
import sys
import zipfile

s = zipfile.ZipFile(sys.argv[1]).read("word/styles.xml").decode("utf8")
for sid in sys.argv[2:]:
    m = re.search(r'<w:style [^>]*w:styleId="%s".*?</w:style>' % re.escape(sid), s, re.S)
    print(m.group(0) if m else f"no style {sid}")
