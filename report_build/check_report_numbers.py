# -*- coding: utf-8 -*-
"""报告数字核对：与 _eval_scripts/check_results_numbers.py 相同的逻辑——正文中每个小数都必须能在
outputs/tables、outputs/final、outputs/opt、outputs/ext、outputs/plan_fill、outputs/audit 的某个数值（四舍五入后）中找到。
排除：参考文献与第 7 章（代码）、标题行、代码块与反引号内容、图片链接、"图 N / 表 N / 附表 X1"等编号、
"第 3.2 节"类章节引用、软件版本号。百分数按 x/100 核对（如 95.5% 对应 0.955）。
用法: python -I check_report_numbers.py <报告正文.md> <fake_news_dir>"""
import glob
import os
import re
import sys
from decimal import Decimal, ROUND_HALF_UP

import pandas as pd

md, root = sys.argv[1], sys.argv[2]
vals = set()
for d in ("tables", "final", "opt", "ext", "plan_fill", "audit"):
    for f in glob.glob(os.path.join(root, "outputs", d, "*.csv")):
        df = pd.read_csv(f, keep_default_na=False)
        for c in df.columns:
            for v in df[c]:
                try:
                    x = float(v)
                except (TypeError, ValueError):
                    for m in re.findall(r"-?\d+\.\d+", str(v)):
                        vals.add(m.lstrip("-"))
                    continue
                if x != x:
                    continue
                for k in range(0, 6):
                    vals.add(f"{Decimal(repr(abs(x))).quantize(Decimal(1).scaleb(-k), rounding=ROUND_HALF_UP):.{k}f}")
text = open(md, encoding="utf-8").read()
a, b, c = text.find("\n# 6 参考文献"), text.find("\n# 7 实验代码"), text.find("\n# 附录")
text = text[:a] + text[c:]                                    # 去掉参考文献与第 7 章
t = re.sub(r"```.*?```", " ", text, flags=re.S)
t = re.sub(r"`[^`]*`", " ", t)
t = re.sub(r"(?m)^#+ .*$", " ", t)
t = re.sub(r"!\[[^\]]*\]\([^)]*\)\{[^}]*\}", lambda m: re.sub(r"\]\(.*", "]", m.group(0)), t)   # 保留图注，去掉路径
t = re.sub(r"\]\([^)]*\)", "]", t)
t = re.sub(r"(附表|附图)\s*[A-Z]\d+", " ", t)
t = re.sub(r"(图|表)\s*\d+", " ", t)
t = re.sub(r"第\s*\d+(\.\d+)?(\s*[–-]\s*\d+(\.\d+)?)?\s*节", " ", t)
t = re.sub(r"Python \d+\.\d+(\.\d+)?", " ", t)
nums = re.findall(r"(?<![\w.])(\d+\.\d+)(?![\w.])(\s*%)?", t)
miss = set()
for n, pct in nums:
    if pct:
        k = len(n.split(".")[1]) + 2
        q = f"{(Decimal(n) / 100).quantize(Decimal(1).scaleb(-k), rounding=ROUND_HALF_UP):.{k}f}"
        if q not in vals:
            miss.add(n + "%")
    elif n not in vals:
        miss.add(n)
print("decimal numbers in report body + appendices:", len(nums), " distinct:", len({n for n, _ in nums}))
print("not found in any table (after rounding):", sorted(miss, key=lambda s: float(s.rstrip("%"))))
