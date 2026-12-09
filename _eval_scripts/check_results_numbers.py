# -*- coding: utf-8 -*-
"""最终核对：RESULTS.md 中的每个小数，是否能在 outputs/tables/*.csv 的某个数值四舍五入后找到（也接受 e8 规则里的阈值等常量）。
用法: python -I check_results_numbers.py <fake_news_dir>"""
import sys, re, glob, os
from decimal import Decimal, ROUND_HALF_UP
import pandas as pd

root = sys.argv[1]
vals = set()
for f in glob.glob(os.path.join(root, "outputs", "tables", "*.csv")) + glob.glob(os.path.join(root, "outputs", "final", "*.csv")) \
        + glob.glob(os.path.join(root, "outputs", "opt", "*.csv")) \
        + glob.glob(os.path.join(root, "outputs", "ext", "*.csv")) \
        + glob.glob(os.path.join(root, "outputs", "plan_fill", "*.csv")) \
        + glob.glob(os.path.join(root, "outputs", "audit", "*.csv")):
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
            for d in range(0, 6):
                q = Decimal(repr(abs(x))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)
                vals.add(f"{q:.{d}f}")
text = open(os.path.join(root, "RESULTS.md"), encoding="utf-8").read()
# 去掉代码 / 版本号 / 哈希等非结果数字的上下文
text_s = re.sub(r"`[^`]*`", " ", text)
text_s = re.sub(r"(?m)^(#+ )\d+(\.\d+)*", r"\1", text_s)     # 小节编号（如 "### 11.3"）不是结果数字
text_s = re.sub(r"第\s*\d+(\.\d+)?\s*节", " ", text_s)            # 章节引用（如 "第 13.2 节"）
text_s = re.sub(r"Python \d+\.\d+\.\d+|torch \d+\.\d+\.\d+\S*|scikit-learn \d+\.\d+\.\d+|pandas \d+\.\d+\.\d+|"
                r"transformers \d+\.\d+\.\d+|CUDA \d+\.\d+", " ", text_s)
nums = re.findall(r"(?<![\w.])\d+\.\d+(?![\w.])", text_s)
miss = sorted({n for n in nums if n not in vals}, key=float)
print("decimal numbers in RESULTS.md:", len(nums), " distinct:", len(set(nums)))
print("not found in any table (after rounding):", miss)
