# -*- coding: utf-8 -*-
"""只读：核对 C2 整行规则的命中数与扫描计数一致，并跑 s08 的 V4 自检。
用法: python -I check_line_rules.py <fake_news_src_dir> <data_dir>"""
import sys, os, re, json
src, data_dir = sys.argv[1], sys.argv[2]
sys.path.insert(0, src)
import pandas as pd
import config, common
from s08_shortcuts import self_check

df = pd.read_csv(os.path.join(data_dir, "news.csv"), keep_default_na=False)
norm = lambda s: re.sub(r"\s+", " ", s.lower()).strip()
df["tn"] = df["text"].map(norm)
df = df[df["tn"].str.len() > 0]
df = df[~df["tn"].duplicated(keep="first")].reset_index(drop=True)
isF = (df.label == "FAKE").to_numpy()
ok = True
for grp, lines in (("V1", config.LINES_V1), ("V2", config.LINES_V2)):
    for ln in lines:
        m = df["text"].str.contains(config.line_rule(ln), regex=True).to_numpy()
        exp = sum(ln == x.strip() for t in df["text"] for x in {y.strip() for y in t.split("\n")})
        flag = "" if m.sum() == exp else "  <-- MISMATCH"
        ok &= m.sum() == exp
        print(f"{grp} nF={m[isF].sum():>3} nR={m[~isF].sum():>3} (scan {exp:>3}){flag}  {ln[:60]!r}")
print("all line rules match scan counts:", ok)
print("self-check V4 output:", repr(self_check()[:300]))
