# -*- coding: utf-8 -*-
"""只读：输出满足纳入条件的全部高频整行（完整文本，JSON），供 C2 写掩码规则。
用法: python -I dump_scan_lines.py <data_dir> <out_dir>"""
import sys, os, re, json
from collections import Counter
import pandas as pd

data_dir, out_dir = sys.argv[1], sys.argv[2]
df = pd.read_csv(os.path.join(data_dir, "news.csv"), keep_default_na=False)
norm = lambda s: re.sub(r"\s+", " ", s.lower()).strip()
df["tn"] = df["text"].map(norm)
df = df[df["tn"].str.len() > 0]
df = df[~df["tn"].duplicated(keep="first")].reset_index(drop=True)
assert len(df) == 6058
isF = (df.label == "FAKE").to_numpy()
nF, nR = int(isF.sum()), int((~isF).sum())
cF, cR = Counter(), Counter()
for t, f in zip(df["text"], isF):
    (cF if f else cR).update({ln.strip() for ln in t.split("\n") if ln.strip()})
rows = []
for ln in set(cF) | set(cR):
    rf, rr = cF[ln] / nF, cR[ln] / nR
    hi, lo = max(rf, rr), min(rf, rr)
    if hi >= 0.005 and lo <= hi / 5:
        rows.append({"line": ln, "rate_fake": round(rf, 4), "rate_real": round(rr, 4), "n_fake": cF[ln], "n_real": cR[ln]})
rows.sort(key=lambda r: -max(r["rate_fake"], r["rate_real"]))
json.dump(rows, open(os.path.join(out_dir, "scan_lines_all.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for i, r in enumerate(rows, 1):
    print(i, r["n_fake"], r["n_real"], json.dumps(r["line"], ensure_ascii=True))
