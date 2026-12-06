# -*- coding: utf-8 -*-
"""对开发集全部样本计算 common.full_text(变体) 的逐样本 SHA256（只读开发集）。
用法: python -I fulltext_hash.py <fake_news_src> save <out.csv> [变体列表，默认 V0,V1,V2,V3,V4]
      python -I fulltext_hash.py <fake_news_src> compare <before.csv> [同上]"""
import sys, hashlib
sys.path.insert(0, sys.argv[1])
import pandas as pd
import common

VARS = sys.argv[4].split(",") if len(sys.argv) > 4 else ["V0", "V1", "V2", "V3", "V4"]
dev = common.load_dev()
cols = {"row_id": dev["row_id"]}
for v in VARS:
    for field in ("both", "title", "text"):
        txt = common.full_text(dev, v, field=field)
        cols[f"{v}_{field}"] = [hashlib.sha256(s.encode("utf-8")).hexdigest() for s in txt]
cur = pd.DataFrame(cols)
if sys.argv[2] == "save":
    cur.to_csv(sys.argv[3], index=False)
    print("saved", cur.shape)
else:
    before = pd.read_csv(sys.argv[3])
    assert list(before.columns) == list(cur.columns) and len(before) == len(cur)
    diff = {c: int((before[c].astype(str).to_numpy() != cur[c].astype(str).to_numpy()).sum()) for c in cur.columns}
    print("mismatches per column:", diff)
    assert sum(diff.values()) == 0, "full_text output changed!"
    print("HASH CHECK OK:", ",".join(VARS), "identical for all", len(cur), "dev samples")
