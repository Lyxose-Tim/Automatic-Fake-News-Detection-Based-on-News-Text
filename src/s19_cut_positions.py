# -*- coding: utf-8 -*-
"""事后分析 P9 第 1 步（D14，CUMCM 环境）：BERT T1 看到的字符范围。只读开发集，不调用 load_test()。
对每条开发样本、每种评估文本 t ∈ {V0, Q, M, MQ, V4}，用 DistilBERT fast tokenizer（add_special_tokens=False，
return_offsets_mapping=True）对 full_text(t, sep=". ") 分词，取第 510 个 token 的字符结束位置为截断点（不足 510 取全文）。
核对：截断字符串重新分词后与原前 510 个 token 一致的比例必须 >= 99%。"""
import os
import sys
import hashlib
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["USE_HUB_KERNELS"] = "NO"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from transformers import AutoTokenizer

import config
import common

tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
dev = common.load_dev()
rows = []
for v in ("V0", "Q", "M", "MQ", "V4"):
    texts = common.full_text(dev, v, sep=". ").tolist()
    enc = tok(texts, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
    cut_texts, cuts = [], []
    for t, ids, off in zip(texts, enc["input_ids"], enc["offset_mapping"]):
        cut = off[509][1] if len(ids) > 510 else len(t)
        cuts.append(cut)
        cut_texts.append(t[:cut])
    re_ids = tok(cut_texts, add_special_tokens=False, truncation=False)["input_ids"]
    for rid, t, ids, cut, rr in zip(dev["row_id"], texts, enc["input_ids"], cuts, re_ids):
        rows.append({"row_id": int(rid), "variant": v, "cut_char": int(cut), "n_tokens": len(ids),
                     "retokenize_match": rr == ids[:510], "text_sha256": hashlib.sha256(t.encode("utf-8")).hexdigest()})
out = pd.DataFrame(rows)
common.save_table(out, "p9_cut_positions")
s = out.groupby("variant", sort=False).agg(n=("row_id", "size"), match_rate=("retokenize_match", "mean"),
                                           n_mismatch=("retokenize_match", lambda x: int((~x).sum())),
                                           share_truncated=("n_tokens", lambda x: float((x > 510).mean())))
print(s.to_string())
assert (s["match_rate"] >= 0.99).all(), "re-tokenisation agreement below 99%"
