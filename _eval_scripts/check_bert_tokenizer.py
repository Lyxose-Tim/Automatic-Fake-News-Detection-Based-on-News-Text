# -*- coding: utf-8 -*-
"""P2 第 4 步：DistilBERT tokenizer 对排版伪影是否敏感（不训练；只读开发集，不调用 load_test）。
用法: <CUMCM python> -I check_bert_tokenizer.py <fake_news_src>"""
import os, sys
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["USE_HUB_KERNELS"] = "NO"
sys.path.insert(0, sys.argv[1])
import pandas as pd
from transformers import AutoTokenizer
import config, common
from s14_posthoc import typo_df

tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
ids = lambda s: tok(s, add_special_tokens=False)["input_ids"]
rows = []
pairs = [("in  .", "in ."), ("in  .", "in."), ("in .", "in."),
         ("don’t", "don't")]                       # 最后一行为补充：弯 / 直撇号
for a, b in pairs:
    ia, ib = ids(a), ids(b)
    rows.append({"check": "string pair", "input_a": repr(a), "input_b": repr(b), "ids_a": " ".join(map(str, ia)),
                 "ids_b": " ".join(map(str, ib)), "tokens_a": " ".join(tok.convert_ids_to_tokens(ia)),
                 "tokens_b": " ".join(tok.convert_ids_to_tokens(ib)), "identical": ia == ib, "n_samples": 1,
                 "n_identical": int(ia == ib)})

dev = common.load_dev().sample(50, random_state=config.SEED).reset_index(drop=True)
for name, va, typo_of in (("V4 vs TYPO(V4)", "V4", "V4"), ("V0 vs TYPO(V0) [supplementary]", "V0", "V0")):
    a = common.full_text(dev, va, sep=". ").tolist()
    b = common.full_text(typo_df(dev, typo_of), "V0", sep=". ").tolist()
    same = [ids(x) == ids(y) for x, y in zip(a, b)]
    rows.append({"check": name, "input_a": f"{va} title + '. ' + text", "input_b": f"TYPO({typo_of}) title + '. ' + text",
                 "ids_a": "", "ids_b": "", "tokens_a": "", "tokens_b": "", "identical": all(same),
                 "n_samples": len(same), "n_identical": int(sum(same))})
out = pd.DataFrame(rows)
common.save_table(out, "p2_bert_tokenizer_check")
print(out[["check", "input_a", "input_b", "tokens_a", "tokens_b", "identical", "n_identical", "n_samples"]].to_string(index=False))
