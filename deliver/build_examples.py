# -*- coding: utf-8 -*-
"""为 demo 挑选内置示例（只用开发集，不读测试集）。CUMCM 环境。
规则：在正文 ≤ 2500 字符、含弯引号的开发集样本中，用 std 模型分别预测原文和"只把弯引号换成直引号"（common 的 Q 变体）
的文本，找出预测从 FAKE 翻转为 REAL 的样本，取原文 P(FAKE) 最高的一条；再各取一条 std 与 robust 都判对、正文最短的
REAL 和 FAKE 样本。注意：开发集也是交付模型的训练数据，示例只用于演示行为，不代表泛化性能。
输出 deliver/examples.json 与 outputs/final/f4_examples.csv。"""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict import Predictor, fl  # noqa: E402
import common  # noqa: E402
import pandas as pd  # noqa: E402

dev = common.load_dev()
std, rob = Predictor("std"), Predictor("robust")
cand = dev[(dev["text"].str.len() <= 2500) & dev["text"].str.contains("[“”‘’]", regex=True)].reset_index(drop=True)
q = common.masked_df(cand, "Q")
p0, pq = std.p_fake(cand), std.p_fake(q)
cand = cand.assign(p_std_orig=p0, p_std_straight=pq)
flips = cand[(cand.p_std_orig > 0.5) & (cand.p_std_straight <= 0.5)].sort_values("p_std_orig", ascending=False)
print("candidates:", len(cand), " FAKE->REAL flips:", len(flips), " (true FAKE among flips:", int((flips.label == "FAKE").sum()), ")")
short = dev[dev["text"].str.len().between(400, 1500)].reset_index(drop=True)
ps, pr = std.p_fake(short), rob.p_fake(short)
short = short.assign(p_std=ps, p_rob=pr, L=short["text"].str.len())
ok_real = short[(short.label == "REAL") & (short.p_std < 0.5) & (short.p_rob < 0.5)].sort_values("L").head(1)
ok_fake = short[(short.label == "FAKE") & (short.p_std > 0.5) & (short.p_rob > 0.5)].sort_values("L").head(1)

ex, rows = [], []
for _, r in ok_real.iterrows():
    ex.append({"name": "REAL example (dev set)", "note": "Both modes say REAL.", "title": r.title, "text": r.text,
               "true_label": r.label, "row_id": int(r.row_id)})
for _, r in ok_fake.iterrows():
    ex.append({"name": "FAKE example (dev set)", "note": "Both modes say FAKE.", "title": r.title, "text": r.text,
               "true_label": r.label, "row_id": int(r.row_id)})
if len(flips):
    f = flips.iloc[0]
    fq = q[q.row_id == f.row_id].iloc[0]
    ex.append({"name": "Quote-style demo A: original (curly quotes)", "note": f"STD P(FAKE) = {f.p_std_orig:.3f} on the original text.",
               "title": f.title, "text": f.text, "true_label": f.label, "row_id": int(f.row_id)})
    ex.append({"name": "Quote-style demo B: same text, straight quotes", "note":
               f"Only curly quotes were replaced by straight quotes; STD P(FAKE) = {f.p_std_straight:.3f} — the STD label flips, "
               "ROBUST is unaffected because it normalises quotes anyway.",
               "title": fq.title, "text": fq.text, "true_label": f.label, "row_id": int(f.row_id)})
(Path(__file__).resolve().parent / "examples.json").write_text(json.dumps(ex, indent=1, ensure_ascii=False), encoding="utf-8")
for e in ex:
    df = pd.DataFrame({"title": [e["title"]], "text": [e["text"]]})
    rows.append({"example": e["name"], "row_id": e["row_id"], "true_label": e["true_label"],
                 "p_fake_std": float(std.p_fake(df)[0]), "p_fake_robust": float(rob.p_fake(df)[0])})
rows.append({"example": "summary: dev docs <= 2500 chars with curly quotes", "row_id": None, "true_label": None,
             "p_fake_std": len(cand), "p_fake_robust": None})
rows.append({"example": "summary: STD FAKE->REAL flips after straightening quotes", "row_id": None, "true_label": None,
             "p_fake_std": len(flips), "p_fake_robust": None})
fl.fsave(pd.DataFrame(rows), "f4_examples")
print(pd.DataFrame(rows).to_string(index=False))
