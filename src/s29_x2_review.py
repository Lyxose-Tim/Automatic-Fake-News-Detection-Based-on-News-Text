# -*- coding: utf-8 -*-
"""X2 高置信错误复核（开发集，不训练、不预测，只读已有折外预测）。不调用 load_test()。
  --job collect    样本 = o4_top_errors 的 20 条（DETECTOR，P6 折外、校准后置信度）
                   + STD（P4 的 T3cv，V0 折外）置信度最高的 10 条错误 + FINAL_LR（e6_oof_v0，sigmoid(|决策值|)）最高的 10 条错误，
                   按 row_id 去重合并；把标题与正文前 1500 字符写到 outputs/x_parts/x2_reading.txt 供逐条阅读（不进快照）
  --job finalize   读取标注 outputs/x_parts/x2_labels.csv（row_id、category、reason），写 x2_error_review、x2_summary
类别（预先写定）：A 疑似标签噪声；B 观点或评论类，真假边界模糊；C 模型错误（从内容可判断）；D 无法判断（正文过短或残缺）。
标注由模型（Claude）辅助完成，未经人工复核，证据等级 D。
"""
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import config
import common

EXT_OUT = config.OUT_DIR / "ext"
PARTS = config.OUT_DIR / "x_parts"
LAB = {1: "FAKE", 0: "REAL"}


def candidates():
    t = common.read_csv(config.OUT_DIR / "opt" / "o4_top_errors.csv")
    det = pd.DataFrame({"row_id": t.row_id, "source_model": "DETECTOR (P6 OOF)", "true_label": t.true_label,
                        "pred_label": np.where(t.true_label == "FAKE", "REAL", "FAKE"), "confidence": t.confidence,
                        "rank_in_model": t["rank"]})
    p4 = common.read_csv(config.TABLE_DIR / "p4_bert_oof.csv")
    s = p4[(p4.config == "T3cv") & (p4.eval_text == "V0")].copy()
    s["conf"] = np.maximum(s.y_score, 1 - s.y_score)
    s = s[s.y_pred != s.y_true].sort_values("conf", ascending=False, kind="stable").head(10)
    std = pd.DataFrame({"row_id": s.row_id, "source_model": "STD (T3cv OOF)", "true_label": s.y_true.map(LAB),
                        "pred_label": s.y_pred.map(LAB), "confidence": s.conf.round(6), "rank_in_model": range(1, 11)})
    e = common.read_csv(config.TABLE_DIR / "e6_oof_v0.csv").copy()
    e["conf"] = 1 / (1 + np.exp(-np.abs(e.y_score)))
    e = e[e.y_pred != e.y_true].sort_values("conf", ascending=False, kind="stable").head(10)
    lr = pd.DataFrame({"row_id": e.row_id, "source_model": "FINAL_LR (e6_oof_v0)", "true_label": e.y_true.map(LAB),
                       "pred_label": e.y_pred.map(LAB), "confidence": e.conf.round(6), "rank_in_model": range(1, 11)})
    allc = pd.concat([det, std, lr], ignore_index=True)
    return allc


def job_collect():
    allc = candidates()
    PARTS.mkdir(parents=True, exist_ok=True)
    dev = common.load_dev().set_index("row_id")
    u = allc.groupby("row_id", sort=False).agg(source_models=("source_model", lambda x: " + ".join(x)),
                                               true_label=("true_label", "first")).reset_index()
    with open(PARTS / "x2_reading.txt", "w", encoding="utf-8") as f:
        for r in u.itertuples():
            d = dev.loc[r.row_id]
            f.write(f"=== row_id {r.row_id} | true {r.true_label} | wrong in: {r.source_models} | n_tok {d.n_tok}\n")
            f.write(f"TITLE: {d.title}\nTEXT: {str(d.text)[:1500]}\n\n")
    allc.to_csv(PARTS / "x2_candidates.csv", index=False, encoding="utf-8")
    print(len(allc), "candidate rows;", len(u), "unique row_ids")
    print(allc.groupby("source_model").size())


def job_finalize():
    allc = common.read_csv(PARTS / "x2_candidates.csv")
    lab = common.read_csv(PARTS / "x2_labels.csv")
    assert set(lab.row_id) == set(allc.row_id), "every unique row_id needs exactly one label"
    assert lab.category.isin(list("ABCD")).all() and lab.row_id.is_unique
    rev = allc.merge(lab, on="row_id", how="left")
    rev["annotation"] = "model-assisted (Claude), not reviewed by a person; evidence level D"
    xs = rev[["row_id", "source_model", "true_label", "pred_label", "confidence", "category", "reason", "annotation"]]
    EXT_OUT.mkdir(parents=True, exist_ok=True)
    xs.to_csv(EXT_OUT / "x2_error_review.csv", index=False, encoding="utf-8", lineterminator="\n")
    sm = pd.crosstab(rev.source_model, rev.category).reindex(columns=list("ABCD"), fill_value=0)
    sm.loc["all unique row_ids"] = lab.category.value_counts().reindex(list("ABCD"), fill_value=0)
    sm["total"] = sm.sum(axis=1)
    sm.reset_index().rename(columns={"index": "source_model"}).to_csv(EXT_OUT / "x2_summary.csv", index=False,
                                                                      encoding="utf-8", lineterminator="\n")
    print(sm)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=["collect", "finalize"])
    globals()[f"job_{ap.parse_args().job}"]()
