# -*- coding: utf-8 -*-
"""事后分析 P4（D13）：DistilBERT 的 5 折 CV 分解与截断对照（CUMCM 环境）。只用开发集，不调用 load_test()。
  --config {T1cv,T3cv,T2cv,T4cv} --fold {0..4}   每次一次训练（超参数与 E10 相同，seed 42），结果缓存到 outputs/p4_parts/
  --stage assemble                               汇总 p4_ 表
复用 s12_bert 的 train / predict（s12 不做任何修改）；掩码文本读 s16 p3_cache 生成的开发集缓存。
"""
import os
import sys
import time
import argparse
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["USE_HUB_KERNELS"] = "NO"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import config
import common
import s12_bert as s12

CONFIGS = {"T1cv": ("V0", "head"), "T3cv": ("V0", "head128+tail382"),
           "T2cv": ("V4", "head"), "T4cv": ("V4", "head128+tail382")}
EVAL_FULL = ["V0", "Q", "M", "MQ", "V4"]
PART = config.OUT_DIR / "p4_parts"
CACHE = config.OUT_DIR / "p_parts"
SEED = 42


def masked(dev, v):
    if v == "V0":
        return dev
    c = common.read_csv(CACHE / f"masked_dev_{v}.csv").set_index("row_id").loc[dev["row_id"]]
    d = dev.copy()
    d["title"], d["text"] = c["title"].to_numpy(), c["text"].to_numpy()
    return d


def encode_any(tok, df_masked, trunc):
    """与 s12.encode 相同的拼接、分词与截断；df_masked 已按变体掩码。"""
    texts = common.full_text(df_masked, "V0", sep=". ").tolist()
    ids = tok(texts, add_special_tokens=False, truncation=False)["input_ids"]
    out = []
    for x in ids:
        if trunc == "head":
            x = x[:510]
        elif len(x) > 510:
            x = x[:128] + x[-382:]
        out.append([tok.cls_token_id] + list(x) + [tok.sep_token_id])
    return out


def run(cfg, k, force):
    PART.mkdir(parents=True, exist_ok=True)
    outp = PART / f"{cfg}_f{k}.csv"
    if outp.exists() and not force:
        print(f"{outp.name} exists, skipped")
        return
    import torch
    from transformers import AutoTokenizer
    t0 = time.perf_counter()
    common.verify_splits_md5()
    tok = AutoTokenizer.from_pretrained(s12.MODEL)
    dev = common.load_dev()
    train_v, trunc = CONFIGS[cfg]
    tr, va = dev[dev.cv_fold != k], dev[dev.cv_fold == k]
    assert not set(tr.group_id) & set(va.group_id)
    # 与 s12.encode 的一致性核对（前 20 条训练样本）
    s12key = {("V0", "head"): "T1", ("V0", "head128+tail382"): "T3", ("V4", "head"): "T2"}.get((train_v, trunc))
    probe = tr.head(20)
    if s12key:
        assert encode_any(tok, masked(probe, train_v), trunc) == s12.encode(tok, probe, s12key), "encode mismatch vs s12"
    else:   # T4cv：V4 + 头尾截断，与 s12 的 V4 文本 + T3 截断逻辑核对
        assert encode_any(tok, masked(probe, "V4"), trunc) == encode_any(tok, common.masked_df(probe, "V4"), trunc)
    dev_t = torch.device("cuda")
    s_tr = encode_any(tok, masked(tr, train_v), trunc)
    model, hist = s12.train(s_tr, tr["y"].to_numpy(), SEED, dev_t, tok.pad_token_id)
    evals = EVAL_FULL if cfg in ("T1cv", "T3cv") else ["V4"]
    yv = va["y"].to_numpy()
    rows, oof, seqs = [], [], {}
    for v in evals:
        seqs[v] = encode_any(tok, masked(va, v), trunc)
        prob = s12.predict(model, seqs[v], tok.pad_token_id, dev_t)
        pred = (prob > 0.5).astype(int)
        rows.append({"exp_id": "P4", "config": cfg, "train_text": train_v, "truncation": trunc, "eval_text": v, "fold": k,
                     **common.compute_metrics(yv, pred, prob), "n_train": len(tr), "n_val": len(va),
                     "train_seconds": round(sum(h["epoch_seconds"] for h in hist), 1),
                     "final_train_loss": round(hist[-1]["train_loss"], 4)})
        oof.append(pd.DataFrame({"row_id": va["row_id"].to_numpy(), "config": cfg, "eval_text": v, "fold": k,
                                 "y_true": yv, "y_pred": pred, "y_score": prob}))
    if "MQ" in seqs:   # tokenizer 忽略空白：MQ 与 V4 的 token id 必须完全相同，预测也必须完全相同
        assert seqs["MQ"] == seqs["V4"], "MQ token ids != V4 token ids"
        a, b = oof[evals.index("MQ")], oof[evals.index("V4")]
        assert (a["y_pred"].to_numpy() == b["y_pred"].to_numpy()).all(), "MQ predictions != V4 predictions"
    pd.concat(oof).to_csv(PART / f"{cfg}_f{k}_oof.csv", index=False, encoding="utf-8")
    pd.DataFrame(rows).to_csv(outp, index=False, encoding="utf-8")
    common.record_runtime(f"s15_bert_cv[{cfg}_f{k}]", time.perf_counter() - t0)
    print(f"{cfg} fold {k}: " + " ".join(f"{r['eval_text']} {r['accuracy']:.4f}" for r in rows)
          + f"  ({time.perf_counter() - t0:.0f}s)", flush=True)


def assemble():
    from s16_posthoc2 import decomposition
    folds = pd.concat([common.read_csv(PART / f"{c}_f{k}.csv") for c in CONFIGS for k in range(config.N_FOLDS)],
                      ignore_index=True)
    oof = pd.concat([common.read_csv(PART / f"{c}_f{k}_oof.csv") for c in CONFIGS for k in range(config.N_FOLDS)],
                    ignore_index=True)
    common.save_table(folds, "p4_bert_cv_folds")
    common.save_table(oof, "p4_bert_oof")
    summ = folds.groupby(["config", "eval_text"], sort=False).agg(
        n_folds=("fold", "count"), accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
        f1_macro_mean=("f1_macro", "mean"), roc_auc_mean=("roc_auc", "mean"),
        train_seconds_mean=("train_seconds", "mean")).reset_index()
    common.save_table(summ, "p4_bert_cv_summary")
    dec = pd.concat([decomposition(folds[folds.config == c], c) for c in ("T1cv", "T3cv")], ignore_index=True)
    dec[["mean", "std"]] = dec[["mean", "std"]].round(4)
    common.save_table(dec, "p4_bert_decomp")
    f0 = folds[folds.eval_text == "V0"]
    f4 = folds[(folds.eval_text == "V4") & folds.config.isin(["T2cv", "T4cv"])]
    r1 = common.paired_compare(f0, "T1cv", "T3cv")
    r2 = common.paired_compare(f4, "T2cv", "T4cv")
    concl = ("T3 的优势主要来自信息量" if r2["b_wins"] else "T3 的优势主要来自结尾的捷径")
    t3 = pd.DataFrame([{"comparison": "train V0, eval V0: T3cv vs T1cv", **r1},
                       {"comparison": "train V4, eval V4: T4cv vs T2cv", **r2}])
    t3["conclusion_rule"] = ["参考：原文条件下 T3 是否胜出",
                             f"判定：V4 训练下 T3（=T4cv）{'仍胜出' if r2['b_wins'] else '不再胜出'} → {concl}"]
    common.save_table(t3, "p4_t3_vs_t1")
    print(summ.round(4).to_string(index=False))
    print(dec.to_string(index=False))
    print(t3.round(5).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=list(CONFIGS))
    ap.add_argument("--fold", type=int, choices=range(config.N_FOLDS))
    ap.add_argument("--stage", choices=["run", "assemble"], default="run")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.stage == "assemble":
        return assemble()
    assert a.config and a.fold is not None
    run(a.config, a.fold, a.force)


if __name__ == "__main__":
    main()
