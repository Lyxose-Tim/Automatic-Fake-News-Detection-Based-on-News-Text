# -*- coding: utf-8 -*-
"""最终模型与交付（F1–F4）的共用函数。预处理全部复用 common / s12_bert / s15_bert_cv，不复制代码。
本模块不调用 load_test()。CUMCM 环境（Python 3.11、torch、transformers）。"""
from __future__ import annotations

import os
import json
import math
import hashlib
import datetime
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["USE_HUB_KERNELS"] = "NO"
import numpy as np
import pandas as pd

import config
import common

FINAL_DIR = config.OUT_DIR / "final"
MODEL_DIR = FINAL_DIR / "models"
CHUNK, MAX_CHUNKS = 510, 4
HT = "head128+tail382"


def fsave(df: pd.DataFrame, name: str) -> Path:
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    p = FINAL_DIR / f"{name}.csv"
    df.to_csv(p, index=False, encoding="utf-8", lineterminator="\n")
    return p


def frun(stage: str, seconds: float) -> None:
    """耗时记录写 outputs/final/f_runtime.csv（不写 v1 冻结的 outputs/tables/runtime.csv）。"""
    p = FINAL_DIR / "f_runtime.csv"
    row = pd.DataFrame([{"stage": stage, "seconds": round(float(seconds), 1),
                         "finished_at": datetime.datetime.now().isoformat(timespec="seconds")}])
    if p.exists():
        old = common.read_csv(p)
        row = pd.concat([old[old.stage != stage], row], ignore_index=True)
    fsave(row, "f_runtime")


def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained("distilbert-base-uncased")


# ------------------------------------------------------------------ 输入构造
def masked(df: pd.DataFrame, variant: str) -> pd.DataFrame:
    return common.masked_df(df, variant)


def encode_ht(tok, df: pd.DataFrame, variant: str):
    """C1 / ROBUST：先按变体掩码，再用 s15.encode_any（与 s12 / P4 相同的拼接、分词与头 128 + 尾 382 截断）。"""
    import s15_bert_cv as s15
    return s15.encode_any(tok, masked(df, variant), HT)


def encode_chunks(tok, df: pd.DataFrame, variant: str = "V0"):
    """C3：full_text(variant, sep='. ') 分词后切成不重叠的 510 token 块，每篇最多 4 块；返回 (块序列, 所属文档下标)。"""
    texts = common.full_text(masked(df, variant), "V0", sep=". ").tolist()
    ids = tok(texts, add_special_tokens=False, truncation=False)["input_ids"]
    seqs, doc = [], []
    for i, x in enumerate(ids):
        n = min(MAX_CHUNKS, max(1, math.ceil(len(x) / CHUNK)))
        for c in range(n):
            seqs.append([tok.cls_token_id] + list(x[c * CHUNK:(c + 1) * CHUNK]) + [tok.sep_token_id])
            doc.append(i)
    return seqs, np.array(doc)


# ------------------------------------------------------------------ 推理
def predict_logits(model, seqs, pad_id, device, batch: int = 32) -> np.ndarray:
    import torch
    import s12_bert as s12
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(seqs), batch):
            ids, att = s12.collate(seqs[i:i + batch], pad_id)
            ids, att = ids.to(device), att.to(device)
            if device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.float16):
                    lg = model(input_ids=ids, attention_mask=att).logits
            else:
                lg = model(input_ids=ids, attention_mask=att).logits
            out.append(lg.float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 2), np.float32)


def softmax_fake(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e[:, 1] / e.sum(axis=1)


def doc_prob_chunks(chunk_logits: np.ndarray, doc: np.ndarray, n_docs: int) -> np.ndarray:
    """C3：每篇文档的块 logit 取均值后 softmax。"""
    s = np.zeros((n_docs, 2))
    np.add.at(s, doc, chunk_logits)
    cnt = np.bincount(doc, minlength=n_docs)[:, None]
    return softmax_fake(s / cnt)


# ------------------------------------------------------------------ 保存 / 加载
def save_bert(model, tok, path: Path, meta: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    model.half().save_pretrained(path, safe_serialization=True)
    tok.save_pretrained(path)
    meta = dict(meta, weights_sha256=sha256_file(path / "model.safetensors"),
                saved_at=datetime.datetime.now().isoformat(timespec="seconds"))
    (path / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def load_bert(path: Path, device):
    """fp16 权重加载后转 fp32；GPU 上推理时用 fp16 autocast（与训练时的评估方式一致）。"""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    model = AutoModelForSequenceClassification.from_pretrained(path, use_kernels=False).float().to(device)
    tok = AutoTokenizer.from_pretrained(path)
    meta = json.loads((Path(path) / "meta.json").read_text(encoding="utf-8"))
    return model, tok, meta


def bert_prob(model, tok, df: pd.DataFrame, recipe: str, device) -> np.ndarray:
    """按配方返回 P(FAKE)：'C1' = V0 头尾；'ROBUST' = V4 头尾；'C3' = V0 全文分块。"""
    if recipe == "C1":
        return softmax_fake(predict_logits(model, encode_ht(tok, df, "V0"), tok.pad_token_id, device))
    if recipe == "ROBUST":
        return softmax_fake(predict_logits(model, encode_ht(tok, df, "V4"), tok.pad_token_id, device))
    if recipe == "C3":
        seqs, doc = encode_chunks(tok, df, "V0")
        return doc_prob_chunks(predict_logits(model, seqs, tok.pad_token_id, device), doc, len(df))
    raise ValueError(recipe)


# ------------------------------------------------------------------ LR（FINAL_LR 配方）
def train_lr(dev: pd.DataFrame) -> dict:
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    fcfg = json.load(open(config.OUT_DIR / "f_best.json", encoding="utf-8"))
    C = float(json.load(open(config.OUT_DIR / "c_best.json", encoding="utf-8"))["C_best"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        vec, (X,) = common.featurize(fcfg, dev, [dev])
        clf = LogisticRegression(C=C, penalty="l2", **config.LR_KW).fit(X, dev["y"].to_numpy())
    return {"vectorizer": vec, "clf": clf, "fcfg": fcfg, "C": C}


def lr_texts(bundle: dict, df: pd.DataFrame) -> pd.Series:
    return common.full_text(df, "V0", field=bundle["fcfg"]["field"])


def lr_decision(bundle: dict, df: pd.DataFrame) -> np.ndarray:
    return bundle["clf"].decision_function(bundle["vectorizer"].transform(lr_texts(bundle, df)))


def lr_prob(bundle: dict, df: pd.DataFrame) -> np.ndarray:
    return 1 / (1 + np.exp(-lr_decision(bundle, df)))


def lr_contributions(bundle: dict, title: str, text: str, k: int = 10):
    """贡献最大的 k 个字符 n-gram（系数 × TF-IDF 值），按绝对值排序。"""
    df = pd.DataFrame({"title": [title], "text": [text]})
    x = bundle["vectorizer"].transform(lr_texts(bundle, df)).tocsr()
    names = bundle["vectorizer"].get_feature_names_out()
    coef = bundle["clf"].coef_.ravel()
    c = x.data * coef[x.indices]
    o = np.argsort(-np.abs(c))[:k]
    return [(str(names[x.indices[i]]), float(c[i])) for i in o]
