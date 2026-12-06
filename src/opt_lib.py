# -*- coding: utf-8 -*-
"""O 阶段（识别模型优化）的共用函数。预注册计划：outputs/opt/opt_plan.md。
本模块不调用 load_test()。CUMCM 环境（Python 3.11、torch、transformers）。
输入构造：input_df(df, 形式, 预处理) = masked_df(masked_df(df, 形式), 预处理)；预处理作用在字符串上、分词之前。"""
from __future__ import annotations

import os
import json
import time
import datetime
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["USE_HUB_KERNELS"] = "NO"
import numpy as np
import pandas as pd

import config
import common
import final_lib as fl

OPT_DIR = config.OUT_DIR / "opt"
MODEL_DIR = OPT_DIR / "models"
PARTS = config.OUT_DIR / "o_parts"          # 中间结果与文本缓存（不进入快照）
FORMS = ("V0", "Q", "M", "MQ")
BACKBONES = {"distil": "distilbert-base-uncased", "bertbase": "bert-base-uncased"}
# 方案：训练文本、推理预处理（None = 无）、模型来源
SCHEMES = {
    "P1": ("V0", None, "T3cv"), "P2": ("V0", "Q", "T3cv"),
    "P3": ("V4", "V4", "P3"), "P4": ("V4", "Q", "P3"),
    "P5": ("Q", "Q", "P5"),
    "P6": ("MIX", "Q", "P6"), "P7": ("MIX", "V4", "P6"),
}
MODEL_SPEC = {"T3cv": "V0", "P3": "V4", "P5": "Q", "P6": "MIX"}     # 模型来源 → 训练文本
NAMES = {"P1": "STD", "P2": "STD-Q", "P3": "ROB-mask", "P4": "ROB-Q", "P5": "QN", "P6": "MIX", "P7": "MIX-mask"}
SIMPLICITY = ["P1", "P2", "P5", "P3", "P4", "P6", "P7"]
NB = 0.25                                   # Nadeau–Bengio 校正中的 n_val / n_train


def osave(df: pd.DataFrame, name: str) -> Path:
    OPT_DIR.mkdir(parents=True, exist_ok=True)
    p = OPT_DIR / f"{name}.csv"
    df.to_csv(p, index=False, encoding="utf-8", lineterminator="\n")
    return p


def orun(stage: str, seconds: float) -> None:
    p = OPT_DIR / "o_runtime.csv"
    row = pd.DataFrame([{"stage": stage, "seconds": round(float(seconds), 1),
                         "finished_at": datetime.datetime.now().isoformat(timespec="seconds")}])
    if p.exists():
        old = common.read_csv(p)
        row = pd.concat([old[old.stage != stage], row], ignore_index=True)
    osave(row, "o_runtime")


def plan_sha() -> str:
    return (config.LOG_DIR / "opt_plan.sha256").read_text(encoding="utf-8").split()[0]


# ------------------------------------------------------------------ 输入
def input_df(df: pd.DataFrame, form: str, pre: str | None) -> pd.DataFrame:
    d = common.masked_df(df, form)
    return common.masked_df(d, pre) if pre else d


def cache_key(form: str, pre: str | None) -> str:
    return f"{form}__{pre or 'none'}"


def load_cache(dev: pd.DataFrame, key: str) -> pd.DataFrame:
    """开发集文本缓存（由 s26 --job cache 生成），按 dev 的 row_id 顺序返回 title / text 已处理的副本。"""
    c = common.read_csv(PARTS / f"cache_{key}.csv").set_index("row_id").loc[dev["row_id"]]
    d = dev.copy()
    d["title"], d["text"] = c["title"].to_numpy(), c["text"].to_numpy()
    return d


def train_key(spec: str) -> str:
    """训练文本对应的缓存：V4 = V4(V0)；Q = Q(V0)；MIX 用 Q(V0) 与 MQ。"""
    return {"V0": cache_key("V0", None), "V4": cache_key("V0", "V4"), "Q": cache_key("Q", None),
            "MQ": cache_key("MQ", None)}[spec]


def tokenizer(backbone: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(BACKBONES[backbone])


def encode(tok, df_processed: pd.DataFrame):
    """df 已按形式与预处理处理；与 s12 / P4 / F 阶段相同的拼接、分词与头 128 + 尾 382 截断。"""
    import s15_bert_cv as s15
    return s15.encode_any(tok, df_processed, fl.HT)


# ------------------------------------------------------------------ 训练（与 s12.train 相同的计算，增加骨干、batch 与逐 epoch 输入）
def train_general(seq_fn, y, seed, dev, pad_id, model_name, micro=16, accum=1, log=print):
    """seq_fn(epoch) 返回该 epoch 的训练序列列表（长度固定）。seq_fn 为常数时，计算与 s12.train 相同。"""
    import torch
    import s12_bert as s12
    from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup
    s12.set_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2, use_kernels=False).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=s12.LR, weight_decay=s12.WD)
    n = len(y)
    eff = micro * accum
    steps_per_epoch = int(np.ceil(n / eff))
    total = steps_per_epoch * s12.EPOCHS
    sched = get_linear_schedule_with_warmup(opt, int(round(s12.WARMUP * total)), total)
    scaler = torch.amp.GradScaler("cuda")
    g = torch.Generator().manual_seed(seed)
    yt = torch.tensor(y, dtype=torch.long)
    hist = []
    for ep in range(1, s12.EPOCHS + 1):
        seqs = seq_fn(ep)
        assert len(seqs) == n
        model.train()
        perm = torch.randperm(n, generator=g).tolist()
        tot, cnt, t_ep = 0.0, 0, time.perf_counter()
        for s0 in range(0, len(perm), eff):
            batch = perm[s0:s0 + eff]
            opt.zero_grad(set_to_none=True)
            for m0 in range(0, len(batch), micro):
                mb = batch[m0:m0 + micro]
                ids, att = s12.collate([seqs[i] for i in mb], pad_id)
                with torch.autocast("cuda", dtype=torch.float16):
                    out = model(input_ids=ids.to(dev), attention_mask=att.to(dev), labels=yt[mb].to(dev))
                scaler.scale(out.loss * len(mb) / len(batch)).backward()
                tot += out.loss.item() * len(mb)
                cnt += len(mb)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), s12.CLIP)
            scaler.step(opt)
            scaler.update()
            sched.step()
        hist.append({"epoch": ep, "train_loss": tot / cnt, "epoch_seconds": round(time.perf_counter() - t_ep, 1)})
        log(f"    epoch {ep}: loss {tot / cnt:.4f}  ({hist[-1]['epoch_seconds']} s)")
    return model, hist


def mix_choice(seed: int, epoch: int, n: int) -> np.ndarray:
    """P6：True = 该样本本 epoch 取 Q(V0)，False = 取 MQ。随机数只由 seed 与 epoch 决定。"""
    return np.random.default_rng([seed, epoch]).random(n) < 0.5


def z_of(logits: np.ndarray) -> np.ndarray:
    return (logits[:, 1] - logits[:, 0]).astype(np.float64)


def sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-z))


# ------------------------------------------------------------------ 统计
def wins(a: np.ndarray, b: np.ndarray) -> dict:
    """b 对 a 的胜出条件：d̄ >= 0.002 且 d̄ > 2·校正 SE。a、b 为按折排列的 accuracy。"""
    d = np.asarray(b, float) - np.asarray(a, float)
    s = float(d.std(ddof=1))
    se_c = float(np.sqrt((1 / len(d) + NB) * s ** 2))
    dm = float(d.mean())
    return {"d_mean": dm, "d_std": s, "se_corr": se_c, "b_wins": bool(dm >= 0.002 and dm > 2 * se_c)}


def ece(p_fake, y, bins: int = 15) -> float:
    p_fake, y = np.asarray(p_fake, float), np.asarray(y)
    pred = (p_fake > 0.5).astype(int)
    conf = np.maximum(p_fake, 1 - p_fake)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def brier(p_fake, y) -> float:
    return float(np.mean((np.asarray(p_fake, float) - np.asarray(y)) ** 2))


def fit_temperature(z, y) -> float:
    from scipy.optimize import minimize_scalar
    z, y = np.asarray(z, float), np.asarray(y, float)

    def nll(t):
        s = z / t
        return float(np.mean(np.logaddexp(0, s) - y * s))     # -log sigmoid 的稳定形式
    return float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded", options={"xatol": 1e-6}).x)


DELTAS = np.round(np.arange(0, 0.4951, 0.005), 3)


def abstain_stats(p, y, delta):
    keep = np.abs(np.asarray(p) - 0.5) > delta
    cov = float(keep.mean())
    acc = float(((p[keep] > 0.5).astype(int) == y[keep]).mean()) if keep.any() else float("nan")
    return cov, acc, keep


def choose_delta(p, y, target=0.99, min_cov=0.80):
    """返回 (δ, 规则)：达到目标的最小 δ；达不到时取覆盖率 >= min_cov 中不拒判 accuracy 最高的 δ。"""
    p, y = np.asarray(p, float), np.asarray(y)
    for d in DELTAS:
        cov, acc, _ = abstain_stats(p, y, d)
        if acc >= target:
            return float(d), ("no abstention needed" if d == 0 else "smallest delta reaching target")
    best = max((d for d in DELTAS if abstain_stats(p, y, d)[0] >= min_cov), key=lambda d: abstain_stats(p, y, d)[1])
    return float(best), f"target not reachable; best accuracy with coverage >= {min_cov}"
