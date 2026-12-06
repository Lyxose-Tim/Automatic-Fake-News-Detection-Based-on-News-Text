# -*- coding: utf-8 -*-
"""Task 10 / E9：从零训练 TextCNN（task_adapter_pp 环境，Python 3.9 / torch 2.0.1）。
--stage cv    : 5 折 × 8 epoch，选 E*
--stage final : 用 E* 在整个开发集上训练，seed 42/43/44，测试集各评估一次（结果已存在时拒绝，除非 --force）
"""
import sys
import re
import time
import random
import argparse
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import config
import common

TOK = re.compile(r"[a-z0-9']+")
MAX_VOCAB, MIN_COUNT, BATCH, MAX_EPOCHS, LR, WD = 30000, 2, 64, 8, 1e-3, 1e-4
PAD, UNK = 0, 1


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def tokenize(df):
    return [TOK.findall((t + " " + x).lower()) for t, x in zip(df["title"], df["text"])]


def build_vocab(token_lists):
    c = Counter()
    for toks in token_lists:
        c.update(toks)
    words = [w for w, n in sorted(c.items(), key=lambda kv: (-kv[1], kv[0])) if n >= MIN_COUNT][:MAX_VOCAB]
    return {w: i + 2 for i, w in enumerate(words)}


def encode(token_lists, vocab, max_len):
    X = np.zeros((len(token_lists), max_len), dtype=np.int64)
    for i, toks in enumerate(token_lists):
        ids = [vocab.get(w, UNK) for w in toks[:max_len]]
        X[i, :len(ids)] = ids
    return torch.from_numpy(X)


class TextCNN(nn.Module):
    def __init__(self, vocab_size, emb=128, kernels=(3, 4, 5), channels=100, p=0.5):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=PAD)
        self.convs = nn.ModuleList([nn.Conv1d(emb, channels, k) for k in kernels])
        self.drop = nn.Dropout(p)
        self.fc = nn.Linear(channels * len(kernels), 1)

    def forward(self, x):
        e = self.emb(x).transpose(1, 2)
        h = torch.cat([F.relu(c(e)).max(dim=2).values for c in self.convs], dim=1)
        return self.fc(self.drop(h)).squeeze(1)


def predict(model, X, dev):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 256):
            out.append(torch.sigmoid(model(X[i:i + 256].to(dev))).cpu())
    return torch.cat(out).numpy()


def train(Xtr, ytr, vocab_size, epochs, seed, dev, Xva=None, yva=None):
    set_seed(seed)
    model = TextCNN(vocab_size).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    lossf = nn.BCEWithLogitsLoss()
    g = torch.Generator().manual_seed(seed)
    ytr_t = torch.tensor(ytr, dtype=torch.float32)
    hist = []
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)
        tot, n = 0.0, 0
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()
            loss = lossf(model(Xtr[b].to(dev)), ytr_t[b].to(dev))
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
            n += len(b)
        rec = {"epoch": ep, "train_loss": tot / n}
        if Xva is not None:
            p = predict(model, Xva, dev)
            rec["val_accuracy"] = float(((p > 0.5).astype(int) == yva).mean())
        hist.append(rec)
    return model, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["cv", "final"], required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    t0 = time.perf_counter()
    common.verify_splits_md5()
    dev_t = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    max_len = 1000 if dev_t.type == "cuda" else 500
    if dev_t.type != "cuda":
        print("WARNING: CUDA unavailable -> CPU with max_len 500 (record in deviation log)")
    dev = common.load_dev()
    y = dev["y"].to_numpy()
    toks = tokenize(dev)

    if args.stage == "cv":
        rows = []
        for k, tr, va in common.iter_folds(dev):
            vocab = build_vocab([toks[i] for i in tr])
            Xtr = encode([toks[i] for i in tr], vocab, max_len)
            Xva = encode([toks[i] for i in va], vocab, max_len)
            _, hist = train(Xtr, y[tr], len(vocab) + 2, MAX_EPOCHS, config.SEED, dev_t, Xva, y[va])
            for h in hist:
                rows.append({"fold": k, "vocab_size": len(vocab) + 2, **h})
            print(f"  fold {k}: " + " ".join(f"{h['val_accuracy']:.3f}" for h in hist), flush=True)
        ep = pd.DataFrame(rows)
        common.save_table(ep, "e9_cv_epochs")
        s = ep.groupby("epoch").agg(val_accuracy_mean=("val_accuracy", "mean"), val_accuracy_std=("val_accuracy", "std"),
                                    train_loss_mean=("train_loss", "mean")).reset_index()
        e_star = int(s.loc[s["val_accuracy_mean"].idxmax(), "epoch"])
        s["E_star"] = e_star
        s["device"] = dev_t.type
        s["max_len"] = max_len
        common.save_table(s, "e9_summary")
        common.record_runtime("s11_textcnn_cv", time.perf_counter() - t0)
        print(s.round(4).to_string(index=False))
        print(f"E* = {e_star}")
        return

    out_path = config.TABLE_DIR / "final_test_textcnn.csv"
    if out_path.exists() and not args.force:
        print(f"REFUSED: {out_path.name} already exists. Use --force to rerun.")
        sys.exit(3)
    s = common.read_csv(config.TABLE_DIR / "e9_summary.csv")
    e_star = int(s["E_star"].iloc[0])
    test = common.load_test(tag=f"E9 TextCNN final (E*={e_star}, seeds 42/43/44)")
    vocab = build_vocab(toks)
    Xdev = encode(toks, vocab, max_len)
    Xte = encode(tokenize(test), vocab, max_len)
    yte = test["y"].to_numpy()
    rows, long = [], []
    for seed in (42, 43, 44):
        model, hist = train(Xdev, y, len(vocab) + 2, e_star, seed, dev_t)
        p = predict(model, Xte, dev_t)
        pred = (p > 0.5).astype(int)
        m = common.compute_metrics(yte, pred, p)
        lo, hi = common.bootstrap_ci(yte, pred)
        rows.append({"model": "TextCNN", "seed": seed, "epochs": e_star, **m, "acc_ci_low": lo, "acc_ci_high": hi,
                     "n_errors": int((pred != yte).sum()), "final_train_loss": hist[-1]["train_loss"]})
        long.append(pd.DataFrame({"seed": seed, "row_id": test["row_id"], "y_true": yte, "y_pred": pred, "prob_fake": p}))
        print(f"  seed {seed}: test acc {m['accuracy']:.4f}", flush=True)
    res = pd.DataFrame(rows)
    agg = {"model": "TextCNN", "seed": "mean", "epochs": e_star}
    agg_sd = {"model": "TextCNN", "seed": "std", "epochs": e_star}
    for c in common.METRICS + ["n_errors"]:
        agg[c] = res[c].mean()
        agg_sd[c] = res[c].std(ddof=1)
    res = pd.concat([res, pd.DataFrame([agg, agg_sd])], ignore_index=True)
    common.save_table(res, "final_test_textcnn")
    common.save_table(pd.concat(long, ignore_index=True), "final_test_textcnn_predictions")
    rng = res.loc[res.seed.isin([42, 43, 44]), "accuracy"]
    print(res.round(4).to_string(index=False))
    print(f"accuracy range across seeds: {rng.max() - rng.min():.4f} (criterion <= 0.03)")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = common.read_csv(config.TABLE_DIR / "e9_cv_epochs.csv")
    fig, a1 = plt.subplots(figsize=(6, 3.8))
    for k, d in ep.groupby("fold"):
        a1.plot(d["epoch"], d["val_accuracy"], color="C0", alpha=0.35, lw=1)
    a1.errorbar(s["epoch"], s["val_accuracy_mean"], yerr=s["val_accuracy_std"], color="C0", marker="o", capsize=2,
                label="validation accuracy (mean ± std)")
    a1.axvline(e_star, color="grey", ls="--", lw=1, label=f"E* = {e_star}")
    a1.set_xlabel("epoch"); a1.set_ylabel("validation accuracy")
    b1 = a1.twinx()
    b1.plot(s["epoch"], s["train_loss_mean"], color="C3", marker="s", label="train loss (mean)")
    b1.set_ylabel("train loss", color="C3")
    a1.legend(loc="lower center", fontsize=8)
    a1.set_title("E9 TextCNN 5-fold CV curves")
    common.save_fig(fig, "fig11_textcnn_curve")
    common.record_runtime("s11_textcnn_final", time.perf_counter() - t0)


if __name__ == "__main__":
    main()
