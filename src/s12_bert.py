# -*- coding: utf-8 -*-
"""Task 11 / E10：DistilBERT 最小微调（CUMCM 环境，Python 3.11）。超参数固定，不做任何选择。
--stage smoke                       : 开发集 cv_fold==0 为验证、其余训练，T1 seed 42；只用于检查代码
--stage run --variant T1 --seed 42  : 在整个开发集上训练，第 3 个 epoch 结束的权重评估测试集（每次运行一个变体 × 种子）
--stage report                      : 汇总 9 次运行，McNemar、错分交集、fig12（不读测试文本）
"""
import os
import sys
import json
import time
import random
import argparse
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["USE_HUB_KERNELS"] = "NO"      # 不从 Hub 下载 / 执行任何额外 kernel 代码
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import torch

import config
import common

MODEL = "distilbert-base-uncased"
VARIANTS = {"T1": ("V0", "head"), "T2": ("V4", "head"), "T3": ("V0", "head128+tail382")}
SEEDS = (42, 43, 44)
LR, WD, EPOCHS, WARMUP, CLIP = 2e-5, 0.01, 3, 0.10, 1.0
MICRO_BATCH, ACCUM = config.BERT_MICRO_BATCH, config.BERT_ACCUM          # 有效 batch 16
PART_DIR = config.OUT_DIR / "e10_parts"


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def encode(tok, df, variant):
    """先用 common.full_text 掩码（sep='. '），再 tokenize；截断后加 [CLS] [SEP]，总长 <= 512。"""
    mask_v, trunc = VARIANTS[variant] if variant in VARIANTS else (variant, "head")
    texts = common.full_text(df, mask_v, sep=". ").tolist()
    ids = tok(texts, add_special_tokens=False, truncation=False)["input_ids"]
    out = []
    for x in ids:
        if trunc == "head":
            x = x[:510]
        elif len(x) > 510:
            x = x[:128] + x[-382:]
        out.append([tok.cls_token_id] + list(x) + [tok.sep_token_id])
    assert max(len(x) for x in out) <= 512
    return out


def collate(seqs, pad_id):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        att[i, :len(s)] = 1
    return ids, att


def predict(model, seqs, pad_id, dev):
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(seqs), 32):
            ids, att = collate(seqs[i:i + 32], pad_id)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits
            probs.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu())
    return torch.cat(probs).numpy()


def train(seqs, y, seed, dev, pad_id):
    from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup
    set_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2, use_kernels=False).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    eff = MICRO_BATCH * ACCUM
    steps_per_epoch = int(np.ceil(len(seqs) / eff))
    total = steps_per_epoch * EPOCHS
    sched = get_linear_schedule_with_warmup(opt, int(round(WARMUP * total)), total)
    scaler = torch.amp.GradScaler("cuda")
    g = torch.Generator().manual_seed(seed)
    yt = torch.tensor(y, dtype=torch.long)
    hist = []
    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(seqs), generator=g).tolist()
        tot, n, t_ep = 0.0, 0, time.perf_counter()
        for s0 in range(0, len(perm), eff):
            batch = perm[s0:s0 + eff]
            opt.zero_grad(set_to_none=True)
            for m0 in range(0, len(batch), MICRO_BATCH):
                mb = batch[m0:m0 + MICRO_BATCH]
                ids, att = collate([seqs[i] for i in mb], pad_id)
                with torch.autocast("cuda", dtype=torch.float16):
                    out = model(input_ids=ids.to(dev), attention_mask=att.to(dev), labels=yt[mb].to(dev))
                scaler.scale(out.loss * len(mb) / len(batch)).backward()
                tot += out.loss.item() * len(mb)
                n += len(mb)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            scaler.step(opt)
            scaler.update()
            sched.step()
        hist.append({"epoch": ep, "train_loss": tot / n, "epoch_seconds": round(time.perf_counter() - t_ep, 1)})
        print(f"    epoch {ep}: loss {tot / n:.4f}  ({hist[-1]['epoch_seconds']} s)", flush=True)
    return model, hist


def run_record(name, variant, seed, test_variant, yte, prob, extra):
    pred = (prob > 0.5).astype(int)
    m = common.compute_metrics(yte, pred, prob)
    lo, hi = common.bootstrap_ci(yte, pred)
    return {"run": name, "variant": variant, "seed": seed, "test_variant": test_variant, **m,
            "acc_ci_low": lo, "acc_ci_high": hi, "n_errors": int((pred != yte).sum()), **extra}


def stage_smoke(tok, dev_t):
    t0 = time.perf_counter()
    dev = common.load_dev()
    tr, va = dev[dev.cv_fold != 0], dev[dev.cv_fold == 0]
    assert not set(tr.group_id) & set(va.group_id)
    s_tr, s_va = encode(tok, tr, "T1"), encode(tok, va, "T1")
    model, hist = train(s_tr, tr["y"].to_numpy(), 42, dev_t, tok.pad_token_id)
    prob = predict(model, s_va, tok.pad_token_id, dev_t)
    acc = float(((prob > 0.5).astype(int) == va["y"].to_numpy()).mean())
    sec = time.perf_counter() - t0
    res = pd.DataFrame([{"variant": "T1", "seed": 42, "train_rows": len(tr), "val_rows": len(va), "val_fold": 0,
                         "val_accuracy": acc, "seconds": round(sec, 1),
                         "epoch_seconds": ";".join(str(h["epoch_seconds"]) for h in hist),
                         "train_loss_by_epoch": ";".join(f"{h['train_loss']:.4f}" for h in hist),
                         "peak_mem_mib": round(torch.cuda.max_memory_allocated() / 2**20)}])
    common.save_table(res, "e10_smoke")
    common.record_runtime("s12_bert_smoke", sec)
    print(res.to_string(index=False))
    if acc < 0.85:
        print(f"STOP-CHECK TRIGGERED: smoke validation accuracy {acc:.4f} < 0.85")
        sys.exit(2)
    print(f"STOP-CHECK OK: smoke validation accuracy {acc:.4f}")


def stage_run(tok, dev_t, variant, seed, force):
    PART_DIR.mkdir(parents=True, exist_ok=True)
    part = PART_DIR / f"{variant}_s{seed}.csv"
    if part.exists() and not force:
        print(f"REFUSED: {part.name} already exists (test set already evaluated for this run). Use --force to rerun.")
        sys.exit(3)
    t0 = time.perf_counter()
    dev = common.load_dev()
    s_dev = encode(tok, dev, variant)
    model, hist = train(s_dev, dev["y"].to_numpy(), seed, dev_t, tok.pad_token_id)
    test = common.load_test(tag=f"E10 {variant} seed {seed}")
    yte = test["y"].to_numpy()
    recs, preds = [], []
    tests = [(VARIANTS[variant][0], variant)]
    if variant == "T1":
        tests.append(("V4", "V4"))            # 迁移评估：T1 的模型在 V4 测试文本上再评估一次
    for tv, enc_key in tests:
        prob = predict(model, encode(tok, test, enc_key), tok.pad_token_id, dev_t)
        extra = {"train_seconds": round(sum(h["epoch_seconds"] for h in hist), 1),
                 "final_train_loss": round(hist[-1]["train_loss"], 4)}
        recs.append(run_record(f"{variant}_s{seed}" + ("" if tv == VARIANTS[variant][0] else "_on_V4"),
                               variant, seed, tv, yte, prob, extra))
        preds.append(pd.DataFrame({"run": recs[-1]["run"], "variant": variant, "seed": seed, "test_variant": tv,
                                   "row_id": test["row_id"], "y_true": yte, "prob_fake": prob,
                                   "y_pred": (prob > 0.5).astype(int)}))
    res = pd.DataFrame(recs)
    pd.concat(preds).to_csv(PART_DIR / f"{variant}_s{seed}_pred.csv", index=False, encoding="utf-8")
    res.to_csv(part, index=False, encoding="utf-8")
    common.record_runtime(f"s12_bert_{variant}_s{seed}", time.perf_counter() - t0)
    print(res[["run", "test_variant", "accuracy", "acc_ci_low", "acc_ci_high", "f1_macro", "roc_auc", "n_errors"]]
          .round(4).to_string(index=False))
    if (res["accuracy"] >= 0.995).any():
        print("NOTE: test accuracy >= 0.995 -> re-checking splits.md5 and group intersections")
        common.verify_splits_md5()
        assert not set(dev.group_id) & set(test.group_id)


def stage_report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = pd.concat([common.read_csv(PART_DIR / f"{v}_s{s}.csv") for v in VARIANTS for s in SEEDS], ignore_index=True)
    preds = pd.concat([common.read_csv(PART_DIR / f"{v}_s{s}_pred.csv") for v in VARIANTS for s in SEEDS],
                      ignore_index=True)
    lr = common.read_csv(config.TABLE_DIR / "final_test_predictions.csv")
    lrf = lr[lr.name == "FINAL_LR"].set_index("row_id")
    mc = []
    for r in runs.itertuples():
        if r.seed == 42:
            p = preds[preds.run == r.run].set_index("row_id").loc[lrf.index]
            mc.append(common.mcnemar_p(lrf["y_true"].to_numpy(), lrf["y_pred"].to_numpy(), p["y_pred"].to_numpy()))
        else:
            mc.append(np.nan)
    runs["mcnemar_p_vs_FINAL_LR(seed42 only)"] = mc
    common.save_table(runs, "e10_runs")
    pr = preds.copy()
    common.save_table(pr, "final_test_bert_predictions")

    runs["setting"] = runs["variant"] + np.where(runs["test_variant"] == runs["variant"].map(lambda v: VARIANTS[v][0]),
                                                 "", "->V4 test")
    summ = runs.groupby("setting", sort=False).agg(
        n_seeds=("seed", "count"), accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
        f1_macro_mean=("f1_macro", "mean"), f1_macro_std=("f1_macro", "std"), roc_auc_mean=("roc_auc", "mean"),
        roc_auc_std=("roc_auc", "std"), n_errors_mean=("n_errors", "mean"),
        train_seconds_mean=("train_seconds", "mean")).reset_index()
    common.save_table(summ, "e10_summary")

    b = preds[preds.run == "T1_s42"].set_index("row_id").loc[lrf.index]
    be, le = b["y_pred"].to_numpy() != b["y_true"].to_numpy(), lrf["y_pred"].to_numpy() != lrf["y_true"].to_numpy()
    ov = pd.DataFrame([{"bert_run": "T1_s42", "lr_model": "FINAL_LR", "n_test": len(b), "bert_errors": int(be.sum()),
                        "lr_errors": int(le.sum()), "both_wrong": int((be & le).sum()), "bert_only_wrong": int((be & ~le).sum()),
                        "lr_only_wrong": int((~be & le).sum()), "both_right": int((~be & ~le).sum()),
                        "mcnemar_p": common.mcnemar_p(b["y_true"].to_numpy(), lrf["y_pred"].to_numpy(), b["y_pred"].to_numpy())}])
    common.save_table(ov, "e10_error_overlap")

    ft = common.read_csv(config.TABLE_DIR / "final_test.csv").set_index("name")
    cnn = common.read_csv(config.TABLE_DIR / "final_test_textcnn.csv")
    cnn_runs = cnn[cnn.seed.astype(str).isin(["42", "43", "44"])]["accuracy"].astype(float)
    bars = [("TF-IDF+LR\n(FINAL_LR)", ft.loc["FINAL_LR", "accuracy"], 0, "#4f81bd"),
            ("FINAL_LR\non V4 test", ft.loc["FINAL_LR_on_V4_test", "accuracy"], 0, "#9dc3e6"),
            ("LR trained\non V4", ft.loc["DESHORTCUT_LR_V4", "accuracy"], 0, "#9dc3e6"),
            ("TextCNN\n(3 seeds)", cnn_runs.mean(), cnn_runs.std(ddof=1), "#9bbb59")]
    for _, r in summ.iterrows():
        bars.append((f"DistilBERT\n{r['setting']}", r["accuracy_mean"], r["accuracy_std"],
                     "#c0504d" if "V4" not in r["setting"] and r["setting"] != "T2" else "#f4b183"))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(range(len(bars)), [b_[1] for b_ in bars], yerr=[b_[2] for b_ in bars], color=[b_[3] for b_ in bars], capsize=3)
    for i, b_ in enumerate(bars):
        ax.text(i, b_[1] + 0.004, f"{b_[1]:.3f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels([b_[0] for b_ in bars], fontsize=7.5)
    ax.set_ylim(max(0.5, min(b_[1] for b_ in bars) - 0.08), 1.0)
    ax.set_ylabel("test accuracy (mean ± std over seeds)")
    ax.set_title("E10 DistilBERT vs TF-IDF + LR and TextCNN on the held-out test set (V4 = shortcut-masked text)", fontsize=9)
    common.save_fig(fig, "fig12_bert_vs_lr")
    print(runs[["run", "test_variant", "accuracy", "acc_ci_low", "acc_ci_high", "n_errors",
                "mcnemar_p_vs_FINAL_LR(seed42 only)"]].round(4).to_string(index=False))
    print(summ.round(4).to_string(index=False))
    print(ov.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["smoke", "run", "report"], required=True)
    ap.add_argument("--variant", choices=list(VARIANTS))
    ap.add_argument("--seed", type=int, choices=list(SEEDS))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    common.verify_splits_md5()
    if args.stage == "report":
        return stage_report()
    from transformers import AutoTokenizer
    assert torch.cuda.is_available(), "E10 requires CUDA"
    dev_t = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(MODEL)
    if args.stage == "smoke":
        return stage_smoke(tok, dev_t)
    assert args.variant and args.seed is not None, "--variant and --seed are required for --stage run"
    stage_run(tok, dev_t, args.variant, args.seed, args.force)


if __name__ == "__main__":
    main()
