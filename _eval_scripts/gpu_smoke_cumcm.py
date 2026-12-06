# -*- coding: utf-8 -*-
"""阶段 1 GPU 冒烟测试：DistilBERT，16 条清洗后样本，长度 512，fp16 autocast，20 步前向 + 反向 + 优化器。
不评估任何指标，只测显存和耗时。用法: <CUMCM python> -I gpu_smoke_cumcm.py <data_dir> <out_txt>
"""
import os, sys, re, time, math, json
os.environ["USE_HUB_KERNELS"] = "NO"      # 不从 Hub 下载 / 执行任何额外 kernel 代码
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

data_dir, out_txt = sys.argv[1], sys.argv[2]
df = pd.read_csv(data_dir + "/news.csv", keep_default_na=False)
norm = lambda s: re.sub(r"\s+", " ", s.lower()).strip()
df["text_norm"] = df["text"].map(norm)
df = df[df["text_norm"].str.len() > 0]
df = df[~df["text_norm"].duplicated(keep="first")].reset_index(drop=True)
assert len(df) == 6058
torch.manual_seed(42)
dev = torch.device("cuda")
tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")


def trial(batch, accum, steps=20):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2,
                                                               use_kernels=False).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")
    sub = df.sample(16, random_state=42)
    enc = tok((sub["title"] + ". " + sub["text"]).tolist(), truncation=True, max_length=512,
              padding="max_length", return_tensors="pt")
    y = torch.tensor((sub["label"] == "FAKE").astype(int).to_numpy(), dtype=torch.long)
    model.train()
    times = []
    for s in range(steps):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        for a in range(accum):
            sl = slice(a * batch, (a + 1) * batch)
            with torch.autocast("cuda", dtype=torch.float16):
                outp = model(input_ids=enc["input_ids"][sl].to(dev), attention_mask=enc["attention_mask"][sl].to(dev),
                             labels=y[sl].to(dev))
            scaler.scale(outp.loss / accum).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        torch.cuda.synchronize(); times.append(time.perf_counter() - t0)
    peak = torch.cuda.max_memory_allocated() / 2**20
    reserved = torch.cuda.max_memory_reserved() / 2**20
    del model, opt
    return times, peak, reserved


lines = []
cfg = None
for batch, accum in ((16, 1), (8, 2)):
    try:
        times, peak, reserved = trial(batch, accum)
        cfg = (batch, accum, times, peak, reserved)
        break
    except torch.cuda.OutOfMemoryError as e:
        lines.append(f"batch {batch} x accum {accum}: OOM ({str(e)[:120]})")
        torch.cuda.empty_cache()
batch, accum, times, peak, reserved = cfg
steady = float(np.median(times[3:]))
n_dev = 4846
steps_epoch = math.ceil(n_dev / 16)
est_train = steady * steps_epoch * 3
lines += [
    f"device: {torch.cuda.get_device_name(0)}  total mem {torch.cuda.get_device_properties(0).total_memory / 2**20:.0f} MiB",
    f"config used: per-step micro-batch {batch} x grad accum {accum} = effective batch 16, max_length 512, fp16 autocast + GradScaler, AdamW, clip 1.0",
    f"step times (s): first {times[0]:.3f}; median of steps 4-20 {steady:.3f}; mean of steps 4-20 {np.mean(times[3:]):.3f}",
    f"peak memory allocated {peak:.0f} MiB; peak reserved {reserved:.0f} MiB",
    f"estimate: ~{n_dev} rows -> {steps_epoch} optimizer steps/epoch x 3 epochs = {steps_epoch * 3} steps",
    f"estimate one full training run: {est_train / 60:.1f} min (training only; excludes eval and model load)",
    f"estimate 9 runs (3 variants x 3 seeds) + 1 smoke validation run (~3877 train rows): "
    f"{(9 * est_train + est_train * 3877 / n_dev) / 60:.0f} min",
]
with open(out_txt, "a", encoding="utf-8") as f:
    f.write("\n== GPU smoke test (DistilBERT)\n" + "\n".join(lines) + "\n")
print("\n".join(lines))
