# -*- coding: utf-8 -*-
"""阶段 1 第 4 步：下载 distilbert-base-uncased（tokenizer + safetensors 权重）到默认 HF 缓存，网络抖动时重试。
用法: <CUMCM python> -I download_distilbert.py"""
import os, time
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
from huggingface_hub import snapshot_download

FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt", "model.safetensors"]
for attempt in range(1, 11):
    try:
        t = time.time()
        p = snapshot_download("distilbert-base-uncased", allow_patterns=FILES)
        print("path", p)
        print("seconds", round(time.time() - t, 1), "attempt", attempt)
        for f in sorted(os.listdir(p)):
            print(f, os.path.getsize(os.path.join(p, f)))
        break
    except Exception as e:
        print(f"attempt {attempt} failed: {type(e).__name__}: {str(e)[:160]}", flush=True)
        time.sleep(5)
else:
    raise SystemExit("download failed after 10 attempts")
