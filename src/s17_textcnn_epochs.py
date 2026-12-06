# -*- coding: utf-8 -*-
"""事后分析 P5（D13）：TextCNN 的 epoch 上限。只跑 5 折 CV，最大 epoch 改为 20，其余与 E9 完全相同
（复用 s11_textcnn 的分词、词表、编码与训练函数）；输出 p5_ 表，不覆盖 e9_ 文件，不读测试集。
task_adapter_pp 环境（Python 3.9）。"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import torch

import config
import common
import s11_textcnn as s11

MAX_EPOCHS = 20


def main():
    t0 = time.perf_counter()
    common.verify_splits_md5()
    dev_t = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev_t.type == "cuda", "E9 ran on CUDA with max_len 1000; P5 must match"
    max_len = 1000
    dev = common.load_dev()
    y = dev["y"].to_numpy()
    toks = s11.tokenize(dev)
    rows = []
    for k, tr, va in common.iter_folds(dev):
        vocab = s11.build_vocab([toks[i] for i in tr])
        Xtr = s11.encode([toks[i] for i in tr], vocab, max_len)
        Xva = s11.encode([toks[i] for i in va], vocab, max_len)
        _, hist = s11.train(Xtr, y[tr], len(vocab) + 2, MAX_EPOCHS, config.SEED, dev_t, Xva, y[va])
        for h in hist:
            rows.append({"fold": k, "vocab_size": len(vocab) + 2, **h})
        print(f"  fold {k}: " + " ".join(f"{h['val_accuracy']:.3f}" for h in hist), flush=True)
    ep = pd.DataFrame(rows)
    common.save_table(ep, "p5_textcnn_epochs")
    s = ep.groupby("epoch").agg(val_accuracy_mean=("val_accuracy", "mean"), val_accuracy_std=("val_accuracy", "std"),
                                train_loss_mean=("train_loss", "mean")).reset_index()
    e_star = int(s.loc[s["val_accuracy_mean"].idxmax(), "epoch"])
    s["E_star"] = e_star
    # 与 E9 前 8 个 epoch 的一致性（同种子同数据，GPU 上应完全复现或仅有极小差异）
    e9 = common.read_csv(config.TABLE_DIR / "e9_cv_epochs.csv")
    m = ep.merge(e9, on=["fold", "epoch"], suffixes=("", "_e9"))
    s["max_abs_diff_vs_e9_first8"] = float((m["val_accuracy"] - m["val_accuracy_e9"]).abs().max())
    common.save_table(s, "p5_summary")
    common.record_runtime("s17_textcnn_epochs", time.perf_counter() - t0)
    print(s.round(4).to_string(index=False))
    print(f"E* (20-epoch budget) = {e_star}")


if __name__ == "__main__":
    main()
