# -*- coding: utf-8 -*-
"""事后分析 P12（D14）：TextCNN 训练到 60 个 epoch，只跑 5 折 CV（task_adapter_pp，Python 3.9）。不读测试集。
其余与 E9 完全相同（复用 s11 的函数）。规则见 s18_posthoc3.py 开头：E* = 均值最高的 epoch；走平点 = 第一个均值 >= max − 0.002
的 epoch；E* 处与 FINAL_LR（e5 L2|C=10）逐折配对比较（原 SE 与校正 SE）；前 20 个 epoch 必须与 P5 逐折一致。
  --folds 0,1,2   分批运行，结果缓存到 outputs/p12_parts/
  --assemble      汇总 p12_ 表与 fig15
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import config
import common

PART = config.OUT_DIR / "p12_parts"
MAX_EPOCHS = 60


def run_folds(folds):
    import torch
    import s11_textcnn as s11
    common.verify_splits_md5()
    dev_t = torch.device("cuda")
    dev = common.load_dev()
    y = dev["y"].to_numpy()
    toks = s11.tokenize(dev)
    PART.mkdir(parents=True, exist_ok=True)
    for k, tr, va in common.iter_folds(dev):
        if k not in folds or (PART / f"fold{k}.csv").exists():
            continue
        t0 = time.perf_counter()
        vocab = s11.build_vocab([toks[i] for i in tr])
        Xtr = s11.encode([toks[i] for i in tr], vocab, 1000)
        Xva = s11.encode([toks[i] for i in va], vocab, 1000)
        _, hist = s11.train(Xtr, y[tr], len(vocab) + 2, MAX_EPOCHS, config.SEED, dev_t, Xva, y[va])
        pd.DataFrame([{"fold": k, "vocab_size": len(vocab) + 2, **h} for h in hist]).to_csv(PART / f"fold{k}.csv", index=False)
        common.record_runtime(f"s20_textcnn_converge[fold{k}]", time.perf_counter() - t0)
        print(f"  fold {k}: max {max(h['val_accuracy'] for h in hist):.4f} ({time.perf_counter() - t0:.0f}s)", flush=True)


def assemble():
    ep = pd.concat([pd.read_csv(PART / f"fold{k}.csv") for k in range(config.N_FOLDS)], ignore_index=True)
    p5 = common.read_csv(config.TABLE_DIR / "p5_textcnn_epochs.csv")
    m = ep.merge(p5, on=["fold", "epoch"], suffixes=("", "_p5"))
    assert len(m) == 100 and (m["val_accuracy"] - m["val_accuracy_p5"]).abs().max() < 1e-12, "first 20 epochs differ from P5"
    common.save_table(ep, "p12_textcnn_epochs")
    s = ep.groupby("epoch").agg(val_accuracy_mean=("val_accuracy", "mean"), val_accuracy_std=("val_accuracy", "std"),
                                train_loss_mean=("train_loss", "mean")).reset_index()
    mx = s["val_accuracy_mean"].max()
    e_star = int(s.loc[s["val_accuracy_mean"].idxmax(), "epoch"])
    plateau = int(s.loc[s["val_accuracy_mean"] >= mx - 0.002, "epoch"].min())
    e5 = common.read_csv(config.TABLE_DIR / "e5_path_folds.csv")
    lr = e5[e5.config == "L2|C=10"].sort_values("fold")["accuracy"].to_numpy()
    cnn = ep[ep.epoch == e_star].sort_values("fold")["val_accuracy"].to_numpy()
    d = cnn - lr
    ns = common.load_dev()["cv_fold"].value_counts().sort_index()
    r = float(np.mean([ns[k] / (ns.sum() - ns[k]) for k in ns.index]))
    sd = d.std(ddof=1)
    se, se_c = sd / np.sqrt(config.N_FOLDS), np.sqrt((1 / config.N_FOLDS + r) * sd ** 2)
    s["E_star"] = e_star
    s["plateau_epoch"] = plateau
    s["max_abs_diff_vs_p5_first20"] = float((m["val_accuracy"] - m["val_accuracy_p5"]).abs().max())
    s["d_vs_FINAL_LR_at_E_star"] = round(float(d.mean()), 5)
    s["se"], s["se_corr"] = round(float(se), 5), round(float(se_c), 5)
    s["textcnn_wins"] = bool(d.mean() >= 0.002 and d.mean() > 2 * se)
    s["textcnn_wins_corr"] = bool(d.mean() >= 0.002 and d.mean() > 2 * se_c)
    s["lr_wins"] = bool(-d.mean() >= 0.002 and -d.mean() > 2 * se)
    s["lr_wins_corr"] = bool(-d.mean() >= 0.002 and -d.mean() > 2 * se_c)
    common.save_table(s, "p12_summary")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.plot(s["epoch"], s["val_accuracy_mean"], color="#9bbb59", marker="o", ms=3, label="TextCNN validation accuracy (mean)")
    ax.fill_between(s["epoch"], s["val_accuracy_mean"] - s["val_accuracy_std"], s["val_accuracy_mean"] + s["val_accuracy_std"],
                    color="#9bbb59", alpha=0.25, label="±1 SD over 5 folds")
    ax.axhline(lr.mean(), color="#4f81bd", ls="--", lw=1.2, label=f"TF-IDF + LR (FINAL) CV = {lr.mean():.3f}")
    ax.axvline(8, color="grey", ls=":", lw=1, label="E9 budget (8 epochs)")
    ax.axvline(e_star, color="#9bbb59", ls="--", lw=1, label=f"E* = {e_star}")
    ax.axvline(plateau, color="black", ls=":", lw=1, label=f"plateau (within 0.002 of max) = {plateau}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("5-fold CV accuracy")
    ax.set_ylim(0.8, 0.97)
    ax.set_title("TextCNN trained up to 60 epochs (CV only)", fontsize=9)
    ax.legend(fontsize=7.5, loc="lower right")
    common.save_fig(fig, "fig15_textcnn_60_epochs")
    print(s[s.epoch.isin([8, 20, 30, 40, 50, 60, e_star, plateau])].round(4).to_string(index=False))
    print(f"E*={e_star} max={mx:.4f} plateau={plateau}; d vs LR={d.mean():.4f} se={se:.4f} se_corr={se_c:.4f}")


if __name__ == "__main__":
    if "--assemble" in sys.argv:
        assemble()
    else:
        run_folds([int(x) for x in sys.argv[sys.argv.index("--folds") + 1].split(",")])
