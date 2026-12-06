# -*- coding: utf-8 -*-
"""F2 训练交付模型（整个开发集，不调用 load_test()）。配方见 outputs/final/final_plan.md；F1 选中 C1。
  --job std --seed S      STD = C1（V0，头 128 + 尾 382，超参数同 E10），CUMCM
  --job robust --seed S   ROBUST = T4（V4，头 128 + 尾 382），CUMCM
  --job lr_base           base 环境：训练 FINAL_LR 配方，保存开发集决策值作为参照
  --job lr                CUMCM 环境：训练并 joblib 保存 FINAL_LR，与 base 参照和 e8_top_coefs 核对
"""
import sys
import time
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import config
import common
import final_lib as fl

PART = fl.FINAL_DIR / "f2_parts"
RECIPES = {"std": ("C1", "V0"), "robust": ("ROBUST", "V4")}


def job_bert(kind, seed):
    import torch
    import s12_bert as s12
    out = fl.MODEL_DIR / f"{kind}_s{seed}"
    if (out / "model.safetensors").exists():
        print(out.name, "exists; skipped")
        return
    t0 = time.perf_counter()
    common.verify_splits_md5()
    recipe, variant = RECIPES[kind]
    tok = fl.tokenizer()
    dev = common.load_dev()
    seqs = fl.encode_ht(tok, dev, variant)
    model, hist = s12.train(seqs, dev["y"].to_numpy(), seed, torch.device("cuda"), tok.pad_token_id)
    plan_sha = (config.LOG_DIR / "final_plan.sha256").read_text(encoding="utf-8").split()[0]
    meta = {"name": f"{kind}_s{seed}", "recipe": recipe, "train_text": variant, "truncation": fl.HT, "seed": seed,
            "base_model": "distilbert-base-uncased", "train_rows": len(dev), "epochs": 3, "lr": 2e-5, "batch": 16,
            "train_loss_by_epoch": [round(h["train_loss"], 4) for h in hist],
            "splits_md5": (config.DATA_DIR / "splits.md5").read_text(encoding="utf-8").strip(), "final_plan_sha256": plan_sha}
    fl.save_bert(model, tok, out, meta)
    fl.frun(f"s23_f2[{kind}_s{seed}]", time.perf_counter() - t0)
    print(f"{kind} seed {seed}: saved {out}  losses {meta['train_loss_by_epoch']}  ({time.perf_counter() - t0:.0f}s)")


def fingerprint(b, dev, tag):
    """诊断用：向量化结果与系数的指纹（定位跨环境差异来自 TF-IDF 还是 liblinear）。"""
    X = b["vectorizer"].transform(fl.lr_texts(b, dev))
    pd.DataFrame({"row_id": dev["row_id"], "decision": fl.lr_decision(b, dev),
                  "x_sum": np.asarray(X.sum(axis=1)).ravel(), "x_nnz": np.diff(X.indptr)}).to_csv(PART / f"lr_{tag}_decision.csv", index=False)
    pd.DataFrame({"feature": b["vectorizer"].get_feature_names_out(), "coef": b["clf"].coef_.ravel()}).to_csv(
        PART / f"lr_{tag}_coef.csv", index=False)
    with open(PART / f"lr_{tag}_intercept.txt", "w") as f:
        f.write(repr(float(b["clf"].intercept_[0])) + " n_iter=" + repr(b["clf"].n_iter_.tolist()))


def job_lr_base():
    dev = common.load_dev()
    b = fl.train_lr(dev)
    PART.mkdir(parents=True, exist_ok=True)
    fingerprint(b, dev, "base")
    print("base reference saved")


def job_lr_diag():
    """在 CUMCM 中重训并与 base 指纹逐项比较（不保存模型）。"""
    dev = common.load_dev()
    b = fl.train_lr(dev)
    fingerprint(b, dev, "cumcm")
    a, c = (common.read_csv(PART / f"lr_{t}_decision.csv") for t in ("base", "cumcm"))
    ca, cc = (common.read_csv(PART / f"lr_{t}_coef.csv") for t in ("base", "cumcm"))
    print("same feature names:", (ca["feature"] == cc["feature"]).all())
    print("max |x_sum diff|:", float((a.x_sum - c.x_sum).abs().max()), " nnz identical:", bool((a.x_nnz == c.x_nnz).all()))
    print("max |coef diff|:", float((ca.coef - cc.coef).abs().max()), " max |coef|:", float(ca.coef.abs().max()))
    print("max |decision diff|:", float((a.decision - c.decision).abs().max()), " min |decision|:", float(a.decision.abs().min()))
    print("label agreement on dev:", float(((a.decision > 0) == (c.decision > 0)).mean()))
    for t in ("base", "cumcm"):
        print(t, "intercept / n_iter:", (PART / f"lr_{t}_intercept.txt").read_text())


def job_lr():
    import joblib
    import sklearn
    dev = common.load_dev()
    b = fl.train_lr(dev)
    dec = fl.lr_decision(b, dev)
    ref = common.read_csv(PART / "lr_base_decision.csv").set_index("row_id").loc[dev["row_id"], "decision"].to_numpy(float)
    # 见 D15：预注册阈值 1e-6 未达到时如实记录（不中断），但要求开发集预测标签 100% 一致、差异 < 1e-4
    d1 = float(np.abs(dec - ref).max())
    names, coef = b["vectorizer"].get_feature_names_out(), b["clf"].coef_.ravel()
    e8 = common.read_csv(config.TABLE_DIR / "e8_top_coefs.csv")
    idx = {n: i for i, n in enumerate(names)}
    d2 = float(max(abs(coef[idx[f]] - c) for f, c in zip(e8["feature"], e8["coef"].astype(float))))
    agree = float(((dec > 0) == (ref > 0)).mean())
    assert d1 < 1e-4 and agree == 1.0, f"CUMCM LR differs from base: max diff {d1}, label agreement {agree}"
    assert d2 < 1e-6, f"e8_top_coefs mismatch {d2}"
    b["meta"] = {"name": "lr_final", "recipe": "FINAL_LR (F_best char_wb(3,5), max_features 20000, body only; L2 LR C=10)",
                 "sklearn": sklearn.__version__, "train_rows": len(dev)}
    fl.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(b, fl.MODEL_DIR / "lr_final.joblib")
    chk = pd.DataFrame([{"check": "max |decision(CUMCM) - decision(base)| on dev (preregistered threshold)", "value": d1,
                         "threshold": 1e-6, "pass": d1 < 1e-6},
                        {"check": "dev label agreement CUMCM vs base (fallback, see D15)", "value": agree, "threshold": 1.0,
                         "pass": agree == 1.0},
                        {"check": "min |decision| on dev (base)", "value": float(np.abs(ref).min()), "threshold": None, "pass": None},
                        {"check": "max |coef - e8_top_coefs| over 60 features", "value": d2, "threshold": 1e-6, "pass": d2 < 1e-6}])
    fl.fsave(chk, "f2_lr_checks")
    print(chk.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=["std", "robust", "lr_base", "lr", "lr_diag"])
    ap.add_argument("--seed", type=int, choices=[42, 43, 44])
    a = ap.parse_args()
    PART.mkdir(parents=True, exist_ok=True)
    if a.job in ("std", "robust"):
        job_bert(a.job, a.seed)
    else:
        {"lr_base": job_lr_base, "lr": job_lr, "lr_diag": job_lr_diag}[a.job]()
