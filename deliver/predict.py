# -*- coding: utf-8 -*-
"""真假新闻识别：命令行与 Python 接口（CUMCM 环境）。

用法（在 fake_news 目录下）：
  python -I deliver/predict.py --title "..." --text "..."                          # 默认 detector 模式
  python -I deliver/predict.py --mode robust --csv input.csv --out output.csv      # input.csv 需含 title、text 列
  --mode detector | std | robust | lr      （默认 detector）
  --device auto | cpu | cuda               （默认 auto：有 GPU 用 GPU）

模式：
  detector 识别模型（O 阶段）：O1 选出的抗捷径方案 + O2 选出的骨干，推理预处理、温度 T 与拒判 δ 读自模型的 meta.json；
           输出 FAKE / REAL / UNCERTAIN（校准后 P(FAKE) 落在 [0.5 − δ, 0.5 + δ] 时为 UNCERTAIN）与校准后的 P(FAKE)（种子 42）
  std    v2 交付模型：DistilBERT，原文，头 128 + 尾 382 token（F1 选出的 C1，种子 42）；用于对照（引号示例）
  robust 稳健模型：先做 V4 去捷径处理（来源名 / 网页痕迹 / 时间词 / 弯引号统一为直引号），再同样截断（种子 42）
  lr     FINAL_LR：字符 n-gram TF-IDF + L2 逻辑回归（预注册主线模型，CUMCM 环境重训）
预处理全部调用 src/common.py、src/s15_bert_cv.py、src/final_lib.py，与训练时完全一致。
注意：std 模式对引号风格敏感（见 model_card.md）。
"""
from __future__ import annotations

import os
import sys
import json
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["USE_HUB_KERNELS"] = "NO"
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import numpy as np
import pandas as pd

import final_lib as fl

MODELS = {"std": ("std_s42", "C1"), "robust": ("robust_s42", "ROBUST")}
MODES = ("detector", "std", "robust", "lr")
DETECTOR = "detector_s42"


class Predictor:
    def __init__(self, mode: str = "detector", device: str = "auto"):
        import torch
        assert mode in MODES, mode
        self.mode = mode
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.delta = None
        if mode == "detector":
            import opt_lib as ol
            self.ol = ol
            self.model, self.tok, meta = fl.load_bert(ol.MODEL_DIR / DETECTOR, self.device)
            self.pre = None if meta["inference_preprocessing"] == "none" else meta["inference_preprocessing"]
            self.T, self.delta = float(meta["temperature"]), float(meta["abstain_delta"])
            self.meta = meta
            self.version = f"detector:{DETECTOR}:{meta['weights_sha256'][:12]}"
        elif mode == "lr":
            import joblib
            path = fl.MODEL_DIR / "lr_final.joblib"
            self.bundle = joblib.load(path)
            self.version = f"lr:lr_final:{fl.sha256_file(path)[:12]}"
        else:
            name, self.recipe = MODELS[mode]
            self.model, self.tok, meta = fl.load_bert(fl.MODEL_DIR / name, self.device)
            self.version = f"{mode}:{name}:{meta['weights_sha256'][:12]}"

    def p_fake(self, df: pd.DataFrame) -> np.ndarray:
        """P(FAKE)；detector 模式返回温度校准后的概率。"""
        df = df[["title", "text"]].fillna("").astype(str).reset_index(drop=True)
        if self.mode == "lr":
            return fl.lr_prob(self.bundle, df)
        if self.mode == "detector":
            ol = self.ol
            x = ol.encode(self.tok, ol.input_df(df, "V0", self.pre))
            return ol.sigmoid(ol.z_of(fl.predict_logits(self.model, x, self.tok.pad_token_id, self.device)) / self.T)
        return fl.bert_prob(self.model, self.tok, df, self.recipe, self.device)

    def labels(self, p: np.ndarray) -> np.ndarray:
        lab = np.where(p > 0.5, "FAKE", "REAL")
        if self.delta is not None:
            lab = np.where(np.abs(p - 0.5) <= self.delta, "UNCERTAIN", lab)
        return lab

    def predict_df(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.p_fake(df)
        return pd.DataFrame({"label": self.labels(p), "p_fake": np.round(p, 6),
                             "mode": self.mode, "model_version": self.version, "device": self.device.type})


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fake-news classifier (detector / std / robust / lr)")
    ap.add_argument("--mode", default="detector", choices=list(MODES))
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--title")
    ap.add_argument("--text")
    ap.add_argument("--csv")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    pr = Predictor(a.mode, a.device)
    if a.csv:
        df = pd.read_csv(a.csv, keep_default_na=False)
        assert {"title", "text"} <= set(df.columns), "CSV must contain title and text columns"
        pred = pr.predict_df(df)
        lab = "label"
        if "label" in df.columns:      # 输入已有真值列 label 时，预测列改名 pred_label，避免同名两列
            pred = pred.rename(columns={"label": "pred_label"})
            lab = "pred_label"
        res = pd.concat([df.reset_index(drop=True), pred], axis=1)
        if a.out:
            res.to_csv(a.out, index=False, encoding="utf-8", lineterminator="\n")
        else:
            print(res[[lab, "p_fake", "mode", "model_version"]].to_string(index=False))
    else:
        assert a.title is not None or a.text is not None, "give --title/--text or --csv"
        r = pr.predict_df(pd.DataFrame({"title": [a.title or ""], "text": [a.text or ""]})).iloc[0]
        sys.stdout.reconfigure(encoding="utf-8")
        print(json.dumps({k: (float(v) if k == "p_fake" else v) for k, v in r.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
