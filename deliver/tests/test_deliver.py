# -*- coding: utf-8 -*-
"""交付包测试（CUMCM 环境，只用开发集样本，不读测试集）。用法（fake_news 目录下）：
  python -I deliver/tests/test_deliver.py
1. 20 条开发集样本：predict.py（命令行 CSV 模式）的输出 = Predictor 接口的输出 = 直接调用模型（逐条前向、不经批处理代码）的结果
2. 同样输入连续运行两次，命令行输出文件逐字节相同
3. 100 条开发集样本：CPU 与 GPU 的预测一致率 ≥ 99%
4. 单条样本在 CPU 与 GPU 上的推理耗时（预热 1 次后取 5 次中位数）
5. detector 引号不变性：20 条含弯引号的开发集样本，把弯引号换成直引号（Q）后 detector 标签必须完全一致
6. detector 的 UNCERTAIN 规则：校准后 P(FAKE) 落在 [0.5 − δ, 0.5 + δ] 时标签为 UNCERTAIN
7. （审计后新增）输入 CSV 已有 label 列时，命令行输出的预测列名为 pred_label，原 label 列保持不变
结果写 deliver/tests/test_report.csv（四种模式）；v2 的 outputs/final/f4_test_report.csv 保持不变，本轮结果另存 outputs/opt/o_test_report.csv。
设置环境变量 FAKE_NEWS_TEST_OUT=<目录> 时，两份报告改写到该目录（仓库内的存档报告不变，用于回归验证）。"""
import os
import sys
import time
import hashlib
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
DELIVER = HERE.parent
ROOT = DELIVER.parent
sys.path.insert(0, str(DELIVER))
from predict import Predictor, fl  # noqa: E402
import common  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

rows = []


def rec(test, mode, value, passed, note=""):
    rows.append({"test": test, "mode": mode, "value": value, "pass": passed, "note": note})
    print(f"[{'PASS' if passed in (True, None) else 'FAIL'}] {test} ({mode}): {value} {note}", flush=True)


def direct_prob(mode, df):
    """不经 final_lib 的批处理：逐条构造输入并前向（fp32），用于和交付接口对照。"""
    if mode == "lr":
        import joblib
        b = joblib.load(fl.MODEL_DIR / "lr_final.joblib")
        X = b["vectorizer"].transform(common.full_text(df, "V0", field=b["fcfg"]["field"]))
        return b["clf"].predict_proba(X)[:, 1]
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import s15_bert_cv as s15
    import json
    import opt_lib as ol
    if mode == "detector":
        path = ol.MODEL_DIR / "detector_s42"
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        pre = None if meta["inference_preprocessing"] == "none" else meta["inference_preprocessing"]
        T = float(meta["temperature"])
    else:
        path = fl.MODEL_DIR / {"std": "std_s42", "robust": "robust_s42"}[mode]
        pre, T = (None if mode == "std" else "V4"), 1.0
    model = AutoModelForSequenceClassification.from_pretrained(path, use_kernels=False).float().eval()
    tok = AutoTokenizer.from_pretrained(path)
    d = common.masked_df(df, pre) if pre else df
    seqs = s15.encode_any(tok, d, "head128+tail382")
    out = []
    with torch.no_grad():
        for s in seqs:
            lg = model(input_ids=torch.tensor([s])).logits[0].numpy().astype(np.float64)
            out.append(float(1 / (1 + np.exp(-(lg[1] - lg[0]) / T))))
    return np.array(out)


def main():
    dev = common.load_dev()
    s20 = dev.sample(20, random_state=42)[["row_id", "title", "text"]].reset_index(drop=True)
    tmp = HERE / "_tmp"
    tmp.mkdir(exist_ok=True)
    s20.to_csv(tmp / "in20.csv", index=False, encoding="utf-8")
    py = sys.executable
    cuda = torch.cuda.is_available()
    for mode in ("detector", "std", "robust", "lr"):
        # 1. 命令行 = 接口 = 直接调用
        outs = []
        for run in (1, 2):
            o = tmp / f"out_{mode}_{run}.csv"
            subprocess.run([py, "-I", "-W", "ignore", str(DELIVER / "predict.py"), "--mode", mode, "--csv", str(tmp / "in20.csv"),
                            "--out", str(o)], check=True, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            outs.append(o)
        cli = pd.read_csv(outs[0], keep_default_na=False)
        api_pred = Predictor(mode)
        api = api_pred.predict_df(s20)
        rec("CLI == Predictor API (20 dev samples): label identical", mode, float((cli["label"] == api["label"]).mean()),
            bool((cli["label"] == api["label"]).all()))
        rec("CLI == Predictor API: max |p diff|", mode, float(np.abs(cli["p_fake"] - api["p_fake"]).max()),
            bool(np.abs(cli["p_fake"] - api["p_fake"]).max() < 1e-6))
        dp = direct_prob(mode, s20)
        lab_dir = Predictor.labels(api_pred, dp) if mode == "detector" else np.where(dp > 0.5, "FAKE", "REAL")
        rec("Predictor == direct model call: label identical", mode, float((lab_dir == api["label"].to_numpy()).mean()),
            bool((lab_dir == api["label"].to_numpy()).all()))
        rec("Predictor == direct model call: max |p diff|", mode, float(np.abs(dp - api["p_fake"].to_numpy()).max()),
            bool(np.abs(dp - api["p_fake"].to_numpy()).max() < 2e-3), "direct = fp32 per-sample; API = batched (fp16 autocast on GPU)")
        # 2. 确定性
        h = [hashlib.sha256(o.read_bytes()).hexdigest() for o in outs]
        rec("same input twice: CLI output files byte-identical", mode, h[0] == h[1], h[0] == h[1])
    # 3. CPU vs GPU 一致率（100 条）与 4. 耗时
    s100 = dev.sample(100, random_state=7)[["title", "text"]].reset_index(drop=True)
    one = s100.iloc[[0]]
    for mode in ("detector", "std", "robust", "lr"):
        pc = Predictor(mode, "cpu")
        if cuda:
            pg = Predictor(mode, "cuda")
            a, b = pc.predict_df(s100), pg.predict_df(s100)
            agree = float((a["label"] == b["label"]).mean())
            rec("CPU vs GPU label agreement (100 dev samples)", mode, agree, agree >= 0.99,
                f"max |p diff| = {float(np.abs(a['p_fake'] - b['p_fake']).max()):.2e}")
        for dev_name, p in (("cpu", pc),) + ((("cuda", pg),) if cuda else ()):
            p.p_fake(one)
            ts = []
            for _ in range(5):
                if dev_name == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                p.p_fake(one)
                if dev_name == "cuda":
                    torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1000)
            rec(f"single-sample latency on {dev_name} (ms, median of 5)", mode, round(float(np.median(ts)), 1), None,
                f"body length {len(one['text'].iloc[0])} chars")
    # 5. detector 引号不变性（20 条含弯引号的开发集样本）
    keys = list(__import__("config").QUOTE_MAP)
    has_q = dev[dev.title.str.contains("|".join(keys)) | dev.text.str.contains("|".join(keys))]
    q20 = has_q.sample(20, random_state=42)[["title", "text"]].reset_index(drop=True)
    qq = common.masked_df(q20, "Q")
    assert (qq["text"] != q20["text"]).any() or (qq["title"] != q20["title"]).any()
    pdet = Predictor("detector")
    la, lb = pdet.predict_df(q20)["label"], pdet.predict_df(qq)["label"]
    rec("detector quote invariance: 20 dev samples with curly quotes, labels identical after straightening quotes", "detector",
        float((la == lb).mean()), bool((la == lb).all()))
    ls_ = Predictor("std").predict_df(q20)["label"], Predictor("std").predict_df(qq)["label"]
    rec("std on the same 20 samples (reference, no threshold): label agreement", "std", float((ls_[0] == ls_[1]).mean()), None)
    # 6. UNCERTAIN 规则
    d_ = pdet.delta
    probe = np.array([0.5, 0.5 + 0.999 * d_, 0.5 - 0.999 * d_, 0.5 + d_ + 1e-6, 0.5 - d_ - 1e-6, 0.99, 0.01])
    exp = np.array(["UNCERTAIN", "UNCERTAIN", "UNCERTAIN", "FAKE", "REAL", "FAKE", "REAL"])
    got = pdet.labels(probe)
    rec(f"detector UNCERTAIN rule (delta = {d_})", "detector", bool((got == exp).all()), bool((got == exp).all()))
    # 7. 输入已有 label 列时，预测列名为 pred_label
    lab20 = s20.copy()
    lab20["label"] = dev.set_index("row_id").loc[lab20["row_id"], "label"].to_numpy()
    lab20.to_csv(tmp / "in20_label.csv", index=False, encoding="utf-8")
    subprocess.run([py, "-I", "-W", "ignore", str(DELIVER / "predict.py"), "--mode", "lr", "--csv", str(tmp / "in20_label.csv"),
                    "--out", str(tmp / "out_label.csv")], check=True, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ol_ = pd.read_csv(tmp / "out_label.csv", keep_default_na=False)
    ok = (list(ol_.columns).count("label") == 1 and "pred_label" in ol_.columns
          and bool((ol_["label"].to_numpy() == lab20["label"].to_numpy()).all()))
    rec("CSV with an existing label column: prediction written as pred_label, label kept", "lr", ok, ok)
    rep = pd.DataFrame(rows)
    out_dir = os.environ.get("FAKE_NEWS_TEST_OUT")
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        rep.to_csv(Path(out_dir) / "test_report.csv", index=False, encoding="utf-8")
        rep.to_csv(Path(out_dir) / "o_test_report.csv", index=False, encoding="utf-8")
    else:
        rep.to_csv(HERE / "test_report.csv", index=False, encoding="utf-8")
        import opt_lib as ol
        ol.osave(rep, "o_test_report")
    for f in tmp.glob("*"):
        f.unlink()
    tmp.rmdir()
    failed = rep[rep["pass"] == False]  # noqa: E712
    print(f"\n{len(rep)} checks, {len(failed)} failed")
    sys.exit(1 if len(failed) else 0)


if __name__ == "__main__":
    main()
