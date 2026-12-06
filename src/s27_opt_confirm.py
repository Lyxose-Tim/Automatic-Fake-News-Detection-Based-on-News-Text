# -*- coding: utf-8 -*-
"""O 阶段最终评估：本阶段唯一一次读测试集（日志标签 opt_confirm）。结果文件 outputs/opt/o_confirm.csv 已存在时拒绝运行。
清单见 outputs/opt/opt_plan.md 第 5 节：
  detector（最终方案）× 3 种子：输入 V0、Q、M、MQ（经过方案自己的推理预处理），温度 T 与拒判 δ 取 O3 的交付值
  v2 STD × 3 种子：输入 Q、M（推理预处理：无）
  v2 ROBUST × 3 种子：输入 Q、M（推理预处理：V4）
V0 ↔ Q 翻转率：STD 的 V0 预测取 f3_predictions 中 STD / V0；ROBUST 按交付管线（V4 预处理）在 V0 输入上的预测即 f3_predictions 中 ROBUST / V4。
测试集结果不改变任何选择、T 或 δ。CUMCM 环境。"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import config
import common
import final_lib as fl
import opt_lib as ol

SEEDS = (42, 43, 44)


def main():
    import torch
    out = ol.OPT_DIR / "o_confirm.csv"
    if out.exists() and "--force" not in sys.argv:
        print(f"REFUSED: {out.name} already exists; the O-stage confirmation has been run once.")
        sys.exit(3)
    t0 = time.perf_counter()
    common.verify_splits_md5()
    test = common.load_test(tag="opt_confirm")
    y = test["y"].to_numpy()
    rid = test["row_id"].to_numpy()
    dv = torch.device("cuda")
    rows, preds, metas = [], [], {}

    def record(model, seed, inp, p_raw, p_cal=None, T=None, delta=None):
        p = p_raw if p_cal is None else p_cal
        pred = (p > 0.5).astype(int)
        lo, hi = common.bootstrap_ci(y, pred)
        r = {"model": model, "seed": seed, "input": inp, **common.compute_metrics(y, pred, p),
             "acc_ci_low": lo, "acc_ci_high": hi, "n_errors": int((pred != y).sum())}
        lab = np.where(pred == 1, "FAKE", "REAL")
        if p_cal is not None:
            cov, acc, keep = ol.abstain_stats(p_cal, y, delta)
            r.update({"ece_raw": ol.ece(p_raw, y), "brier_raw": ol.brier(p_raw, y), "ece": ol.ece(p_cal, y),
                      "brier": ol.brier(p_cal, y), "T": T, "delta": delta, "coverage": cov,
                      "accuracy_non_abstained": acc, "n_abstained": int((~keep).sum())})
            lab = np.where(keep, lab, "UNCERTAIN")
        rows.append(r)
        preds.append(pd.DataFrame({"model": model, "seed": seed, "input": inp, "row_id": rid, "y_true": y,
                                   "p_fake": np.round(p, 8), "y_pred": pred, "label": lab}))
        print(f"  {model} s{seed} {inp}: acc {r['accuracy']:.4f}", flush=True)

    for seed in SEEDS:
        model, tok, meta = fl.load_bert(ol.MODEL_DIR / f"detector_s{seed}", dv)
        metas[seed] = meta
        pre = None if meta["inference_preprocessing"] == "none" else meta["inference_preprocessing"]
        for form in ol.FORMS:
            z = ol.z_of(fl.predict_logits(model, ol.encode(tok, ol.input_df(test, form, pre)), tok.pad_token_id, dv))
            record("DETECTOR", seed, form, ol.sigmoid(z), ol.sigmoid(z / meta["temperature"]), meta["temperature"],
                   meta["abstain_delta"])
        del model
        torch.cuda.empty_cache()
        for kind, name, pre in (("std", "STD", None), ("robust", "ROBUST", "V4")):
            model, tok, _ = fl.load_bert(fl.MODEL_DIR / f"{kind}_s{seed}", dv)
            for form in ("Q", "M"):
                lg = fl.predict_logits(model, ol.encode(tok, ol.input_df(test, form, pre)), tok.pad_token_id, dv)
                record(name, seed, form, fl.softmax_fake(lg))
            del model
            torch.cuda.empty_cache()
    res = pd.DataFrame(rows)
    pr = pd.concat(preds, ignore_index=True)

    # V0 ↔ Q 翻转率
    f3p = ol.OPT_DIR.parent / "final" / "f3_predictions.csv"
    f3 = common.read_csv(f3p) if f3p.exists() else None
    in_test = f3 is not None and set(rid) <= set(f3["row_id"])
    v0_src = {"STD": ("STD", "V0"), "ROBUST": ("ROBUST", "V4")}
    flips = []
    for i, r in res.iterrows():
        if r["input"] != "Q":
            continue
        q = pr[(pr.model == r["model"]) & (pr.seed == r["seed"]) & (pr.input == "Q")].set_index("row_id").loc[rid, "y_pred"]
        if r["model"] == "DETECTOR":
            v = pr[(pr.model == "DETECTOR") & (pr.seed == r["seed"]) & (pr.input == "V0")].set_index("row_id").loc[rid, "y_pred"]
        elif in_test:
            m, t = v0_src[r["model"]]
            v = f3[(f3.model == m) & (f3.seed.astype(str) == str(r["seed"])) & (f3.test_text == t)].set_index("row_id").loc[rid, "y_pred"]
        else:
            continue
        flips.append((i, float((q.to_numpy() != v.to_numpy()).mean())))
    res["flip_rate_v0_q"] = np.nan
    for i, f in flips:
        res.loc[i, "flip_rate_v0_q"] = f

    # 种子均值 ± 标准差
    num = common.METRICS + ["n_errors", "flip_rate_v0_q", "ece_raw", "brier_raw", "ece", "brier", "coverage",
                            "accuracy_non_abstained", "n_abstained"]
    agg = []
    for (m, t), d in res.groupby(["model", "input"], sort=False):
        a, s = {"model": m, "seed": "mean", "input": t}, {"model": m, "seed": "std", "input": t}
        for c in num:
            if c in d and d[c].notna().any():
                a[c], s[c] = d[c].mean(), d[c].std(ddof=1)
        agg += [a, s]
    res = pd.concat([res, pd.DataFrame(agg)], ignore_index=True)

    # McNemar（种子 42）
    res["mcnemar_p_vs"] = np.nan
    res["mcnemar_ref"] = ""
    checks = []
    get = lambda m, inp: pr[(pr.model == m) & (pr.seed == 42) & (pr.input == inp)].set_index("row_id").loc[rid, "y_pred"].to_numpy()
    if in_test:
        ft = common.read_csv(config.TABLE_DIR / "final_test_predictions.csv")
        lr = ft[ft.name == "FINAL_LR"].set_index("row_id").loc[rid, "y_pred"].to_numpy()
        std_v0 = f3[(f3.model == "STD") & (f3.seed.astype(str) == "42") & (f3.test_text == "V0")].set_index("row_id").loc[rid, "y_pred"].to_numpy()
        tests = [("DETECTOR", "V0", lr, "FINAL_LR (V0)"), ("DETECTOR", "V0", std_v0, "v2 STD s42 (V0)"),
                 ("DETECTOR", "M", get("STD", "M"), "v2 STD s42 (M)"), ("DETECTOR", "M", get("ROBUST", "M"), "v2 ROBUST s42 (M)")]
        extra = []
        for m, inp, ref, nm in tests:
            i = res[(res.model == m) & (res.seed == 42) & (res.input == inp)].index[0]
            p = common.mcnemar_p(y, ref, get(m, inp))
            if res.loc[i, "mcnemar_ref"] == "":
                res.loc[i, "mcnemar_p_vs"], res.loc[i, "mcnemar_ref"] = p, nm
            else:
                extra.append({**res.loc[i].to_dict(), "mcnemar_p_vs": p, "mcnemar_ref": nm})
        if extra:
            res = pd.concat([res, pd.DataFrame(extra)], ignore_index=True)
        rob_v4 = f3[(f3.model == "ROBUST") & (f3.seed.astype(str) == "42") & (f3.test_text == "V4")].set_index("row_id").loc[rid, "y_pred"].to_numpy()
        checks.append({"check": "ROBUST s42: Q input (V4 preprocessing) vs F3 ROBUST/V4 label agreement (no threshold)",
                       "value": float((get("ROBUST", "Q") == rob_v4).mean()), "pass": None})
    else:
        checks.append({"check": "rehearsal: reference comparisons skipped (row_ids not in test predictions)", "value": None, "pass": None})
    same = lambda a, b: bool((a["title"].to_numpy() == b["title"].to_numpy()).all() and (a["text"].to_numpy() == b["text"].to_numpy()).all())
    checks += [{"check": "test: Q(Q) == Q and Q(V0) == Q (strings)", "value": same(ol.input_df(test, "Q", "Q"), ol.input_df(test, "Q", None))
                and same(ol.input_df(test, "V0", "Q"), ol.input_df(test, "Q", None)), "pass": None},
               {"check": "test: V4(Q) == V4(V0) (strings)", "value": same(ol.input_df(test, "Q", "V4"), ol.input_df(test, "V0", "V4")), "pass": None},
               {"check": "detector meta: scheme / backbone / T / delta identical across seeds",
                "value": len({(m["scheme"], m["base_model"], m["temperature"], m["abstain_delta"]) for m in metas.values()}) == 1, "pass": None},
               {"check": "detector meta: opt_plan_sha256 matches outputs/logs/opt_plan.sha256",
                "value": all(m["opt_plan_sha256"] == ol.plan_sha() for m in metas.values()), "pass": None}]
    ol.osave(pr, "o_predictions")
    ol.osave(pd.DataFrame(checks), "o_checks")
    ol.osave(res, "o_confirm")
    ol.orun("s27_opt_confirm", time.perf_counter() - t0)
    with pd.option_context("display.width", 250):
        print(res[["model", "seed", "input", "accuracy", "acc_ci_low", "acc_ci_high", "f1_macro", "roc_auc", "flip_rate_v0_q",
                   "ece", "coverage", "accuracy_non_abstained", "mcnemar_p_vs", "mcnemar_ref"]].round(4).to_string(index=False))
        print(pd.DataFrame(checks).to_string(index=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
