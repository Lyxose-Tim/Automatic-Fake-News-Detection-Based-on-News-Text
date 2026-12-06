# -*- coding: utf-8 -*-
"""F3 确认评估：本阶段唯一一次读测试集（日志标签 final_confirm）。结果文件已存在时拒绝运行。
清单见 outputs/final/final_plan.md：STD × 3 种子（V0、V4）、ROBUST × 3 种子（V4、V0）、LR（CUMCM 版，V0）。
F3 的结果不改变交付（交付模型已由 F1 决定）。CUMCM 环境。"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import config
import common
import final_lib as fl

SEEDS = (42, 43, 44)
PLAN = [("STD", "std", "V0"), ("STD", "std", "V4"), ("ROBUST", "robust", "V4"), ("ROBUST", "robust", "V0")]


def main():
    import torch
    import joblib
    out = fl.FINAL_DIR / "f3_confirm.csv"
    if out.exists() and "--force" not in sys.argv:
        print(f"REFUSED: {out.name} already exists; the final confirmation has been run once.")
        sys.exit(3)
    t0 = time.perf_counter()
    common.verify_splits_md5()
    test = common.load_test(tag="final_confirm")
    y = test["y"].to_numpy()
    dv = torch.device("cuda")
    preds, rows = [], []

    def record(model, seed, text, prob):
        pred = (prob > 0.5).astype(int)
        lo, hi = common.bootstrap_ci(y, pred)
        rows.append({"model": model, "seed": seed, "test_text": text, **common.compute_metrics(y, pred, prob),
                     "acc_ci_low": lo, "acc_ci_high": hi, "n_errors": int((pred != y).sum())})
        preds.append(pd.DataFrame({"model": model, "seed": seed, "test_text": text, "row_id": test["row_id"],
                                   "y_true": y, "p_fake": prob, "y_pred": pred}))

    for seed in SEEDS:
        for kind in ("std", "robust"):
            model, tok, meta = fl.load_bert(fl.MODEL_DIR / f"{kind}_s{seed}", dv)
            for name, k, text in PLAN:
                if k == kind:
                    prob = fl.softmax_fake(fl.predict_logits(model, fl.encode_ht(tok, test, text), tok.pad_token_id, dv))
                    record(name, seed, text, prob)
                    print(f"  {name} s{seed} on {text}: acc {rows[-1]['accuracy']:.4f}", flush=True)
            del model
            torch.cuda.empty_cache()
    lr = joblib.load(fl.MODEL_DIR / "lr_final.joblib")
    dec = fl.lr_decision(lr, test)
    record("LR (CUMCM)", "-", "V0", 1 / (1 + np.exp(-dec)))
    res = pd.DataFrame(rows)
    pr = pd.concat(preds, ignore_index=True)

    # 种子均值 ± 标准差
    agg = []
    for (m, t), d in res[res.seed != "-"].groupby(["model", "test_text"], sort=False):
        a = {"model": m, "seed": "mean", "test_text": t}
        s = {"model": m, "seed": "std", "test_text": t}
        for c in common.METRICS + ["n_errors"]:
            a[c], s[c] = d[c].mean(), d[c].std(ddof=1)
        agg += [a, s]
    res = pd.concat([res, pd.DataFrame(agg)], ignore_index=True)

    # McNemar（种子 42 对 FINAL_LR，同一测试文本）与复现核对
    ft = common.read_csv(config.TABLE_DIR / "final_test_predictions.csv")
    ref = {"V0": ft[ft.name == "FINAL_LR"].set_index("row_id"), "V4": ft[ft.name == "FINAL_LR_on_V4_test"].set_index("row_id")}
    in_test = set(test["row_id"]) <= set(ref["V0"].index)
    mc = []
    for i, r in res.iterrows():
        if r["seed"] in (42, "42") and in_test:
            p = pr[(pr.model == r["model"]) & (pr.seed == 42) & (pr.test_text == r["test_text"])].set_index("row_id")
            rf = ref[r["test_text"]].loc[p.index]
            mc.append((i, common.mcnemar_p(y, rf.loc[test["row_id"], "y_pred"].to_numpy(), p.loc[test["row_id"], "y_pred"].to_numpy()),
                       f"FINAL_LR{'' if r['test_text'] == 'V0' else '_on_V4_test'}"))
    res["mcnemar_p_vs"] = np.nan
    res["mcnemar_ref"] = ""
    for i, p, nm in mc:
        res.loc[i, "mcnemar_p_vs"], res.loc[i, "mcnemar_ref"] = p, nm
    checks = []
    if in_test:
        lp = pr[pr.model == "LR (CUMCM)"].set_index("row_id").loc[test["row_id"]]
        same = float((lp["y_pred"].to_numpy() == ref["V0"].loc[test["row_id"], "y_pred"].to_numpy()).mean())
        ddiff = float(np.abs(dec - ref["V0"].loc[test["row_id"], "y_score"].to_numpy(float)).max())
        checks += [{"check": "LR (CUMCM) test predictions identical to FINAL_LR (final_test_predictions)", "value": same,
                    "pass": same == 1.0},
                   {"check": "max |decision LR (CUMCM) - FINAL_LR| on test", "value": ddiff, "pass": None}]
        bt = common.read_csv(config.TABLE_DIR / "final_test_bert_predictions.csv")
        e10 = bt[bt.run == "T3_s42"].set_index("row_id").loc[test["row_id"]]
        sp = pr[(pr.model == "STD") & (pr.seed == 42) & (pr.test_text == "V0")].set_index("row_id").loc[test["row_id"]]
        agree = float((sp["y_pred"].to_numpy() == e10["y_pred"].to_numpy()).mean())
        checks.append({"check": "STD seed 42 vs E10 T3 seed 42: test prediction agreement (reproduction, no threshold)",
                       "value": agree, "pass": None})
    else:
        checks.append({"check": "rehearsal: reference comparisons skipped (row_ids not in test predictions)", "value": None, "pass": None})
    fl.fsave(pr, "f3_predictions")
    fl.fsave(pd.DataFrame(checks), "f3_checks")
    fl.fsave(res, "f3_confirm")
    fl.frun("s24_final_confirm", time.perf_counter() - t0)
    print(res[["model", "seed", "test_text", "accuracy", "acc_ci_low", "acc_ci_high", "f1_macro", "roc_auc", "n_errors",
               "mcnemar_p_vs", "mcnemar_ref"]].round(4).to_string(index=False))
    print(pd.DataFrame(checks).to_string(index=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
