# -*- coding: utf-8 -*-
"""F1 候选模型比较（CUMCM，只用开发集 5 折分组 CV，seed 42）。规则见 outputs/final/final_plan.md。不调用 load_test()。
  --job c2            C2 交叉拟合加权平均（含两项核对）
  --job c3 --fold k   C3 全文分块 BERT 的第 k 折（每次一折）
  --job decide        汇总三个候选并按预注册规则选择
"""
import sys
import time
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import config
import common
import final_lib as fl

PART = fl.FINAL_DIR / "f1_parts"
W_GRID = np.round(np.arange(0, 1.0001, 0.05), 2)
T = lambda f: common.read_csv(config.TABLE_DIR / f"{f}.csv")


def ratio():
    ns = common.load_dev()["cv_fold"].value_counts().sort_index()
    return float(np.mean([ns[k] / (ns.sum() - ns[k]) for k in ns.index]))


def logloss(y, p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def best_w(y, pb, pl):
    ll = [logloss(y, w * pb + (1 - w) * pl) for w in W_GRID]
    return float(W_GRID[int(np.argmin(ll))]), float(min(ll))     # argmin 取第一个 → 并列取较小的 w


def job_c2():
    dev = common.load_dev()
    bo = T("p4_bert_oof")
    bo = bo[(bo.config == "T3cv") & (bo.eval_text == "V0")].set_index("row_id").loc[dev["row_id"]]
    lo = T("e6_oof_v0").set_index("row_id").loc[dev["row_id"]]
    # 核对 (a)：e6_oof_v0 对应 FINAL 配置 —— 在 CUMCM 中重训第 0 折，决策值最大差 < 1e-6；(b) sigmoid(决策值) = predict_proba
    fcfg = json.load(open(config.OUT_DIR / "f_best.json", encoding="utf-8"))
    tr, va = dev[dev.cv_fold != 0], dev[dev.cv_fold == 0]
    b = fl.train_lr(tr)
    dec = fl.lr_decision(b, va)
    diff_a = float(np.abs(dec - lo.loc[va["row_id"], "y_score"].to_numpy()).max())
    X = b["vectorizer"].transform(fl.lr_texts(b, va))
    diff_b = float(np.abs(1 / (1 + np.exp(-dec)) - b["clf"].predict_proba(X)[:, 1]).max())
    assert diff_a < 1e-6, f"e6_oof_v0 does not match FINAL config (max diff {diff_a})"
    assert diff_b < 1e-9, f"sigmoid(decision) != predict_proba (max diff {diff_b})"
    y = dev["y"].to_numpy()
    pb = bo["y_score"].to_numpy(float)
    pl = 1 / (1 + np.exp(-lo["y_score"].to_numpy(float)))
    folds = dev["cv_fold"].to_numpy()
    rows, wrows = [], []
    for k in range(config.N_FOLDS):
        o = folds != k
        w, ll = best_w(y[o], pb[o], pl[o])
        m = folds == k
        p = w * pb[m] + (1 - w) * pl[m]
        pred = (p > 0.5).astype(int)
        rows.append({"candidate": "C2", "fold": k, **common.compute_metrics(y[m], pred, p), "w": w, "n_val": int(m.sum())})
        wrows.append({"scope": f"cross-fit for fold {k} (selected on other 4 folds)", "w": w, "logloss_on_selection_folds": ll})
    wf, llf = best_w(y, pb, pl)
    wrows.append({"scope": "final (all 5 folds of OOF predictions; used for delivery if C2 is selected)", "w": wf,
                  "logloss_on_selection_folds": llf})
    pd.DataFrame(rows).to_csv(PART / "c2_folds.csv", index=False)
    wt = pd.DataFrame(wrows)
    wt["check_e6_oof_matches_FINAL_maxdiff"] = diff_a
    wt["check_sigmoid_vs_predict_proba_maxdiff"] = diff_b
    wt.to_csv(PART / "c2_weights.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(wt.to_string(index=False))


def job_c3(k):
    import torch
    import s12_bert as s12
    out = PART / f"c3_f{k}.csv"
    if out.exists():
        print(out.name, "exists; skipped")
        return
    t0 = time.perf_counter()
    common.verify_splits_md5()
    tok = fl.tokenizer()
    dev = common.load_dev()
    tr, va = dev[dev.cv_fold != k].reset_index(drop=True), dev[dev.cv_fold == k].reset_index(drop=True)
    assert not set(tr.group_id) & set(va.group_id)
    s_tr, d_tr = fl.encode_chunks(tok, tr)
    y_chunks = tr["y"].to_numpy()[d_tr]
    dv = torch.device("cuda")
    model, hist = s12.train(s_tr, y_chunks, 42, dv, tok.pad_token_id)
    s_va, d_va = fl.encode_chunks(tok, va)
    p = fl.doc_prob_chunks(fl.predict_logits(model, s_va, tok.pad_token_id, dv), d_va, len(va))
    yv = va["y"].to_numpy()
    pred = (p > 0.5).astype(int)
    pd.DataFrame({"row_id": va["row_id"], "fold": k, "y_true": yv, "y_pred": pred, "y_score": p}).to_csv(
        PART / f"c3_f{k}_oof.csv", index=False)
    row = {"candidate": "C3", "fold": k, **common.compute_metrics(yv, pred, p), "n_val": len(va),
           "n_train_docs": len(tr), "n_train_chunks": len(s_tr), "n_val_chunks": len(s_va),
           "train_seconds": round(sum(h["epoch_seconds"] for h in hist), 1)}
    pd.DataFrame([row]).to_csv(out, index=False)
    fl.frun(f"s22_f1[c3_f{k}]", time.perf_counter() - t0)
    print(f"C3 fold {k}: acc {row['accuracy']:.4f}  chunks train {len(s_tr)} val {len(s_va)}  ({time.perf_counter() - t0:.0f}s)")


def job_decide():
    r = ratio()
    p4 = T("p4_bert_cv_folds")
    c1 = p4[(p4.config == "T3cv") & (p4.eval_text == "V0")][["fold"] + common.METRICS].assign(candidate="C1")
    c2 = common.read_csv(PART / "c2_folds.csv")
    c3 = pd.concat([common.read_csv(PART / f"c3_f{k}.csv") for k in range(config.N_FOLDS)], ignore_index=True)
    folds = pd.concat([c1, c2, c3], ignore_index=True)[["candidate", "fold"] + common.METRICS + ["w"]]
    fl.fsave(folds, "f1_candidates_folds")
    summ = folds.groupby("candidate", sort=False)[common.METRICS].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    summ.insert(1, "simplicity", [1, 2, 3])
    fl.fsave(summ, "f1_candidates_summary")
    a = c1.set_index("fold")["accuracy"].sort_index()
    rows, winners = [], []
    for cand, d in (("C2", c2), ("C3", c3)):
        dd = (d.set_index("fold")["accuracy"].sort_index() - a).to_numpy()
        s = dd.std(ddof=1)
        se, sec = s / np.sqrt(config.N_FOLDS), np.sqrt((1 / config.N_FOLDS + r) * s ** 2)
        win = bool(dd.mean() >= 0.002 and dd.mean() > 2 * sec)
        rows.append({"comparison": f"{cand} vs C1", "d_mean": dd.mean(), "d_std": s, "se": se, "se_corr": sec,
                     "wins_corr (rule)": win, "wins_plain_se (reference)": bool(dd.mean() >= 0.002 and dd.mean() > 2 * se)})
        if win:
            winners.append(cand)
    means = summ.set_index("candidate")["accuracy_mean"]
    chosen = "C1" if not winners else max(winners, key=lambda c: means[c])
    dec = pd.DataFrame(rows)
    dec["selected"] = chosen
    dec["rule"] = "C1 is the default; C2 / C3 replace it only if d_mean >= 0.002 and d_mean > 2*se_corr; if both win, the higher CV mean"
    fl.fsave(dec.round(6), "f1_decision")
    w = common.read_csv(PART / "c2_weights.csv")
    fl.fsave(w, "f1_ensemble_weights")
    print(summ.round(4).to_string(index=False))
    print(dec.round(5).to_string(index=False))
    print("SELECTED:", chosen)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=["c2", "c3", "decide"])
    ap.add_argument("--fold", type=int)
    a = ap.parse_args()
    PART.mkdir(parents=True, exist_ok=True)
    {"c2": job_c2, "c3": lambda: job_c3(a.fold), "decide": job_decide}[a.job]()
