# -*- coding: utf-8 -*-
"""O 阶段后半：O2 汇总与骨干决定、O3 校准与拒判、O4 错误分析、最终训练。预注册计划：outputs/opt/opt_plan.md。
本脚本不调用 load_test()。CUMCM 环境。O1 的训练与汇总见 s26_opt.py。
  --job o2               汇总 bert-base 的 5 折（s26_opt.py --job cv --backbone bertbase 产生），测耗时与大小，按采纳规则决定骨干
  --job o3               最终方案 V0 输入的折外 z：交叉拟合温度、ECE / Brier、拒判 δ；fig20、fig21
  --job o4               最终方案 V0 输入的错分样本分组与置信度最高的 20 条错误；fig22
  --job final --seed S   最终方案在整个开发集上训练，保存 outputs/opt/models/detector_s{S}/（T 与 δ 取 O3 的交付值）
规则（与 opt_plan.md 一致）：
  O2 采纳：bert-base 在 MQ 上胜出 DistilBERT，且 DistilBERT 在 V0 上不胜出 bert-base，才改用 bert-base。
  O3：T ∈ [0.05, 20] 按 NLL 最小；第 k 折的 T、δ 用其余 4 折拟合；交付值用全部折外预测；
      δ 取"不拒判 accuracy >= 0.99"的最小网格值（0 ~ 0.495，步长 0.005）；达不到时取覆盖率 >= 0.80 中 accuracy 最高者。
"""
import sys
import json
import time
import tempfile
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import config
import common
import final_lib as fl
import opt_lib as ol
from s26_opt import fold_metrics, summarize, accs, selected_o1, FIG_NAMES

SEED = 42


def log(*a):
    print(*a, flush=True)


def final_choice():
    """(方案, 骨干)：O1 选出的方案 + O2 的骨干决定。"""
    sel = selected_o1()
    p = ol.OPT_DIR / "o2_decision.csv"
    bb = "distil"
    if p.exists():
        d = common.read_csv(p)
        bb = d[d.item == "adopted backbone"]["value"].iloc[0]
    return sel, bb


def final_oof(inp="V0"):
    sel, bb = final_choice()
    if bb == "distil":
        o = common.read_csv(ol.OPT_DIR / "o1_oof.csv")
    else:
        o = common.read_csv(ol.OPT_DIR / "o2_oof.csv")
    o = o[(o.scheme == sel) & (o.backbone == bb) & (o.input == inp)].sort_values("row_id").reset_index(drop=True)
    assert len(o) == 4846, len(o)
    return o, sel, bb


# ------------------------------------------------------------------ O2
def latency_and_size(backbone, pre):
    """单条推理耗时（F4 相同样本：开发集 sample(100, random_state=7) 的第 1 条；预热 1 次后 5 次中位数）与 fp16 权重大小。
    耗时与权重数值无关，这里用预训练权重 + 随机分类头测量。"""
    import torch
    from transformers import AutoModelForSequenceClassification
    tok = ol.tokenizer(backbone)
    one = common.load_dev().sample(100, random_state=7).iloc[[0]][["title", "text"]].reset_index(drop=True)
    out = {}
    m = AutoModelForSequenceClassification.from_pretrained(ol.BACKBONES[backbone], num_labels=2, use_kernels=False)
    with tempfile.TemporaryDirectory() as td:
        m.half().save_pretrained(td, safe_serialization=True)
        out["fp16_weights_mb"] = round((Path(td) / "model.safetensors").stat().st_size / 1e6, 1)
    m = m.float()
    for dn in ("cpu", "cuda"):
        dv = torch.device(dn)
        m = m.to(dv)
        f = lambda: fl.predict_logits(m, ol.encode(tok, ol.input_df(one, "V0", pre)), tok.pad_token_id, dv)
        f()
        ts = []
        for _ in range(5):
            if dn == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            f()
            if dn == "cuda":
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000)
        out[f"latency_{dn}_ms"] = round(float(np.median(ts)), 1)
    out["latency_body_chars"] = len(one["text"].iloc[0])
    del m
    torch.cuda.empty_cache()
    return out


def job_o2(a):
    t0 = time.perf_counter()
    sel = selected_o1()
    pre = ol.SCHEMES[sel][1]
    model_id = ol.SCHEMES[sel][2]
    skip = ol.PARTS / "o2_skip.json"
    dec = [{"item": "O1 selected scheme", "value": sel, "note": ol.NAMES[sel]}]
    if skip.exists():
        dec += [{"item": "O2 skipped", "value": "yes", "note": json.loads(skip.read_text(encoding="utf-8"))["reason"]},
                {"item": "adopted backbone", "value": "distil", "note": "O2 skipped (D16)"}]
        ol.osave(pd.DataFrame(dec), "o2_decision")
        return log(pd.DataFrame(dec).to_string(index=False))
    bo = pd.concat([common.read_csv(ol.PARTS / f"bertbase_{model_id}_f{k}_oof.csv") for k in range(config.N_FOLDS)],
                   ignore_index=True)
    bparts = pd.concat([common.read_csv(ol.PARTS / f"bertbase_{model_id}_f{k}_fold.csv") for k in range(config.N_FOLDS)],
                       ignore_index=True)
    o1 = common.read_csv(ol.OPT_DIR / "o1_oof.csv")
    do = o1[(o1.scheme == sel) & (o1.backbone == "distil")]
    oof = pd.concat([do, bo[bo.scheme == sel]], ignore_index=True)
    folds = fold_metrics(oof)
    tr_info = bparts[bparts.scheme == sel][["fold", "train_seconds", "micro_batch", "grad_accum", "peak_mem_mib",
                                            "train_loss_by_epoch"]].drop_duplicates("fold")
    folds = folds.merge(tr_info.assign(backbone="bertbase"), on=["backbone", "fold"], how="left")
    summ = summarize(folds, oof)
    lat = {bb: latency_and_size(bb, pre) for bb in ("distil", "bertbase")}
    for k in lat["distil"]:
        summ[k] = summ["backbone"].map(lambda b: lat[b][k])
    summ["train_seconds_per_fold"] = summ["backbone"].map(
        lambda b: float(tr_info["train_seconds"].mean()) if b == "bertbase" else float(
            pd.concat([common.read_csv(ol.PARTS / f"distil_{model_id}_f{k}_fold.csv") for k in range(5)])
            .drop_duplicates("fold")["train_seconds"].mean()) if model_id != "T3cv" else np.nan)
    r_mq = ol.wins(accs(folds, sel, "MQ", "distil"), accs(folds, sel, "MQ", "bertbase"))
    r_v0 = ol.wins(accs(folds, sel, "V0", "bertbase"), accs(folds, sel, "V0", "distil"))
    adopt = r_mq["b_wins"] and not r_v0["b_wins"]
    b = json.loads((ol.PARTS / "o2_batch.json").read_text(encoding="utf-8"))
    dec += [{"item": "bert-base batch setting", "value": f"{b['micro']} x {b['accum']}", "note": b.get("note", "")},
            {"item": "MQ: bert-base - DistilBERT (d_mean)", "value": r_mq["d_mean"], "note": f"se_corr {r_mq['se_corr']:.5f}; bert-base wins: {r_mq['b_wins']}"},
            {"item": "V0: DistilBERT - bert-base (d_mean)", "value": r_v0["d_mean"], "note": f"se_corr {r_v0['se_corr']:.5f}; DistilBERT wins: {r_v0['b_wins']}"},
            {"item": "adopted backbone", "value": "bertbase" if adopt else "distil",
             "note": "rule: bert-base wins on MQ and DistilBERT does not win on V0"}]
    bo["z"] = bo["z"].round(6)
    bo["p_fake"] = bo["p_fake"].round(8)
    ol.osave(bo, "o2_oof")
    ol.osave(folds, "o2_folds")
    ol.osave(summ, "o2_summary")
    ol.osave(pd.DataFrame(dec), "o2_decision")
    ol.orun("s26b[o2]", time.perf_counter() - t0)
    with pd.option_context("display.width", 220):
        log(summ.round(4).to_string(index=False))
        log(pd.DataFrame(dec).to_string(index=False))


# ------------------------------------------------------------------ O3
def crossfit(o):
    """返回 (每条样本的交叉拟合温度, 每折温度表)。"""
    Tk = {}
    for k in range(config.N_FOLDS):
        m = o.fold != k
        Tk[k] = ol.fit_temperature(o.z[m], o.y_true[m])
    return o.fold.map(Tk).to_numpy(), Tk


def nll(p, y):
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def job_o3(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t0 = time.perf_counter()
    o, sel, bb = final_oof("V0")
    y = o.y_true.to_numpy()
    T_cf, Tk = crossfit(o)
    T_all = ol.fit_temperature(o.z, y)
    p0 = ol.sigmoid(o.z)
    p_cf = ol.sigmoid(o.z / T_cf)
    p_all = ol.sigmoid(o.z / T_all)
    rows = [{"section": "temperature", "input": "V0", "fold": k, "calibration": "fit on other 4 folds", "T": t} for k, t in Tk.items()]
    rows.append({"section": "temperature", "input": "V0", "fold": "all", "calibration": "deliver (all OOF)", "T": T_all})
    mq, _, _ = final_oof("MQ")
    assert (mq.row_id.to_numpy() == o.row_id.to_numpy()).all()
    mq_T = mq.fold.map(Tk).to_numpy()
    for inp, z, Tcf in (("V0", o.z.to_numpy(), T_cf), ("MQ", mq.z.to_numpy(), mq_T)):
        for cal, p in (("none", ol.sigmoid(z)), ("cross-fit T", ol.sigmoid(z / Tcf)), ("deliver T (in-sample)", ol.sigmoid(z / T_all))):
            rows.append({"section": "metrics", "input": inp, "fold": "pooled", "calibration": cal,
                         "T": np.nan if cal == "none" else (T_all if "deliver" in cal else np.nan),
                         "ece": ol.ece(p, y), "brier": ol.brier(p, y), "nll": nll(p, y),
                         "accuracy": float(((p > 0.5).astype(int) == y).mean()), "n": len(y)})
    for k in range(config.N_FOLDS):          # 每折（交叉拟合）
        m = (o.fold == k).to_numpy()
        for cal, p in (("none", p0), ("cross-fit T", p_cf)):
            rows.append({"section": "metrics_by_fold", "input": "V0", "fold": k, "calibration": cal, "T": Tk[k] if cal != "none" else np.nan,
                         "ece": ol.ece(p[m], y[m]), "brier": ol.brier(p[m], y[m]), "nll": nll(p[m], y[m]),
                         "accuracy": float(((p[m] > 0.5).astype(int) == y[m]).mean()), "n": int(m.sum())})
    cal = pd.DataFrame(rows)
    cal.insert(0, "scheme", sel)
    cal.insert(1, "backbone", bb)

    # 拒判
    ab = []
    keep_all = np.zeros(len(y), bool)
    for k in range(config.N_FOLDS):
        m = (o.fold == k).to_numpy()
        po = ol.sigmoid(o.z[~m] / Tk[k])           # 其余 4 折，用其余 4 折拟合的 T
        dk, rule = ol.choose_delta(po.to_numpy() if hasattr(po, "to_numpy") else po, y[~m])
        cov, acc, keep = ol.abstain_stats(p_cf[m], y[m], dk)
        keep_all[m] = keep
        ab.append({"section": "cross-fit", "fold": k, "T": Tk[k], "delta": dk, "rule": rule, "coverage": cov,
                   "accuracy_non_abstained": acc, "n": int(m.sum()), "n_abstained": int((~keep).sum())})
    cov = float(keep_all.mean())
    acc = float(((p_cf[keep_all] > 0.5).astype(int) == y[keep_all]).mean())
    ab.append({"section": "cross-fit pooled", "fold": "pooled", "T": np.nan, "delta": np.nan, "rule": "per-fold delta",
               "coverage": cov, "accuracy_non_abstained": acc, "n": len(y), "n_abstained": int((~keep_all).sum())})
    d_all, rule_all = ol.choose_delta(p_all, y)
    cov_d, acc_d, keep_d = ol.abstain_stats(p_all, y, d_all)
    ab.append({"section": "deliver", "fold": "all", "T": T_all, "delta": d_all, "rule": rule_all, "coverage": cov_d,
               "accuracy_non_abstained": acc_d, "n": len(y), "n_abstained": int((~keep_d).sum())})
    pmq = ol.sigmoid(mq.z.to_numpy() / T_all)
    c2, a2, k2 = ol.abstain_stats(pmq, y, d_all)
    ab.append({"section": "deliver T, delta on MQ input (supplementary, in-sample)", "fold": "all", "T": T_all, "delta": d_all,
               "rule": rule_all, "coverage": c2, "accuracy_non_abstained": a2, "n": len(y), "n_abstained": int((~k2).sum())})
    curve = []
    for d in ol.DELTAS:
        c, ac, _ = ol.abstain_stats(p_all, y, d)
        curve.append({"section": "curve (deliver T)", "fold": "all", "T": T_all, "delta": float(d), "rule": "", "coverage": c,
                      "accuracy_non_abstained": ac, "n": len(y), "n_abstained": int(round((1 - c) * len(y)))})
    abst = pd.concat([pd.DataFrame(ab), pd.DataFrame(curve)], ignore_index=True)
    abst.insert(0, "scheme", sel)
    abst.insert(1, "backbone", bb)
    ol.osave(cal, "o3_calibration")
    ol.osave(abst, "o3_abstention")
    (ol.PARTS / "o3_deliver.json").write_text(json.dumps({"T": T_all, "delta": d_all, "rule": rule_all, "scheme": sel,
                                                          "backbone": bb}), encoding="utf-8")

    # fig20 可靠性图
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    edges = np.linspace(0, 1, 16)
    for ax, (nm, p) in zip(axes, (("before calibration (T = 1)", p0), (f"after cross-fit temperature scaling", p_cf))):
        conf = np.maximum(p, 1 - p)
        pred = (p > 0.5).astype(int)
        idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, 14)
        xs, ys, ns = [], [], []
        for b in range(15):
            mm = idx == b
            if mm.any():
                xs.append(conf[mm].mean()); ys.append((pred[mm] == y[mm]).mean()); ns.append(int(mm.sum()))
        ax.plot([0.5, 1], [0.5, 1], "--", color="gray", lw=1)
        ax.plot(xs, ys, "o-", color="#c0504d")
        for x_, y_, n_ in zip(xs, ys, ns):
            ax.annotate(str(n_), (x_, y_), textcoords="offset points", xytext=(0, -11), fontsize=6, ha="center")
        ax.set_xlim(0.5, 1.0); ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("mean confidence in bin"); ax.set_ylabel("accuracy in bin")
        ax.set_title(f"{nm}\nECE = {ol.ece(p, y):.4f}, Brier = {ol.brier(p, y):.4f}", fontsize=9)
        ax.grid(alpha=0.3)
    fig.suptitle(f"P18 reliability diagram, {FIG_NAMES[sel]} scheme ({bb}), out-of-fold V0 input, 15 bins (numbers = samples per bin)", fontsize=9, y=1.04)
    common.save_fig(fig, "fig20_reliability")
    # fig21 覆盖率–准确率
    cv = pd.DataFrame(curve)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(cv.coverage, cv.accuracy_non_abstained, "-", color="#4f81bd")
    ax.axhline(0.99, ls="--", color="gray", lw=1)
    ax.plot([cov_d], [acc_d], "o", color="#c0504d")
    ax.annotate(f"deliver δ = {d_all:.3f}\ncoverage {cov_d:.3f}, acc {acc_d:.4f}", (cov_d, acc_d), textcoords="offset points",
                xytext=(15, -35), fontsize=8)
    ax.set_xlabel("coverage (share not abstained)"); ax.set_ylabel("accuracy on non-abstained")
    ax.set_title(f"P18 risk–coverage curve (deliver T = {T_all:.3f}; dashed = target 0.99)", fontsize=9)
    ax.invert_xaxis(); ax.grid(alpha=0.3)
    common.save_fig(fig, "fig21_risk_coverage")
    ol.orun("s26b[o3]", time.perf_counter() - t0)
    with pd.option_context("display.width", 220):
        log(cal.round(4).to_string(index=False))
        log(pd.DataFrame(ab).round(4).to_string(index=False))


# ------------------------------------------------------------------ O4
def job_o4(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t0 = time.perf_counter()
    o, sel, bb = final_oof("V0")
    dev = common.load_dev().set_index("row_id").loc[o.row_id].reset_index()
    T_cf, _ = crossfit(o)
    p = ol.sigmoid(o.z / T_cf)
    y = o.y_true.to_numpy()
    pred = (o.z.to_numpy() > 0).astype(int)
    assert (pred == o.y_pred.to_numpy()).all()
    err = pred != y
    hit = np.array([any(common.mask_tracked(t, False, False)[1]) or any(common.mask_tracked(x, True, False)[1])
                    for t, x in zip(dev.title.astype(str), dev.text.astype(str))])
    keys = list(config.QUOTE_MAP)
    curly = np.array([any(k in t or k in x for k in keys) for t, x in zip(dev.title.astype(str), dev.text.astype(str))])
    length = pd.cut(dev.n_tok.astype(float), [0, 100, 300, 1000, np.inf], right=False,
                    labels=["<100", "100-299", "300-999", ">=1000"]).astype(str).to_numpy()
    dims = {"length (n_tok)": length, "true class": dev.label.astype(str).to_numpy(),
            "hits any V1-V3 mask rule": np.where(hit, "yes", "no"), "contains curly quotes": np.where(curly, "yes", "no")}
    order = {"length (n_tok)": ["<100", "100-299", "300-999", ">=1000"], "true class": ["FAKE", "REAL"],
             "hits any V1-V3 mask rule": ["yes", "no"], "contains curly quotes": ["yes", "no"]}
    rows = []
    for dname, g in dims.items():
        for v in order[dname]:
            m = g == v
            rows.append({"dimension": dname, "group": v, "n": int(m.sum()), "n_errors": int(err[m].sum()),
                         "error_rate": float(err[m].mean()) if m.any() else np.nan,
                         "share_of_errors": float(err[m].sum() / err.sum())})
    rows.append({"dimension": "all", "group": "all", "n": len(y), "n_errors": int(err.sum()), "error_rate": float(err.mean()),
                 "share_of_errors": 1.0})
    eg = pd.DataFrame(rows)
    eg.insert(0, "scheme", sel)
    eg.insert(1, "backbone", bb)
    conf = np.maximum(p, 1 - p)
    idx = np.where(err)[0]
    top = idx[np.argsort(-conf[idx], kind="stable")][:20]
    te = pd.DataFrame({"rank": range(1, len(top) + 1), "row_id": dev.row_id.to_numpy()[top], "true_label": dev.label.to_numpy()[top],
                       "p_fake_calibrated": np.round(p[top], 6), "confidence": np.round(conf[top], 6),
                       "n_tok": dev.n_tok.to_numpy()[top], "hits_mask_rule": hit[top], "curly_quotes": curly[top],
                       "title": dev.title.to_numpy()[top], "text_first_200": [str(s)[:200] for s in dev.text.to_numpy()[top]]})
    ol.osave(eg, "o4_errors_by_group")
    ol.osave(te, "o4_top_errors")
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4), sharey=True)
    for ax, dname in zip(axes, order):
        d = eg[eg.dimension == dname]
        ax.bar(range(len(d)), d.error_rate, color="#c0504d")
        for i, r in enumerate(d.itertuples()):
            ax.text(i, r.error_rate + 0.002, f"{r.n_errors}/{r.n}", ha="center", fontsize=7)
        ax.axhline(err.mean(), ls="--", color="gray", lw=1)
        ax.set_xticks(range(len(d))); ax.set_xticklabels(d.group, fontsize=8)
        ax.set_title(dname, fontsize=9); ax.grid(axis="y", alpha=0.3)
        ax.set_ylim(0, float(eg.error_rate.max()) * 1.18)
    axes[0].set_ylabel("error rate (out-of-fold, V0 input)")
    fig.suptitle(f"P19 error breakdown, {FIG_NAMES[sel]} scheme ({bb}); labels = errors / samples; dashed = overall error rate", fontsize=9)
    common.save_fig(fig, "fig22_error_breakdown")
    ol.orun("s26b[o4]", time.perf_counter() - t0)
    with pd.option_context("display.width", 220, "display.max_colwidth", 60):
        log(eg.round(4).to_string(index=False))
        log(te[["rank", "row_id", "true_label", "p_fake_calibrated", "n_tok", "hits_mask_rule", "curly_quotes", "title"]].to_string(index=False))


# ------------------------------------------------------------------ 最终训练
def job_final(a):
    import torch
    seed = a.seed
    out = ol.MODEL_DIR / f"detector_s{seed}"
    if (out / "model.safetensors").exists():
        return log(out.name, "exists; skipped")
    t0 = time.perf_counter()
    common.verify_splits_md5()
    d3 = json.loads((ol.PARTS / "o3_deliver.json").read_text(encoding="utf-8"))
    sel, bb = final_choice()
    assert (sel, bb) == (d3["scheme"], d3["backbone"])
    spec, pre, model_id = ol.SCHEMES[sel][0], ol.SCHEMES[sel][1], ol.SCHEMES[sel][2]
    spec = ol.MODEL_SPEC[model_id]
    dev = common.load_dev()
    tok = ol.tokenizer(bb)
    if spec == "MIX":
        eq = ol.encode(tok, ol.load_cache(dev, ol.train_key("Q")))
        emq = ol.encode(tok, ol.load_cache(dev, ol.train_key("MQ")))
        seq_fn = lambda e: [x if c else w for x, w, c in zip(eq, emq, ol.mix_choice(seed, e, len(dev)))]
    else:
        s_tr = ol.encode(tok, ol.load_cache(dev, ol.train_key(spec)))
        seq_fn = lambda e: s_tr
    micro, accum = (16, 1)
    if bb != "distil":
        b = json.loads((ol.PARTS / "o2_batch.json").read_text(encoding="utf-8"))
        micro, accum = b["micro"], b["accum"]
    model, hist = ol.train_general(seq_fn, dev["y"].to_numpy(), seed, torch.device("cuda"), tok.pad_token_id,
                                   ol.BACKBONES[bb], micro, accum, log)
    meta = {"name": f"detector_s{seed}", "scheme": sel, "scheme_name": ol.NAMES[sel], "train_text": spec,
            "inference_preprocessing": pre or "none", "truncation": fl.HT, "seed": seed, "base_model": ol.BACKBONES[bb],
            "train_rows": len(dev), "epochs": 3, "lr": 2e-5, "batch": 16, "micro_batch": micro, "grad_accum": accum,
            "temperature": d3["T"], "abstain_delta": d3["delta"], "abstain_rule": d3["rule"],
            "train_loss_by_epoch": [round(h["train_loss"], 4) for h in hist],
            "splits_md5": (config.DATA_DIR / "splits.md5").read_text(encoding="utf-8").strip(), "opt_plan_sha256": ol.plan_sha()}
    fl.save_bert(model, tok, out, meta)
    ol.orun(f"s26b_final[detector_s{seed}]", time.perf_counter() - t0)
    log(f"detector seed {seed}: saved {out}  losses {meta['train_loss_by_epoch']}  ({time.perf_counter() - t0:.0f}s)")


def job_keys(a):
    """RESULTS 第 11 节引用的差值（只读结果表，不训练、不读测试文本）→ o_key_numbers。"""
    c = common.read_csv(ol.OPT_DIR / "o_confirm.csv")
    m = c[c.seed == "mean"].drop_duplicates(["model", "input"]).set_index(["model", "input"])["accuracy"].astype(float)
    f3 = common.read_csv(config.OUT_DIR / "final" / "f3_confirm.csv")
    f = f3[f3.seed == "mean"].set_index(["model", "test_text"])["accuracy"].astype(float)
    ft = common.read_csv(config.TABLE_DIR / "final_test.csv").set_index("name")["accuracy"].astype(float)
    s = common.read_csv(ol.OPT_DIR / "o1_summary.csv")
    s = s[s.backbone == "distil"].set_index(["scheme", "input"])["accuracy_mean"].astype(float)
    cal = common.read_csv(ol.OPT_DIR / "o3_calibration.csv")
    pe = cal[(cal.section == "metrics") & (cal.input == "V0")].set_index("calibration")["ece"].astype(float)
    rows = [
        ("test: DETECTOR V0 - FINAL_LR", m[("DETECTOR", "V0")] - ft["FINAL_LR"], "o_confirm, final_test"),
        ("test: DETECTOR V0 - STD V0 (F3)", m[("DETECTOR", "V0")] - f[("STD", "V0")], "o_confirm, f3_confirm"),
        ("test: DETECTOR V0 - ROBUST on V0 input (F3 ROBUST/V4)", m[("DETECTOR", "V0")] - f[("ROBUST", "V4")], "o_confirm, f3_confirm"),
        ("test: DETECTOR MQ - STD on V4 (F3; V4 and MQ give identical token ids)", m[("DETECTOR", "MQ")] - f[("STD", "V4")], "o_confirm, f3_confirm"),
        ("test: DETECTOR MQ - FINAL_LR on V4 test", m[("DETECTOR", "MQ")] - ft["FINAL_LR_on_V4_test"], "o_confirm, final_test"),
        ("test: DETECTOR M - STD M", m[("DETECTOR", "M")] - m[("STD", "M")], "o_confirm"),
        ("test: DETECTOR M - ROBUST M", m[("DETECTOR", "M")] - m[("ROBUST", "M")], "o_confirm"),
        ("test: STD V0 (F3) - STD Q", f[("STD", "V0")] - m[("STD", "Q")], "f3_confirm, o_confirm"),
        ("test: DETECTOR V0 - DETECTOR MQ", m[("DETECTOR", "V0")] - m[("DETECTOR", "MQ")], "o_confirm"),
        ("CV: P6 MQ - P1 MQ", s[("P6", "MQ")] - s[("P1", "MQ")], "o1_summary"),
        ("CV: P6 V0 - P1 V0", s[("P6", "V0")] - s[("P1", "V0")], "o1_summary"),
        ("CV: P6 V0 - P4 V0", s[("P6", "V0")] - s[("P4", "V0")], "o1_summary"),
        ("CV: P6 V0 - P6 MQ", s[("P6", "V0")] - s[("P6", "MQ")], "o1_summary"),
        ("O3: ECE before - after (cross-fit), V0", pe["none"] - pe["cross-fit T"], "o3_calibration"),
    ]
    out = pd.DataFrame(rows, columns=["name", "value", "source_tables"])
    out["value"] = out["value"].astype(float).round(4)
    ol.osave(out, "o_key_numbers")
    log(out.to_string(index=False))


def job_examples(a):
    """演示示例（deliver/examples.json）补充 detector 的结果；v2 的 f4_examples 不改动，本轮结果写 o_examples。"""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "deliver"))
    from predict import Predictor
    p = Path(__file__).resolve().parent.parent / "deliver" / "examples.json"
    ex = json.loads(p.read_text(encoding="utf-8"))
    df = pd.DataFrame({"title": [e["title"] for e in ex], "text": [e["text"] for e in ex]})
    det, std = Predictor("detector"), Predictor("std")
    pd_, ps = det.p_fake(df), std.p_fake(df)
    lab = det.labels(pd_)
    rows = []
    for e, a_, l_, b_ in zip(ex, pd_, lab, ps):
        base = e["note"].split(" DETECTOR:")[0]
        e["note"] = f"{base} DETECTOR: {l_} (calibrated P(FAKE) = {a_:.3f})."
        rows.append({"example": e["name"], "true_label": e["true_label"], "detector_label": l_,
                     "detector_p_fake": round(float(a_), 6), "std_p_fake": round(float(b_), 6)})
    p.write_text(json.dumps(ex, ensure_ascii=False, indent=2), encoding="utf-8")
    out = pd.DataFrame(rows)
    ol.osave(out, "o_examples")
    log(out.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=["o2", "o3", "o4", "final", "keys", "examples"])
    ap.add_argument("--seed", type=int, choices=[42, 43, 44])
    a = ap.parse_args()
    globals()[f"job_{a.job}"](a)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
