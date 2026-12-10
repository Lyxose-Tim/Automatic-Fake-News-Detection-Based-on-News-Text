# -*- coding: utf-8 -*-
"""X1 跨来源评估（ISOT Fake News Dataset；只评估、不训练、不改模型与交付参数）。不调用 load_test()。CUMCM 环境。
  --job prep      来源核对、清洗（A2 规则：删空正文、按 text_norm 内部去重）、与本项目数据去重（只做哈希比对）、
                  按"类别 × 年份"分层抽样（每类最多 3000 条，seed 42）、捷径线索命中率（与 eda_cues 口径相同）
                  → x1_provenance、x1_dedup、x1_sample、x1_cues（不看任何模型预测）
  --job predict   （ext_plan.md 写好并记录哈希之后）各模型按自己的交付管线在 4 种输入形式上预测
  --job assemble  指标、McNemar、分组、校准、预设解读；fig23、fig24
外部数据只放在 external/，不进快照与交付包；本脚本输出的表只含 id 与统计量，不含正文。
"""
import os
import sys
import json
import time
import hashlib
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import config
import common

EXT_OUT = config.OUT_DIR / "ext"
PARTS = config.OUT_DIR / "x_parts"
ISOT_DIR = Path(__file__).resolve().parent.parent / "external" / "isot"
FILES = {"REAL": "True.csv", "FAKE": "Fake.csv"}
EXPECTED = {"REAL": 21417, "FAKE": 23481}
COLS = ["title", "text", "subject", "date"]
PER_CLASS, SEED = 3000, 42
FORMS = ("V0", "Q", "M", "MQ")
# 补充诊断（不属于 V1–V3 掩码规则，M 不会删除它们）
EXTRA_CUES = [("ISOT", "dateline (Reuters) -", r"^[^\n]{0,80}\(Reuters\)\s*-", "text"),
              ("ISOT", "image credit (Featured image / Photo by / via Getty)", r"(?i)featured image|photo by|getty images", "title+text"),
              ("ISOT", "embedded tweet marker (pic.twitter.com / @handle)", r"pic\.twitter\.com|(?<!\w)@\w{2,15}\b", "title+text"),
              ("ISOT", "apostrophe dropped (e.g. 'couldn t', 'don t')",
               r"\b(?:couldn|don|doesn|didn|isn|wasn|can|won|aren|wouldn|shouldn|haven|hasn)\s+t\b", "title+text")]


def xsave(df, name):
    EXT_OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(EXT_OUT / f"{name}.csv", index=False, encoding="utf-8", lineterminator="\n")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def load_isot():
    dfs = []
    for lab, fn in FILES.items():
        d = pd.read_csv(ISOT_DIR / fn, keep_default_na=False, encoding="utf-8")
        d.insert(0, "ext_id", [f"{lab[0]}{i:05d}" for i in range(len(d))])
        d["label"] = lab
        dfs.append(d)
    return dfs


def year_of(s):
    t = pd.to_datetime(pd.Series(s).str.strip(), errors="coerce", format="mixed")
    return t.dt.year.map(lambda y: "unknown" if pd.isna(y) else str(int(y)))


def cue_table(df, label_col="label"):
    from s01_clean import cue_rules
    both = df["title"] + "\n" + df["text"]
    isF = (df[label_col] == "FAKE").to_numpy()
    rows = []
    for g, name, pat, where in cue_rules() + EXTRA_CUES:
        src = df["text"] if where == "text" else both
        m = src.str.contains(pat, regex=True).to_numpy()
        rows.append({"group": g, "rule": name, "applies_to": where, "rate_fake": round(m[isF].mean(), 4),
                     "rate_real": round(m[~isF].mean(), 4), "n_fake": int(m[isF].sum()), "n_real": int(m[~isF].sum())})
    return pd.DataFrame(rows)


def job_prep():
    from s01_clean import norm
    t0 = time.perf_counter()
    PARTS.mkdir(parents=True, exist_ok=True)
    prov = []
    real, fake = load_isot()
    for lab, d in (("REAL", real), ("FAKE", fake)):
        p = ISOT_DIR / FILES[lab]
        prov.append({"item": f"file {FILES[lab]}", "value": sha256(p), "note": f"{p.stat().st_size} bytes; SHA256"})
        prov.append({"item": f"rows {FILES[lab]}", "value": len(d), "note": f"expected {EXPECTED[lab]}; match {len(d) == EXPECTED[lab]}"})
        prov.append({"item": f"columns {FILES[lab]}", "value": ",".join(c for c in d.columns if c not in ("ext_id", "label")),
                     "note": f"expected {','.join(COLS)}; match {list(d.columns[1:5]) == COLS}"})
        assert len(d) == EXPECTED[lab] and list(d.columns[1:5]) == COLS
    pd.DataFrame(prov).to_csv(PARTS / "x1_provenance_local.csv", index=False, encoding="utf-8")   # 并入 x1_provenance
    df = pd.concat([real, fake], ignore_index=True)
    df["text_norm"] = df["text"].map(norm)
    df["title_norm"] = df["title"].map(norm)
    rows = []

    def log(step, before, d):
        for lab in ("REAL", "FAKE"):
            rows.append({"step": step, "label": lab, "removed": int((before.label == lab).sum() - (d.label == lab).sum()),
                         "remaining": int((d.label == lab).sum())})
    rows += [{"step": "raw", "label": lab, "removed": 0, "remaining": int((df.label == lab).sum())} for lab in ("REAL", "FAKE")]
    d1 = df[df.text_norm.str.len() > 0]
    log("1 drop empty text (A2)", df, d1)
    conflict = d1.groupby("text_norm")["label"].transform("nunique") > 1
    d2 = d1[~conflict]
    log("2 drop texts appearing under both labels (all copies)", d1, d2)
    d3 = d2[~d2.text_norm.duplicated(keep="first")]
    log("3 internal dedup by text_norm (keep first)", d2, d3)
    own = common.read_csv(config.DATA_DIR / "news_clean.csv")     # 6058 条（含测试行），只取哈希键，不做预测
    k300 = set(own["text"].map(norm).str[:300])
    kt = set(t for t in own["title"].map(norm) if t)
    hit300 = d3.text_norm.str[:300].isin(k300)
    hitt = d3.title_norm.isin(kt) & (d3.title_norm.str.len() > 0)
    d4 = d3[~(hit300 | hitt)]
    log("4 cross-dataset dedup vs news_clean (text_norm[:300] or title_norm)", d3, d4)
    for lab in ("REAL", "FAKE"):
        m = d3.label == lab
        rows.append({"step": "4a   of which: text_norm[:300] match", "label": lab, "removed": int((hit300 & m).sum()), "remaining": np.nan})
        rows.append({"step": "4b   of which: title_norm match", "label": lab, "removed": int((hitt & m).sum()), "remaining": np.nan})
        rows.append({"step": "4c   of which: both", "label": lab, "removed": int((hit300 & hitt & m).sum()), "remaining": np.nan})
    dd = pd.DataFrame(rows)
    xsave(dd, "x1_dedup")
    vc = d4.label.value_counts()
    assert vc.min() >= 300, f"STOP: a class has fewer than 300 rows after dedup: {vc.to_dict()}"
    d4 = d4.copy()
    d4["year"] = year_of(d4["date"]).to_numpy()
    # 分层抽样：每类按年份比例分配（最大余数法），层内 df.sample(random_state=42)
    picks, alloc = [], []
    for lab in ("REAL", "FAKE"):
        g = d4[d4.label == lab]
        n = min(PER_CLASS, len(g))
        cnt = g.year.value_counts().sort_index()
        q = cnt / cnt.sum() * n
        base = np.floor(q).astype(int)
        rem = n - base.sum()
        order = (q - base).sort_values(ascending=False, kind="stable").index[:rem]
        base.loc[order] += 1
        for y, k in base.items():
            if k > 0:
                picks.append(g[g.year == y].sample(int(k), random_state=SEED))
            alloc.append({"label": lab, "year": y, "available": int(cnt[y]), "sampled": int(k)})
    s = pd.concat(picks).sort_values("ext_id").reset_index(drop=True)
    s["stratum"] = s["label"] + "|" + s["year"]
    xsave(s[["ext_id", "label", "year", "subject", "stratum"]], "x1_sample")
    xsave(pd.DataFrame(alloc), "x1_strata")
    s[["ext_id", "title", "text", "label", "subject", "year"]].to_csv(PARTS / "sample_text.csv", index=False, encoding="utf-8")
    cues = pd.concat([cue_table(s).assign(text_form="V0 (original)"),
                      cue_table(common.masked_df(s, "M")).assign(text_form="M (after masking; residual)")], ignore_index=True)
    xsave(cues, "x1_cues")
    print(dd.to_string(index=False))
    print(pd.DataFrame(alloc).to_string(index=False))
    print(cues[(cues.rate_fake > 0.1) | (cues.rate_real > 0.1)].to_string(index=False))
    print(f"prep done in {time.perf_counter() - t0:.0f}s")


MODELS = [("DETECTOR", 42), ("DETECTOR", 43), ("DETECTOR", 44), ("STD", 42), ("ROBUST", 42), ("LR", "-")]


def job_predict():
    """每个模型按自己的交付管线：DETECTOR = Q 预处理 + 温度 T（δ 拒判）；STD = 无预处理；ROBUST = V4 预处理；LR = FINAL_LR。"""
    import torch
    import joblib
    import final_lib as fl
    import opt_lib as ol
    plan = EXT_OUT / "ext_plan.md"
    assert plan.exists(), "ext_plan.md must be written before any prediction"
    rec = (config.LOG_DIR / "ext_plan.sha256").read_text(encoding="utf-8").split()[0]
    assert sha256(plan).upper() == rec.upper(), "ext_plan.md changed after its SHA256 was recorded"
    t0 = time.perf_counter()
    s = common.read_csv(PARTS / "sample_text.csv")
    ids = common.read_csv(EXT_OUT / "x1_sample.csv")
    assert (s.ext_id.to_numpy() == ids.ext_id.to_numpy()).all()
    y = (s.label == "FAKE").astype(int).to_numpy()
    forms = {f: common.masked_df(s, f) for f in FORMS}
    dv = torch.device("cuda")
    out = []

    def add(model, seed, form, z=None, p=None, T=None, delta=None):
        p_raw = ol.sigmoid(z) if z is not None else p
        p_cal = ol.sigmoid(z / T) if T else p_raw
        d = pd.DataFrame({"ext_id": s.ext_id, "model": model, "seed": seed, "input": form, "y_true": y,
                          "p_raw": np.round(p_raw, 8), "p_fake": np.round(p_cal, 8), "y_pred": (p_cal > 0.5).astype(int)})
        if delta is not None:
            d["abstain"] = (np.abs(p_cal - 0.5) <= delta).astype(int)
        out.append(d)
        print(f"  {model} s{seed} {form}: acc {(d.y_pred == y).mean():.4f}", flush=True)

    for seed in (42, 43, 44):
        m, tok, meta = fl.load_bert(ol.MODEL_DIR / f"detector_s{seed}", dv)
        pre = None if meta["inference_preprocessing"] == "none" else meta["inference_preprocessing"]
        for f in FORMS:
            x = ol.encode(tok, common.masked_df(forms[f], pre) if pre else forms[f])
            add("DETECTOR", seed, f, z=ol.z_of(fl.predict_logits(m, x, tok.pad_token_id, dv)),
                T=float(meta["temperature"]), delta=float(meta["abstain_delta"]))
        del m
        torch.cuda.empty_cache()
    for name, kind, pre in (("STD", "std", None), ("ROBUST", "robust", "V4")):
        m, tok, _ = fl.load_bert(fl.MODEL_DIR / f"{kind}_s42", dv)
        for f in FORMS:
            x = ol.encode(tok, common.masked_df(forms[f], pre) if pre else forms[f])
            add(name, 42, f, z=ol.z_of(fl.predict_logits(m, x, tok.pad_token_id, dv)))
        del m
        torch.cuda.empty_cache()
    lr = joblib.load(fl.MODEL_DIR / "lr_final.joblib")
    for f in FORMS:
        add("LR", "-", f, z=fl.lr_decision(lr, forms[f]))
    pd.concat(out, ignore_index=True).to_csv(PARTS / "x1_predictions.csv", index=False, encoding="utf-8")
    print(f"predict done in {time.perf_counter() - t0:.0f}s")


def metrics_row(y, pred, p):
    m = common.compute_metrics(y, pred, p)
    lo, hi = common.bootstrap_ci(y, pred)
    rec_real = float(((pred == 0) & (y == 0)).sum() / max(1, (y == 0).sum()))
    return {"accuracy": m["accuracy"], "acc_ci_low": lo, "acc_ci_high": hi, "f1_macro": m["f1_macro"],
            "recall_fake": m["recall_fake"], "recall_real": rec_real, "roc_auc": m["roc_auc"], "n": len(y),
            "n_errors": int((pred != y).sum())}


def job_assemble():
    import opt_lib as ol
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pr = common.read_csv(PARTS / "x1_predictions.csv")
    pr["seed"] = pr["seed"].astype(str)
    s = common.read_csv(PARTS / "sample_text.csv")
    meta = common.read_csv(EXT_OUT / "x1_sample.csv").set_index("ext_id")
    rows, cal = [], []
    for (mname, seed, f), d in pr.groupby(["model", "seed", "input"], sort=False):
        y, pred, p = d.y_true.to_numpy(), d.y_pred.to_numpy(), d.p_fake.to_numpy()
        rows.append({"model": mname, "seed": seed, "input": f, **metrics_row(y, pred, p)})
        if mname == "DETECTOR":
            keep = pd.to_numeric(d.abstain).to_numpy() == 0     # 该列在非 DETECTOR 行为空，读入时可能被分块推断为字符串
            cal.append({"model": mname, "seed": seed, "input": f, "ece_raw": ol.ece(d.p_raw, y), "ece_calibrated": ol.ece(p, y),
                        "brier_raw": ol.brier(d.p_raw, y), "brier_calibrated": ol.brier(p, y), "coverage": float(keep.mean()),
                        "accuracy_non_abstained": float((pred[keep] == y[keep]).mean()), "n_abstained": int((~keep).sum())})
    res = pd.DataFrame(rows)
    agg = []
    for (mname, f), d in res[res.model == "DETECTOR"].groupby(["model", "input"], sort=False):
        a, sd = {"model": mname, "seed": "mean", "input": f}, {"model": mname, "seed": "std", "input": f}
        for c in ["accuracy", "f1_macro", "recall_fake", "recall_real", "roc_auc", "n_errors"]:
            a[c], sd[c] = d[c].mean(), d[c].std(ddof=1)
        agg += [a, sd]
    res = pd.concat([res, pd.DataFrame(agg)], ignore_index=True)
    calt = pd.DataFrame(cal)
    ca = []
    for f, d in calt.groupby("input", sort=False):
        a, sd = {"model": "DETECTOR", "seed": "mean", "input": f}, {"model": "DETECTOR", "seed": "std", "input": f}
        for c in calt.columns[3:]:
            a[c], sd[c] = d[c].mean(), d[c].std(ddof=1)
        ca += [a, sd]
    calt = pd.concat([calt, pd.DataFrame(ca)], ignore_index=True)
    # McNemar（种子 42；同一输入形式下两两比较）
    key = {"DETECTOR": "42", "STD": "42", "ROBUST": "42", "LR": "-"}
    mc = []
    names = list(key)
    for f in FORMS:
        P = {n: pr[(pr.model == n) & (pr.seed == key[n]) & (pr.input == f)].set_index("ext_id").loc[s.ext_id] for n in names}
        y = P["DETECTOR"].y_true.to_numpy()
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = P[names[i]].y_pred.to_numpy(), P[names[j]].y_pred.to_numpy()
                ca_, cb_ = a == y, b == y
                mc.append({"input": f, "model_a": names[i], "model_b": names[j], "acc_a": float(ca_.mean()), "acc_b": float(cb_.mean()),
                           "a_right_b_wrong": int((ca_ & ~cb_).sum()), "a_wrong_b_right": int((~ca_ & cb_).sum()),
                           "mcnemar_p": common.mcnemar_p(y, a, b)})
    mct = pd.DataFrame(mc)
    # 分组：年份、subject；补充：FAKE 内按未掩码线索（图片署名、撇号丢失）分组
    import re
    from_cue = dict((c[1], c[2]) for c in EXTRA_CUES)
    both = s.title + "\n" + s.text
    grp = {"year": s.year.astype(str).to_numpy(), "subject": s.subject.to_numpy(),
           "FAKE only: image credit": np.where(s.label == "FAKE", np.where(both.str.contains(from_cue["image credit (Featured image / Photo by / via Getty)"], regex=True), "yes", "no"), None),
           "FAKE only: apostrophe dropped": np.where(s.label == "FAKE", np.where(both.str.contains(from_cue["apostrophe dropped (e.g. 'couldn t', 'don t')"], regex=True), "yes", "no"), None)}
    gb = []
    for (mname, seed, f), d in pr.groupby(["model", "seed", "input"], sort=False):
        if mname == "DETECTOR" and seed != "42":
            continue
        d = d.set_index("ext_id").loc[s.ext_id]
        ok = (d.y_pred.to_numpy() == d.y_true.to_numpy())
        for gname, g in grp.items():
            for v in pd.unique(pd.Series(g).dropna()):
                m_ = g == v
                gb.append({"model": mname, "seed": seed, "input": f, "group_type": gname, "group": v, "n": int(m_.sum()),
                           "n_fake": int((s.label[m_] == "FAKE").sum()), "accuracy": float(ok[m_].mean())})
    gbt = pd.DataFrame(gb)
    # 预设解读
    cues = common.read_csv(EXT_OUT / "x1_cues.csv")
    c0 = cues[cues.text_form.str.startswith("V0")]
    flagged = c0[(c0.rate_fake > 0.9) | (c0.rate_real > 0.9)]
    r = mct[(mct.input == "MQ") & (mct.model_a == "DETECTOR") & (mct.model_b == "STD")].iloc[0]
    robust = bool(r.mcnemar_p < 0.05 and r.acc_a > r.acc_b)
    interp = pd.DataFrame([
        {"rule": "V0 flag: any mask-rule hit rate > 0.90 in a class", "result": "V0 results flagged as possibly source-shortcut driven" if len(flagged) else "no flag",
         "detail": "; ".join(f"{x.rule}: FAKE {x.rate_fake}, REAL {x.rate_real}" for x in flagged.itertuples())},
        {"rule": "detector more robust across sources: MQ, detector vs STD (seed 42) McNemar p < 0.05 and higher accuracy",
         "result": "holds" if robust else "does not hold",
         "detail": f"acc detector {r.acc_a:.4f}, STD {r.acc_b:.4f}, p = {r.mcnemar_p:.3g}"}])
    for n_, t_ in (("x1_results", res), ("x1_calibration", calt), ("x1_mcnemar", mct), ("x1_by_group", gbt), ("x1_interpretation", interp)):
        xsave(t_, n_)
    # 图
    order = [("DETECTOR", "mean"), ("STD", "42"), ("ROBUST", "42"), ("LR", "-")]
    cols = {"V0": "#4f81bd", "Q": "#9dc3e6", "M": "#f4b183", "MQ": "#c0504d"}
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.2
    lo = 1
    for j, f in enumerate(FORMS):
        vals, errs = [], []
        for mname, sd in order:
            vals.append(float(res[(res.model == mname) & (res.seed == sd) & (res.input == f)].accuracy.iloc[0]))
            errs.append(float(res[(res.model == mname) & (res.seed == "std") & (res.input == f)].accuracy.iloc[0]) if mname == "DETECTOR" else 0)
        x = np.arange(len(order)) + (j - 1.5) * w
        ax.bar(x, vals, w, yerr=errs, capsize=2, color=cols[f], label=f"input {f}")
        for xi, v, e_ in zip(x, vals, errs):
            ax.text(xi, v + e_ + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
        lo = min(lo, min(vals))
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(["DETECTOR\n(mean of 3 seeds)", "STD (seed 42)", "ROBUST (seed 42)", "FINAL_LR"], fontsize=8)
    ax.set_ylim(max(0, lo - 0.1), 1.05)
    ax.set_ylabel("accuracy on ISOT sample (n = 6000)")
    ax.set_title("P21 cross-source evaluation (ISOT; evaluation only, no training). V0 may be shortcut-driven: (Reuters) in 99% of REAL", fontsize=8.5)
    ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)
    ax.grid(axis="y", alpha=0.3)
    common.save_fig(fig, "fig23_external_stress")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 2]})
    for ax, gname in zip(axes, ["year", "subject"]):
        d = gbt[(gbt.group_type == gname) & (gbt.input == "MQ")]
        gs = sorted(d.group.unique(), key=lambda v: (d[d.group == v].n_fake.iloc[0] > 0, v))
        x = np.arange(len(gs))
        for k, (mname, col) in enumerate((("DETECTOR", "#c0504d"), ("STD", "#9dc3e6"), ("ROBUST", "#f4b183"), ("LR", "#4f81bd"))):
            v = [float(d[(d.model == mname) & (d.group == g)].accuracy.iloc[0]) for g in gs]
            ax.bar(x + (k - 1.5) * 0.2, v, 0.2, color=col, label=mname)
        ns = [int(d[d.group == g].n.iloc[0]) for g in gs]
        ax.set_xticks(x)
        cls = {g: ("REAL" if d[d.group == g].n_fake.iloc[0] == 0 else "FAKE") for g in gs}
        ax.set_xticklabels([f"{g}\n(n={n_})" + (f"\n{cls[g]}" if gname == "subject" else "") for g, n_ in zip(gs, ns)],
                           fontsize=7, rotation=0)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"MQ input, accuracy by {gname}" + (" (ISOT subjects are class-specific)" if gname == "subject" else ""), fontsize=9)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("accuracy (seed 42)")
    axes[1].legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.3, -0.2), frameon=False)
    common.save_fig(fig, "fig24_external_by_group")
    with pd.option_context("display.width", 250):
        print(res.round(4).to_string(index=False))
        print(calt.round(4).to_string(index=False))
        print(mct.round(5).to_string(index=False))
        print(interp.to_string(index=False))


def job_seeds():
    """Y1（事后、描述性）：STD、ROBUST 的种子 43、44 按与 X1 完全相同的样本与管线预测；与 X1 的种子 42 合并后
    报告 3 个种子的均值 ± SD，以及 MQ 输入上 DETECTOR 3 个种子 × STD 3 个种子的 9 对精确 McNemar 检验。不改变 X1 的结论。"""
    import torch
    import final_lib as fl
    import opt_lib as ol
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = common.read_csv(PARTS / "sample_text.csv")
    y = (s.label == "FAKE").astype(int).to_numpy()
    pp = PARTS / "x1b_predictions.csv"
    if not pp.exists():
        forms = {f: common.masked_df(s, f) for f in FORMS}
        dv = torch.device("cuda")
        out = []
        for name, kind, pre in (("STD", "std", None), ("ROBUST", "robust", "V4")):
            for seed in (43, 44):
                m, tok, _ = fl.load_bert(fl.MODEL_DIR / f"{kind}_s{seed}", dv)
                for f in FORMS:
                    x = ol.encode(tok, common.masked_df(forms[f], pre) if pre else forms[f])
                    p = ol.sigmoid(ol.z_of(fl.predict_logits(m, x, tok.pad_token_id, dv)))
                    out.append(pd.DataFrame({"ext_id": s.ext_id, "model": name, "seed": str(seed), "input": f, "y_true": y,
                                             "p_fake": np.round(p, 8), "y_pred": (p > 0.5).astype(int)}))
                    print(f"  {name} s{seed} {f}: acc {(out[-1].y_pred == y).mean():.4f}", flush=True)
                del m
                torch.cuda.empty_cache()
        pd.concat(out, ignore_index=True).to_csv(pp, index=False, encoding="utf-8")
    p1 = common.read_csv(PARTS / "x1_predictions.csv")
    p1["seed"] = p1["seed"].astype(str)
    pb = common.read_csv(pp)
    pb["seed"] = pb["seed"].astype(str)
    allp = pd.concat([p1[p1.model.isin(["DETECTOR", "STD", "ROBUST"])][pb.columns], pb], ignore_index=True)
    rows = []
    for (mname, seed, f), d in allp.groupby(["model", "seed", "input"], sort=False):
        d = d.set_index("ext_id").loc[s.ext_id]
        rows.append({"model": mname, "seed": seed, "input": f, **metrics_row(d.y_true.to_numpy(), d.y_pred.to_numpy(), d.p_fake.to_numpy())})
    res = pd.DataFrame(rows)
    agg = []
    for (mname, f), d in res.groupby(["model", "input"], sort=False):
        a, sd = {"model": mname, "seed": "mean", "input": f}, {"model": mname, "seed": "std", "input": f}
        for c in ["accuracy", "f1_macro", "recall_fake", "recall_real", "roc_auc", "n_errors"]:
            a[c], sd[c] = d[c].mean(), d[c].std(ddof=1)
        agg += [a, sd]
    res = pd.concat([res, pd.DataFrame(agg)], ignore_index=True)
    mc = []
    get = lambda mname, seed, f: allp[(allp.model == mname) & (allp.seed == seed) & (allp.input == f)].set_index("ext_id").loc[s.ext_id]
    for f in ("MQ",):
        for sd_ in ("42", "43", "44"):
            for ss in ("42", "43", "44"):
                a, b = get("DETECTOR", sd_, f), get("STD", ss, f)
                ca_, cb_ = a.y_pred.to_numpy() == y, b.y_pred.to_numpy() == y
                p = common.mcnemar_p(y, a.y_pred.to_numpy(), b.y_pred.to_numpy())
                mc.append({"input": f, "detector_seed": sd_, "std_seed": ss, "acc_detector": float(ca_.mean()), "acc_std": float(cb_.mean()),
                           "detector_right_std_wrong": int((ca_ & ~cb_).sum()), "detector_wrong_std_right": int((~ca_ & cb_).sum()),
                           "mcnemar_p": p, "detector_higher": bool(ca_.mean() > cb_.mean()), "significant_0.05": bool(p < 0.05)})
    mct = pd.DataFrame(mc)
    mean = res[res.seed == "mean"].set_index(["model", "input"])["accuracy"]
    robust = bool(mean[("DETECTOR", "MQ")] > mean[("STD", "MQ")] and mct.detector_higher.all())
    mct["rule_seed_level"] = ("seed-level robust: detector seed mean > STD seed mean and detector higher in all 9 pairs"
                              if robust else "not seed-level robust: overlap between seeds")
    xsave(res, "x1b_seed_results")
    xsave(mct, "x1b_seed_mcnemar")
    # fig25：各模型 3 个种子的点图加均值（4 种输入）；FINAL_LR 无种子，画虚线参考
    lr = p1[p1.model == "LR"]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.6), sharey=True)
    cols = {"DETECTOR": "#c0504d", "STD": "#9dc3e6", "ROBUST": "#f4b183"}
    for ax, f in zip(axes, FORMS):
        for k, mname in enumerate(cols):
            d = res[(res.model == mname) & (res.input == f) & res.seed.isin(["42", "43", "44"])]
            off = {"42": -0.12, "43": 0.0, "44": 0.12}
            ax.scatter([k + off[x_] for x_ in d.seed], d.accuracy, color=cols[mname], edgecolor="k", s=36, zorder=3)
            for _, r in d.iterrows():
                ax.annotate(r.seed, (k + off[r.seed], r.accuracy), xytext=(0, 5), textcoords="offset points", fontsize=6, ha="center")
            ax.hlines(mean[(mname, f)], k - 0.25, k + 0.25, color="k", lw=2)
        la = float((lr[lr.input == f].y_pred == lr[lr.input == f].y_true).mean())
        ax.axhline(la, ls="--", color="#4f81bd", lw=1)
        ax.text(2.45, la + 0.004, "FINAL_LR", fontsize=6.5, color="#4f81bd", ha="right")
        ax.set_xticks(range(3)); ax.set_xticklabels(list(cols), fontsize=8)
        ax.set_title(f"input {f}", fontsize=9); ax.grid(axis="y", alpha=0.3); ax.set_xlim(-0.5, 2.5)
    axes[0].set_ylabel("accuracy on ISOT sample (n = 6000)")
    fig.suptitle("P23 seed-level view of the external evaluation: dots = seeds 42 / 43 / 44, black bar = mean (post hoc, descriptive)", fontsize=9)
    common.save_fig(fig, "fig25_external_seeds")
    with pd.option_context("display.width", 250):
        print(res[res.input.isin(["V0", "MQ"])][["model", "seed", "input", "accuracy", "recall_fake", "recall_real", "roc_auc"]].round(4).to_string(index=False))
        print(mct.round(5).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=["prep", "predict", "assemble", "seeds"])
    a = ap.parse_args()
    globals()[f"job_{a.job}"]()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
