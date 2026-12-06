# -*- coding: utf-8 -*-
"""Z 阶段（BERT 部分，CUMCM 环境）。预注册计划：outputs/plan_fill/z_plan.md。本脚本不调用 load_test()。
  --job z1train --model std|detector        开发集第 1–4 折训练（种子 42），权重存 outputs/plan_fill/models/
  --job z1ig --model std|detector           第 0 折全部样本的积分梯度 → plan_fill/z1_parts/ig_{model}.csv
  --job z1lr                                FINAL_LR（第 1–4 折训练）的线性 SHAP 占比（参考）
  --job z1shap                              SHAP Partition 与 IG 的 Spearman 相关（10 篇，detector）
  --job z1test                              汇总、Wilcoxon 判定 → z1_attr_share、z1_attr_test、fig29
  --job z1examples                          交付 detector 的 6 个示例热力图 → z1_examples、fig30
  --job z3cv --model std|detector --fold k  主题划分第 k 折训练与折外预测 → plan_fill/z3_parts/bert_{model}_f{k}_oof.csv
"""
from __future__ import annotations

import os
import re
import sys
import json
import time
import hashlib
import argparse
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["USE_HUB_KERNELS"] = "NO"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import config
import common
import final_lib as fl
import opt_lib as ol

PF = config.OUT_DIR / "plan_fill"
MODELS = PF / "models"
Z1P = PF / "z1_parts"
Z3P = PF / "z3_parts"
SEED = 42
STEPS = 50
CHUNK = 10
QUOTES = set("“”‘’\"'")


def log(*a):
    print(*a, flush=True)


def zsave(df, name):
    PF.mkdir(parents=True, exist_ok=True)
    df.to_csv(PF / f"{name}.csv", index=False, encoding="utf-8", lineterminator="\n")


def zrun(stage, seconds):
    p = PF / "z_runtime.csv"
    row = pd.DataFrame([{"stage": stage, "seconds": round(float(seconds), 1),
                         "finished_at": pd.Timestamp.now().isoformat(timespec="seconds"), "python": sys.version.split()[0]}])
    if p.exists():
        old = common.read_csv(p)
        row = pd.concat([old[old.stage != stage], row], ignore_index=True)
    zsave(row, "z_runtime")


def check_plan():
    line = (config.LOG_DIR / "z_plan.sha256").read_text(encoding="utf-8").split()
    assert line[0] == hashlib.sha256((PF / "z_plan.md").read_bytes()).hexdigest(), "z_plan.md changed"


# ------------------------------------------------------------------ 训练（与 s26 job_cv 相同的配方）
def train_model(model_id, tr, tok, dv):
    """model_id: std = T3 配方（V0 训练）；detector = P6 配方（每 epoch 每篇以 p = 0.5 取 Q(V0) 或 MQ）。"""
    if model_id == "detector":
        eq = ol.encode(tok, ol.load_cache(tr, ol.train_key("Q")))
        emq = ol.encode(tok, ol.load_cache(tr, ol.train_key("MQ")))
        seq_fn = lambda e: [a if c else b for a, b, c in zip(eq, emq, ol.mix_choice(SEED, e, len(tr)))]
    else:
        s_tr = ol.encode(tok, ol.load_cache(tr, ol.train_key("V0")))
        seq_fn = lambda e: s_tr
    return ol.train_general(seq_fn, tr["y"].to_numpy(), SEED, dv, tok.pad_token_id, ol.BACKBONES["distil"], 16, 1, log)


def infer_df(model_id, df, form="V0"):
    """推理输入：std 用原样输入；detector 先统一引号（Q）。form = V0 / MQ（输入形式）。"""
    d = common.masked_df(df, form)
    return common.masked_df(d, "Q") if model_id == "detector" else d


def job_z1train(a):
    import torch
    check_plan()
    t0 = time.perf_counter()
    common.verify_splits_md5()
    dev = common.load_dev()
    tr = dev[dev.cv_fold != 0].reset_index(drop=True)
    tok = ol.tokenizer("distil")
    dv = torch.device("cuda")
    model, hist = train_model(a.model, tr, tok, dv)
    fl.save_bert(model, tok, MODELS / f"z1_{a.model}_f1-4", {"model": a.model, "train": "dev folds 1-4", "seed": SEED,
                                                             "z_plan_sha256": (config.LOG_DIR / "z_plan.sha256").read_text().split()[0],
                                                             "loss_by_epoch": [h["train_loss"] for h in hist]})
    zrun(f"s31[z1train:{a.model}]", time.perf_counter() - t0)


# ------------------------------------------------------------------ 捷径字符与 token 对齐
def _field_flags(s: str, is_body: bool) -> np.ndarray:
    rules = list(config.MASK_V1) + (list(config.MASK_V1_HEAD) if is_body else []) + list(config.MASK_V2) + list(config.MASK_V3)
    fl_ = np.zeros(len(s), bool)
    for p in rules:
        for m in common._rx(p).finditer(s):
            fl_[m.start():m.end()] = True
    return fl_


def cue_flags(title: str, text: str) -> np.ndarray:
    """full_text(sep='. ') 字符串上每个字符是否被任一 V1 / V1_HEAD（正文）/ V2 / V3 规则匹配（各规则独立在原字符串上匹配）。"""
    return np.concatenate([_field_flags(title, False), np.zeros(2, bool), _field_flags(text, True)])


def tokenize_doc(tok, title_in, text_in):
    """返回 (ids_with_specials, offsets_kept, string)，与 s15.encode_any 的拼接、分词与头 128 + 尾 382 截断一致。"""
    s = title_in + ". " + text_in
    enc = tok(s, add_special_tokens=False, truncation=False, return_offsets_mapping=True)
    ids, offs = list(enc["input_ids"]), list(enc["offset_mapping"])
    if len(ids) > 510:
        keep = list(range(128)) + list(range(len(ids) - 382, len(ids)))
        ids, offs = [ids[i] for i in keep], [offs[i] for i in keep]
    return [tok.cls_token_id] + ids + [tok.sep_token_id], offs, s


def token_cue(offs, s_in, flags):
    cue, quote = [], []
    for a, b in offs:
        piece = s_in[a:b]
        q = len(piece) > 0 and all(c in QUOTES for c in piece)
        quote.append(q)
        cue.append(bool(q or flags[a:b].any()))
    return np.array(cue), np.array(quote)


# ------------------------------------------------------------------ 积分梯度
def ig(model, ids, dv, pad_id):
    import torch
    emb = model.get_input_embeddings()
    it = torch.tensor([ids], device=dv)
    with torch.no_grad():
        x = emb(it).float()
        x0 = emb(torch.full_like(it, pad_id)).float()
    att = torch.ones_like(it)
    alphas = (torch.arange(STEPS, device=dv, dtype=torch.float32) + 0.5) / STEPS
    grad = torch.zeros_like(x)
    for ch in alphas.split(CHUNK):
        xs = (x0 + ch.view(-1, 1, 1) * (x - x0)).detach().requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.float16):
            lg = model(inputs_embeds=xs, attention_mask=att.expand(len(ch), -1)).logits
        z = (lg[:, 1] - lg[:, 0]).float().sum()
        g, = torch.autograd.grad(z, xs)
        grad += g.float().sum(0, keepdim=True)
    attr = ((x - x0) * grad / STEPS).sum(-1).squeeze(0).detach().cpu().numpy().astype(np.float64)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        lx = model(inputs_embeds=torch.cat([x, x0]), attention_mask=att.expand(2, -1)).logits.float()
    zx, z0 = float(lx[0, 1] - lx[0, 0]), float(lx[1, 1] - lx[1, 0])
    return attr, zx, z0


def doc_attr(model, tok, dv, title0, text0, title_in, text_in):
    ids, offs, s_in = tokenize_doc(tok, title_in, text_in)
    flags = cue_flags(title0, text0)
    assert len(flags) == len(s_in), "quote unification must keep character positions"
    attr, zx, z0 = ig(model, ids, dv, tok.pad_token_id)
    a = attr[1:-1]                               # 去掉 [CLS]、[SEP]
    cue, quote = token_cue(offs, s_in, flags)
    tot = np.abs(a).sum()
    return {"share": float(np.abs(a[cue]).sum() / tot) if tot > 0 else 0.0, "n_tokens": len(a), "n_cue_tokens": int(cue.sum()),
            "n_quote_tokens": int(quote.sum()), "z": zx, "z_baseline": z0,
            "completeness_abs_err": abs(float(attr.sum()) - (zx - z0)), "sum_attr": float(attr.sum())}, (ids, offs, s_in, a, cue)


def shap_docs(dev0, tok):
    """第 0 折中按 row_id 顺序取前 10 篇内容 token 数 ≤ 510 的文档（不截断）。"""
    out = []
    for r in dev0.sort_values("row_id").itertuples():
        d = infer_df("detector", pd.DataFrame([{"title": r.title, "text": r.text}]))
        n = len(tok(d.title.iloc[0] + ". " + d.text.iloc[0], add_special_tokens=False)["input_ids"])
        if n <= 510:
            out.append(int(r.row_id))
        if len(out) == 10:
            break
    return out


def job_z1ig(a):
    import torch
    check_plan()
    t0 = time.perf_counter()
    Z1P.mkdir(parents=True, exist_ok=True)
    dev = common.load_dev()
    va = dev[dev.cv_fold == 0].reset_index(drop=True)
    dv = torch.device("cuda")
    model, tok, meta = fl.load_bert(MODELS / f"z1_{a.model}_f1-4", dv)
    model.eval()
    din = infer_df(a.model, va)
    keep_tokens = set(shap_docs(va, tok)) if a.model == "detector" else set()
    rows, toks = [], []
    for i, r in enumerate(va.itertuples()):
        res, (ids, offs, s_in, att, cue) = doc_attr(model, tok, dv, r.title, r.text, din.title.iloc[i], din.text.iloc[i])
        rows.append({"row_id": int(r.row_id), "y_true": int(r.y), "n_tok_words": int(r.n_tok), **res})
        if r.row_id in keep_tokens:
            toks.append(pd.DataFrame({"row_id": int(r.row_id), "pos": np.arange(len(att)), "attr": att, "cue": cue}))
        if i % 100 == 0:
            log(f"{a.model}: {i}/{len(va)}  ({time.perf_counter() - t0:.0f}s)")
    R = pd.DataFrame(rows)
    R["pred"] = (R.z > 0).astype(int)
    R.to_csv(Z1P / f"ig_{a.model}.csv", index=False, encoding="utf-8")
    if toks:
        pd.concat(toks).to_csv(Z1P / f"ig_tokens_{a.model}.csv", index=False, encoding="utf-8")
    zrun(f"s31[z1ig:{a.model}]", time.perf_counter() - t0)
    log(R[["share", "completeness_abs_err"]].describe().round(4).to_string())
    log("fold-0 accuracy", float((R.pred == R.y_true).mean()))


# ------------------------------------------------------------------ LR（参考）
def job_z1lr(a):
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    check_plan()
    t0 = time.perf_counter()
    dev = common.load_dev()
    tr, va = dev[dev.cv_fold != 0].reset_index(drop=True), dev[dev.cv_fold == 0].reset_index(drop=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        b = fl.train_lr(tr)
    vec, clf = b["vectorizer"], b["clf"]
    Xtr = vec.transform(fl.lr_texts(b, tr))
    mu = np.asarray(Xtr.mean(axis=0)).ravel()
    coef = clf.coef_.ravel()
    names = vec.get_feature_names_out()
    X = vec.transform(fl.lr_texts(b, va)).tocsr()
    rows = []
    for i, r in enumerate(va.itertuples()):
        text = r.text
        flags = _field_flags(text, True)
        low = text.lower()
        if len(low) != len(text):
            low = "".join(c.lower() if len(c.lower()) == 1 else c for c in text)
        row = X.getrow(i)
        phi = coef[row.indices] * (row.data - mu[row.indices])
        cue = []
        for j in row.indices:
            g = names[j]
            if any(c in QUOTES for c in g):
                cue.append(True)
                continue
            core = g.strip()
            hit = False
            if core:
                st = low.find(core)
                while st >= 0 and not hit:
                    hit = bool(flags[st:st + len(core)].any())
                    st = low.find(core, st + 1)
            cue.append(hit)
        cue = np.array(cue, bool)
        tot = np.abs(phi).sum()
        rows.append({"row_id": int(r.row_id), "lr_share": float(np.abs(phi[cue]).sum() / tot) if tot > 0 else 0.0,
                     "lr_n_features": len(phi), "lr_n_cue_features": int(cue.sum())})
    Z1P.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(Z1P / "lr_share.csv", index=False, encoding="utf-8")
    zrun("s31[z1lr]", time.perf_counter() - t0)
    log(pd.DataFrame(rows)["lr_share"].describe().round(4).to_string())


# ------------------------------------------------------------------ SHAP 对照
def job_z1shap(a):
    import torch
    import shap
    from scipy.stats import spearmanr
    check_plan()
    t0 = time.perf_counter()
    dev = common.load_dev()
    va = dev[dev.cv_fold == 0].reset_index(drop=True)
    dv = torch.device("cuda")
    model, tok, _ = fl.load_bert(MODELS / "z1_detector_f1-4", dv)
    model.eval()
    ig_t = common.read_csv(Z1P / "ig_tokens_detector.csv")
    ids_list = shap_docs(va, tok)

    def f(texts):
        seqs = [[tok.cls_token_id] + tok(t, add_special_tokens=False)["input_ids"][:510] + [tok.sep_token_id] for t in texts]
        lg = fl.predict_logits(model, seqs, tok.pad_token_id, dv, batch=64)
        return (lg[:, 1] - lg[:, 0]).astype(np.float64)
    explainer = shap.Explainer(f, shap.maskers.Text(tok), algorithm="partition")
    rows = []
    for rid in ids_list:
        r = va[va.row_id == rid].iloc[0]
        d = infer_df("detector", pd.DataFrame([{"title": r.title, "text": r.text}]))
        s = d.title.iloc[0] + ". " + d.text.iloc[0]
        sv = explainer([s], max_evals=500, batch_size=64)
        vals = np.asarray(sv.values[0], float)
        n_ig = int((ig_t.row_id == rid).sum())
        if len(vals) == n_ig + 2:
            vals = vals[1:-1]
        if len(vals) != n_ig:
            rows.append({"row_id": rid, "n_tokens_ig": n_ig, "n_tokens_shap": len(vals), "spearman_abs": np.nan,
                         "spearman_signed": np.nan, "note": "token mismatch, skipped"})
            continue
        g = ig_t[ig_t.row_id == rid].sort_values("pos")["attr"].to_numpy()
        rows.append({"row_id": rid, "n_tokens_ig": n_ig, "n_tokens_shap": len(vals),
                     "spearman_abs": float(spearmanr(np.abs(vals), np.abs(g)).correlation),
                     "spearman_signed": float(spearmanr(vals, g).correlation), "note": ""})
        log(rows[-1])
    R = pd.DataFrame(rows)
    R["shap_version"] = shap.__version__
    R["explainer"] = "Partition, shap.maskers.Text(tokenizer), max_evals=500"
    zsave(R, "z1_shap_ig")
    zrun("s31[z1shap]", time.perf_counter() - t0)
    log(R.to_string(index=False))


# ------------------------------------------------------------------ 汇总与判定
def job_z1test(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import wilcoxon
    check_plan()
    t0 = time.perf_counter()
    S = common.read_csv(Z1P / "ig_std.csv")
    D = common.read_csv(Z1P / "ig_detector.csv")
    L = common.read_csv(Z1P / "lr_share.csv")
    M = S.merge(D, on=["row_id", "y_true", "n_tok_words"], suffixes=("_std", "_det")).merge(L, on="row_id")
    assert len(M) == len(S) == len(D)
    out = M[["row_id", "y_true", "n_tok_words", "share_std", "share_det", "lr_share", "n_tokens_std", "n_cue_tokens_std",
             "n_quote_tokens_std", "n_cue_tokens_det", "n_quote_tokens_det", "pred_std", "pred_det",
             "completeness_abs_err_std", "completeness_abs_err_det", "z_std", "z_det"]].copy()
    zsave(out.round(6), "z1_attr_share")
    tests = []
    for name, m in (("all fold-0 documents", np.ones(len(M), bool)),
                    ("documents with >= 1 shortcut token (both models)", (M.n_cue_tokens_std > 0) & (M.n_cue_tokens_det > 0))):
        d, s_ = M.loc[m, "share_det"].to_numpy(), M.loc[m, "share_std"].to_numpy()
        w = wilcoxon(d, s_, zero_method="wilcox", alternative="two-sided")
        lower = bool(np.median(d) < np.median(s_) and d.mean() < s_.mean())
        tests.append({"subset": name, "n": int(m.sum()), "n_nonzero_diff": int((d != s_).sum()),
                      "std_mean": s_.mean(), "std_median": float(np.median(s_)), "det_mean": d.mean(), "det_median": float(np.median(d)),
                      "lr_mean": M.loc[m, "lr_share"].mean(), "lr_median": float(M.loc[m, "lr_share"].median()),
                      "share_det_lower_docs": float((d < s_).mean()), "wilcoxon_stat": float(w.statistic), "p_value": float(w.pvalue),
                      "det_lower_and_p_lt_0.05": bool(lower and w.pvalue < 0.05),
                      "preregistered": name == "all fold-0 documents"})
    for mdl in ("std", "det"):
        tests.append({"subset": f"IG completeness ({'STD' if mdl == 'std' else 'detector'}): median |sum attr - (z - z0)| / median |z|",
                      "n": len(M), "completeness_median_abs_err": float(M[f"completeness_abs_err_{mdl}"].median()),
                      "median_abs_z": float(M[f"z_{mdl}"].abs().median())})
    acc = {"STD": float((M.pred_std == M.y_true).mean()), "detector": float((M.pred_det == M.y_true).mean())}
    tests.append({"subset": f"fold-0 accuracy of the attributed models: STD {acc['STD']:.4f}, detector {acc['detector']:.4f}", "n": len(M)})
    T = pd.DataFrame(tests)
    zsave(T, "z1_attr_test")
    # fig29
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axes[0]
    data = [M.lr_share, M.share_std, M.share_det]
    bp = ax.boxplot(data, showfliers=False, widths=0.5, patch_artist=True)
    for p, c in zip(bp["boxes"], ["#bfbfbf", "#4f81bd", "#c0504d"]):
        p.set_facecolor(c)
        p.set_alpha(0.6)
    for k, v in enumerate(data):
        ax.scatter(np.full(len(v), k + 1) + np.random.default_rng(k).uniform(-0.15, 0.15, len(v)), v, s=3, alpha=0.25, color="k")
        ax.text(k + 1, 1.02, f"mean {np.mean(v):.3f}", ha="center", fontsize=8, transform=ax.get_xaxis_transform())
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["LR baseline\n(linear SHAP, reference)", "STD\n(integrated gradients)", "detector\n(integrated gradients)"], fontsize=8)
    ax.set_ylabel("share of |attribution| on shortcut tokens")
    ax.set_title("(a) Shortcut-token attribution share per document (dev fold 0)", fontsize=9, pad=16)
    ax.grid(axis="y", alpha=0.3)
    ax = axes[1]
    ax.scatter(M.share_std, M.share_det, s=6, alpha=0.4, color="#7f7f7f")
    lim = max(M.share_std.max(), M.share_det.max()) * 1.05
    ax.plot([0, lim], [0, lim], "k--", lw=0.8)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("STD share")
    ax.set_ylabel("detector share")
    t0_ = T.iloc[0]
    ax.set_title(f"(b) Paired shares (below the diagonal: detector lower)\nWilcoxon p = {t0_.p_value:.2g}, n = {int(t0_.n)}", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    common.save_fig(fig, "fig29_attr_share")
    zrun("s31[z1test]", time.perf_counter() - t0)
    with pd.option_context("display.width", 250):
        log(T.round(5).to_string(index=False))


# ------------------------------------------------------------------ 定性示例（交付 detector）
def job_z1examples(a):
    import torch
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colors
    check_plan()
    t0 = time.perf_counter()
    dev = common.load_dev().set_index("row_id")
    ex = json.load(open(config.ROOT / "deliver" / "examples.json", encoding="utf-8"))
    te = common.read_csv(config.OUT_DIR / "opt" / "o4_top_errors.csv")
    e_rf = int(te[te.true_label == "REAL"].sort_values("confidence", ascending=False).row_id.iloc[0])
    e_fr = int(te[te.true_label == "FAKE"].sort_values("confidence", ascending=False).row_id.iloc[0])
    qa = [x for x in ex if x["name"].startswith("Quote-style demo A")][0]
    qb = [x for x in ex if x["name"].startswith("Quote-style demo B")][0]
    real = [x for x in ex if x["name"].startswith("REAL example")][0]["row_id"]
    fake = [x for x in ex if x["name"].startswith("FAKE example")][0]["row_id"]
    items = [("A: quote demo, original (curly quotes), true FAKE", qa["title"], qa["text"]),
             ("B: quote demo, straight quotes only, true FAKE", qb["title"], qb["text"]),
             (f"true FAKE (dev row {fake})", dev.loc[fake, "title"], dev.loc[fake, "text"]),
             (f"true REAL (dev row {real})", dev.loc[real, "title"], dev.loc[real, "text"]),
             (f"high-confidence CV error: true REAL, OOF said FAKE (dev row {e_rf})", dev.loc[e_rf, "title"], dev.loc[e_rf, "text"]),
             (f"high-confidence CV error: true FAKE, OOF said REAL (dev row {e_fr})", dev.loc[e_fr, "title"], dev.loc[e_fr, "text"])]
    dv = torch.device("cuda")
    model, tok, meta = fl.load_bert(config.OUT_DIR / "opt" / "models" / "detector_s42", dv)
    model.eval()
    T = float(meta.get("temperature", meta.get("T", 1.0)))
    rows, panels = [], []
    for name, title, text in items:
        d = infer_df("detector", pd.DataFrame([{"title": title, "text": text}]))
        res, (ids, offs, s_in, att, cue) = doc_attr(model, tok, dv, title, text, d.title.iloc[0], d.text.iloc[0])
        toks = tok.convert_ids_to_tokens(ids[1:-1])
        p_cal = float(1 / (1 + np.exp(-res["z"] / T)))
        for k, (t, v, c) in enumerate(zip(toks, att, cue)):
            rows.append({"example": name, "pos": k, "token": t, "attr": float(v), "shortcut_token": bool(c)})
        panels.append((name, toks, att, cue, res, p_cal))
    zsave(pd.DataFrame(rows), "z1_examples")
    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 2.0 * len(panels)))
    for ax, (name, toks, att, cue, res, p_cal) in zip(axes, panels):
        n = len(toks)
        top = np.argsort(-np.abs(att))[:1]
        c = int(top[0])
        lo = max(0, min(c - 30, n - 60))
        hi = min(n, lo + 60)
        vmax = np.abs(att).max()
        cmap = plt.get_cmap("RdBu_r")
        norm = colors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
        ax.axis("off")
        x, y = 0.0, 0.78
        for k in range(lo, hi):
            t = toks[k]
            w = 0.0075 * (len(t) + 1)
            if x + w > 1.0:
                x, y = 0.0, y - 0.24
            ax.text(x, y, t, fontsize=7.5, family="monospace", transform=ax.transAxes, va="top",
                    bbox=dict(boxstyle="square,pad=0.1", fc=cmap(norm(att[k])), ec="k" if cue[k] else "none", lw=0.6))
            x += w
        ax.set_title(f"{name} | detector P(FAKE) calibrated = {p_cal:.3f} | shortcut share = {res['share']:.3f} | tokens {lo}-{hi - 1} of {n}",
                     fontsize=7.5, loc="left")
    fig.suptitle("Integrated gradients of the delivered detector (red -> FAKE, blue -> REAL; black frame = shortcut token). "
                 "Examples are training data, shown only to illustrate model behaviour.", fontsize=8)
    fig.tight_layout()
    common.save_fig(fig, "fig30_attr_heatmaps")
    zrun("s31[z1examples]", time.perf_counter() - t0)
    for name, toks, att, cue, res, p_cal in panels:
        log(f"{name}: p_cal {p_cal:.3f} share {res['share']:.3f}")


# ------------------------------------------------------------------ Z3 主题划分上的 BERT
def job_z3cv(a):
    import torch
    check_plan()
    t0 = time.perf_counter()
    Z3P.mkdir(parents=True, exist_ok=True)
    outp = Z3P / f"bert_{a.model}_f{a.fold}_oof.csv"
    if outp.exists() and not a.force:
        log(outp.name, "exists, skipped")
        return
    dev = common.load_dev()
    asg = common.read_csv(PF / "z3_assign.csv").set_index("row_id").loc[dev.row_id]
    tf = asg["topic_fold"].to_numpy()
    tr, va = dev[tf != a.fold].reset_index(drop=True), dev[tf == a.fold].reset_index(drop=True)
    assert not set(tr.group_id) & set(va.group_id)
    tok = ol.tokenizer("distil")
    dv = torch.device("cuda")
    model, hist = train_model(a.model, tr, tok, dv)
    outs = []
    name = "STD" if a.model == "std" else "detector"
    for form in (("V0",) if a.model == "std" else ("V0", "MQ")):
        key = ol.cache_key(form, "Q" if a.model == "detector" else None)
        z = ol.z_of(fl.predict_logits(model, ol.encode(tok, ol.load_cache(va, key)), tok.pad_token_id, dv))
        p = ol.sigmoid(z)
        outs.append(pd.DataFrame({"model": name, "input": form, "split": "topic", "fold": a.fold, "row_id": va.row_id,
                                  "y_true": va.y, "y_pred": (p > 0.5).astype(int), "score": p}))
        log(f"{name} topic fold {a.fold} input {form}: acc {float(((p > 0.5).astype(int) == va.y.to_numpy()).mean()):.4f}")
    pd.concat(outs).to_csv(outp, index=False, encoding="utf-8")
    zrun(f"s31[z3cv:{a.model}:f{a.fold}]", time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=["z1train", "z1ig", "z1lr", "z1shap", "z1test", "z1examples", "z3cv"])
    ap.add_argument("--model", choices=["std", "detector"])
    ap.add_argument("--fold", type=int, choices=range(config.N_FOLDS))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    globals()[f"job_{a.job}"](a)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
