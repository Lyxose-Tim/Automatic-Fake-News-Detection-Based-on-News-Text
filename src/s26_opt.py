# -*- coding: utf-8 -*-
"""O 阶段：识别模型优化（O1–O4 与最终训练）。预注册计划：outputs/opt/opt_plan.md（SHA256 见 outputs/logs/opt_plan.sha256）。
本脚本不调用 load_test()。CUMCM 环境。
  --job cache                              开发集文本缓存（4 种输入形式 × 3 种推理预处理）与恒等核对 → o1_checks
  --job selfcheck                          train_general 与 s12.train 在 64 条样本上的一致性（仅记录）
  --job cv --model P3|P5|P6 --fold k [--backbone distil|bertbase]   一折训练 + 压力测试推理
  --job o1                                 汇总 O1、按规则选择、画 fig19
  --job o2                                 汇总 O2（bert-base）并按采纳规则决定骨干
  --job o3 / --job o4                      校准与拒判 / 错误分析（只计算）
  --job final --seed S                     最终方案在整个开发集上训练并保存
规则（写在运行前，与 opt_plan.md 一致）：
  O1 硬约束 V0↔Q 翻转率 <= 1%；主指标 MQ accuracy；best 对其不满足胜出条件的方案构成 S；S 中取 V0 最高者 c，
     再按简单程度 P1 < P2 < P5 < P3 < P4 < P6 < P7 检查更简单者，第一个"c 在 V0 上不胜出它"的方案被选中。
  胜出条件：d̄ >= 0.002 且 d̄ > 2·校正 SE，校正 SE = sqrt((1/5 + 0.25)·s_d²)。
  O2 采纳：bert-base 在 MQ 上胜出 DistilBERT，且 DistilBERT 在 V0 上不胜出 bert-base。
"""
import os
import sys
import json
import time
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import config
import common
import final_lib as fl
import opt_lib as ol

SEED = 42


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ cache
def job_cache():
    t0 = time.perf_counter()
    ol.PARTS.mkdir(parents=True, exist_ok=True)
    dev = common.load_dev()
    texts = {}
    for form in ol.FORMS:
        base = common.masked_df(dev, form)
        for pre in (None, "Q", "V4"):
            d = common.masked_df(base, pre) if pre else base
            k = ol.cache_key(form, pre)
            texts[k] = d
            d[["row_id", "title", "text"]].to_csv(ol.PARTS / f"cache_{k}.csv", index=False, encoding="utf-8")
            log(k, f"{time.perf_counter() - t0:.0f}s")
    same = lambda a, b: bool((texts[a]["title"].to_numpy() == texts[b]["title"].to_numpy()).all()
                             and (texts[a]["text"].to_numpy() == texts[b]["text"].to_numpy()).all())
    rows = [{"check": "Q(Q) == Q", "pass": same("Q__Q", "Q__none")},
            {"check": "Q(V0) == Q", "pass": same("V0__Q", "Q__none")},
            {"check": "Q(M) == MQ", "pass": same("M__Q", "MQ__none")},
            {"check": "Q(MQ) == MQ", "pass": same("MQ__Q", "MQ__none")},
            {"check": "V4(V0) == V4(Q) (informative)", "pass": same("V0__V4", "Q__V4")},
            {"check": "V4(M) == V4(MQ) (informative)", "pass": same("M__V4", "MQ__V4")}]
    for v in ("Q", "M", "MQ", "V4"):    # T3cv / T4cv 使用的 p_parts 掩码缓存与 common.masked_df 一致
        c = common.read_csv(config.OUT_DIR / "p_parts" / f"masked_dev_{v}.csv").set_index("row_id").loc[dev["row_id"]]
        ref = texts[ol.cache_key(v, None) if v != "V4" else ol.cache_key("V0", "V4")]
        ok = bool((c["title"].to_numpy() == ref["title"].to_numpy()).all() and (c["text"].to_numpy() == ref["text"].to_numpy()).all())
        rows.append({"check": f"p_parts masked_dev_{v} == common.masked_df(dev, {v})", "pass": ok})
    chk = pd.DataFrame(rows)
    ol.osave(chk, "o1_checks")
    ol.orun("s26[cache]", time.perf_counter() - t0)
    log(chk.to_string(index=False))


# ------------------------------------------------------------------ selfcheck
def job_selfcheck():
    import torch
    import s12_bert as s12
    dev = common.load_dev().head(64)
    tok = ol.tokenizer("distil")
    seqs = ol.encode(tok, dev)
    y = dev["y"].to_numpy()
    d = torch.device("cuda")
    _, h1 = s12.train(seqs, y, SEED, d, tok.pad_token_id)
    _, h2 = ol.train_general(lambda e: seqs, y, SEED, d, tok.pad_token_id, ol.BACKBONES["distil"], 16, 1)
    diff = max(abs(a["train_loss"] - b["train_loss"]) for a, b in zip(h1, h2))
    r = pd.DataFrame([{"check": "train_general vs s12.train, 64 samples, 3 epochs: max |train loss diff|", "value": diff,
                       "losses_s12": ";".join(f"{h['train_loss']:.6f}" for h in h1),
                       "losses_general": ";".join(f"{h['train_loss']:.6f}" for h in h2)}])
    ol.osave(r, "o_selfcheck")
    log(r.to_string(index=False))


# ------------------------------------------------------------------ cv
def batch_setting(backbone, k):
    if backbone == "distil":
        return 16, 1
    p = ol.PARTS / "o2_batch.json"
    if k == 0 or not p.exists():
        return None
    b = json.loads(p.read_text(encoding="utf-8"))
    return b["micro"], b["accum"]


def job_cv(model_id, k, backbone, force):
    import torch
    tag = f"{backbone}_{model_id}_f{k}"
    outp = ol.PARTS / f"{tag}_fold.csv"
    if outp.exists() and not force:
        log(outp.name, "exists, skipped")
        return
    t0 = time.perf_counter()
    common.verify_splits_md5()
    dev = common.load_dev()
    tr, va = dev[dev.cv_fold != k].reset_index(drop=True), dev[dev.cv_fold == k].reset_index(drop=True)
    assert not set(tr.group_id) & set(va.group_id)
    tok = ol.tokenizer(backbone)
    if backbone != "distil":     # 同一套 uncased WordPiece：50 条样本编码必须完全相同
        t_d = ol.tokenizer("distil")
        probe = ol.load_cache(tr.head(50), ol.cache_key("V0", None))
        assert ol.encode(tok, probe) == ol.encode(t_d, probe), "tokenizer mismatch"
    spec = ol.MODEL_SPEC[model_id]
    if spec == "MIX":
        eq = ol.encode(tok, ol.load_cache(tr, ol.train_key("Q")))
        emq = ol.encode(tok, ol.load_cache(tr, ol.train_key("MQ")))
        mix_log = []

        def seq_fn(e):
            c = ol.mix_choice(SEED, e, len(tr))
            mix_log.append(float(c.mean()))
            return [a if ci else b for a, b, ci in zip(eq, emq, c)]
    else:
        s_tr = ol.encode(tok, ol.load_cache(tr, ol.train_key(spec)))
        mix_log = []
        seq_fn = lambda e: s_tr
    dv = torch.device("cuda")
    y = tr["y"].to_numpy()
    bs = batch_setting(backbone, k)
    oom_note = ""
    if bs is None:      # bert-base 第 0 折：先试 batch 16，显存不足改 8 × 2
        try:
            torch.cuda.reset_peak_memory_stats()
            model, hist = ol.train_general(seq_fn, y, SEED, dv, tok.pad_token_id, ol.BACKBONES[backbone], 16, 1, log)
            bs = (16, 1)
        except torch.cuda.OutOfMemoryError as e:
            oom_note = f"batch 16 OOM: {str(e)[:120]}"
            log("OOM at batch 16 -> retry 8 x 2")
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            mix_log.clear()
            try:
                torch.cuda.reset_peak_memory_stats()
                model, hist = ol.train_general(seq_fn, y, SEED, dv, tok.pad_token_id, ol.BACKBONES[backbone], 8, 2, log)
                bs = (8, 2)
            except torch.cuda.OutOfMemoryError as e2:
                (ol.PARTS / "o2_skip.json").write_text(json.dumps({"reason": "OOM at batch 8 x 2", "detail": str(e2)[:300]}),
                                                       encoding="utf-8")
                log("STOP: OOM at batch 8 x 2 -> skip O2")
                sys.exit(4)
        (ol.PARTS / "o2_batch.json").write_text(json.dumps({"micro": bs[0], "accum": bs[1], "note": oom_note}), encoding="utf-8")
    else:
        torch.cuda.reset_peak_memory_stats()
        model, hist = ol.train_general(seq_fn, y, SEED, dv, tok.pad_token_id, ol.BACKBONES[backbone], bs[0], bs[1], log)
    peak = round(torch.cuda.max_memory_allocated() / 2 ** 20)
    yv = va["y"].to_numpy()
    rows, oof, cache = [], [], {}
    for scheme, (sp, pre, src) in ol.SCHEMES.items():
        if src != model_id:
            continue
        for form in ol.FORMS:
            key = ol.cache_key(form, pre)
            if key not in cache:
                lg = fl.predict_logits(model, ol.encode(tok, ol.load_cache(va, key)), tok.pad_token_id, dv)
                cache[key] = ol.z_of(lg)
            z = cache[key]
            p = ol.sigmoid(z)
            pred = (p > 0.5).astype(int)
            rows.append({"backbone": backbone, "scheme": scheme, "input": form, "fold": k,
                         **common.compute_metrics(yv, pred, p), "n_train": len(tr), "n_val": len(va),
                         "train_seconds": round(sum(h["epoch_seconds"] for h in hist), 1),
                         "train_loss_by_epoch": ";".join(f"{h['train_loss']:.4f}" for h in hist),
                         "micro_batch": bs[0], "grad_accum": bs[1], "peak_mem_mib": peak,
                         "mix_q_share_by_epoch": ";".join(f"{m:.4f}" for m in mix_log)})
            oof.append(pd.DataFrame({"row_id": va["row_id"], "backbone": backbone, "scheme": scheme, "input": form,
                                     "fold": k, "y_true": yv, "z": z, "p_fake": p, "y_pred": pred}))
    pd.concat(oof).to_csv(ol.PARTS / f"{tag}_oof.csv", index=False, encoding="utf-8")
    pd.DataFrame(rows).to_csv(outp, index=False, encoding="utf-8")
    ol.orun(f"s26_cv[{tag}]", time.perf_counter() - t0)
    log(f"{tag}: " + "  ".join(f"{r['scheme']}/{r['input']} {r['accuracy']:.4f}" for r in rows)
        + f"  ({time.perf_counter() - t0:.0f}s, peak {peak} MiB)")


# ------------------------------------------------------------------ O1 汇总与选择
def t3cv_oof():
    """P1 / P2：复用 P4 的 T3cv 折外预测（z 由保存的概率反推，仅供校准等后续计算）。"""
    chk = common.read_csv(ol.OPT_DIR / "o1_checks.csv")
    need = chk[~chk.check.str.contains("informative")]
    assert need["pass"].astype(str).eq("True").all(), "identity checks failed -> T3cv must be retrained (D16)"
    p4 = common.read_csv(config.TABLE_DIR / "p4_bert_oof.csv")
    t3 = p4[p4.config == "T3cv"]
    m = {"P1": {"V0": "V0", "Q": "Q", "M": "M", "MQ": "MQ"}, "P2": {"V0": "Q", "Q": "Q", "M": "MQ", "MQ": "MQ"}}
    out = []
    for sc, mp in m.items():
        for form, ev in mp.items():
            d = t3[t3.eval_text == ev]
            p = d["y_score"].astype(float).to_numpy()
            pc = np.clip(p, 1e-7, 1 - 1e-7)
            out.append(pd.DataFrame({"row_id": d["row_id"].to_numpy(), "backbone": "distil", "scheme": sc, "input": form,
                                     "fold": d["fold"].to_numpy(), "y_true": d["y_true"].to_numpy(),
                                     "z": np.log(pc / (1 - pc)), "p_fake": p, "y_pred": d["y_pred"].to_numpy()}))
    return pd.concat(out, ignore_index=True)


def fold_metrics(oof):
    rows = []
    for (bb, sc, inp, k), d in oof.groupby(["backbone", "scheme", "input", "fold"], sort=False):
        rows.append({"backbone": bb, "scheme": sc, "name": ol.NAMES[sc], "input": inp, "fold": k,
                     **common.compute_metrics(d["y_true"].to_numpy(), d["y_pred"].to_numpy(), d["p_fake"].to_numpy())})
    return pd.DataFrame(rows)


def summarize(folds, oof):
    rows = []
    for (bb, sc), g in folds.groupby(["backbone", "scheme"], sort=False):
        o = oof[(oof.backbone == bb) & (oof.scheme == sc)]
        a = o[o.input == "V0"].set_index("row_id")["y_pred"]
        b = o[o.input == "Q"].set_index("row_id").loc[a.index, "y_pred"]
        flip = float((a.to_numpy() != b.to_numpy()).mean())
        means = g.groupby("input")["accuracy"].mean()
        for inp in ol.FORMS:
            x = g[g.input == inp].sort_values("fold")["accuracy"].to_numpy()
            sd = float(x.std(ddof=1))
            rows.append({"backbone": bb, "scheme": sc, "name": ol.NAMES[sc], "input": inp, "n_folds": len(x),
                         "accuracy_mean": float(x.mean()), "accuracy_std": sd, "accuracy_se": sd / np.sqrt(len(x)),
                         "accuracy_se_corr": float(np.sqrt((1 / len(x) + ol.NB) * sd ** 2)),
                         "f1_macro_mean": float(g[g.input == inp]["f1_macro"].mean()),
                         "roc_auc_mean": float(g[g.input == inp]["roc_auc"].mean()),
                         "flip_rate_v0_q": flip, "min_accuracy_over_inputs": float(means.min())})
    return pd.DataFrame(rows)


def accs(folds, sc, inp, bb="distil"):
    return folds[(folds.backbone == bb) & (folds.scheme == sc) & (folds.input == inp)].sort_values("fold")["accuracy"].to_numpy()


def select(folds, summ):
    dec = []
    s0 = summ[summ.input == "V0"].set_index("scheme")
    alive = [s for s in ol.SIMPLICITY if s0.loc[s, "flip_rate_v0_q"] <= 0.01]
    for s in ol.SIMPLICITY:
        dec.append({"step": "1 hard constraint (flip V0<->Q <= 0.01)", "scheme": s, "value": s0.loc[s, "flip_rate_v0_q"],
                    "result": "kept" if s in alive else "eliminated"})
    mq = summ[summ.input == "MQ"].set_index("scheme")["accuracy_mean"]
    best = max(alive, key=lambda s: (mq[s], -ol.SIMPLICITY.index(s)))
    S = []
    for s in alive:
        r = ol.wins(accs(folds, s, "MQ"), accs(folds, best, "MQ")) if s != best else {"d_mean": 0.0, "se_corr": 0.0, "b_wins": False}
        if not r["b_wins"]:
            S.append(s)
        dec.append({"step": f"2 MQ: best = {best}; does best win over scheme?", "scheme": s, "value": mq[s],
                    "d_mean": r["d_mean"], "se_corr": r["se_corr"], "result": "best wins -> out of S" if r["b_wins"] else "in S"})
    v0 = summ[summ.input == "V0"].set_index("scheme")["accuracy_mean"]
    c = max(S, key=lambda s: (v0[s], -ol.SIMPLICITY.index(s)))
    chosen = c
    for s in [x for x in ol.SIMPLICITY if x in S and ol.SIMPLICITY.index(x) < ol.SIMPLICITY.index(c)]:
        r = ol.wins(accs(folds, s, "V0"), accs(folds, c, "V0"))
        dec.append({"step": f"3 V0: c = {c}; does c win over simpler scheme?", "scheme": s, "value": v0[s],
                    "d_mean": r["d_mean"], "se_corr": r["se_corr"], "result": "c wins" if r["b_wins"] else "c does not win -> choose simpler"})
        if not r["b_wins"]:
            chosen = s
            break
    dec.append({"step": "selected", "scheme": chosen, "value": v0[chosen], "result": f"selected {chosen} ({ol.NAMES[chosen]})"})
    return chosen, pd.DataFrame(dec)


FIG_NAMES = {"P1": "STD", "P2": "STD-Q", "P3": "ROB-M", "P4": "ROB-Q", "P5": "QN", "P6": "MIX", "P7": "MIX-M"}   # 图中显示名（D22）


def fig19(summ):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sc = ol.SIMPLICITY
    sc = [s for s in ["P1", "P2", "P3", "P4", "P5", "P6", "P7"]]
    cols = {"V0": "#4f81bd", "Q": "#9dc3e6", "M": "#f4b183", "MQ": "#c0504d"}
    fig, ax = plt.subplots(figsize=(10, 4))
    w = 0.2
    lo = 1.0
    for j, inp in enumerate(ol.FORMS):
        d = summ[summ.input == inp].set_index("scheme").loc[sc]
        x = np.arange(len(sc)) + (j - 1.5) * w
        ax.bar(x, d["accuracy_mean"], w, yerr=d["accuracy_std"], capsize=2, color=cols[inp], label=f"input {inp}")
        lo = min(lo, float(d["accuracy_mean"].min()))
    ax.set_xticks(range(len(sc)))
    ax.set_xticklabels([FIG_NAMES[s] for s in sc], fontsize=8)
    ax.set_ylim(max(0.5, lo - 0.05), 1.0)
    ax.set_ylabel("5-fold CV accuracy (mean ± SD)")
    ax.set_title("P16 stress test: each scheme on 4 input forms (V0 original, Q quotes unified, M masked, MQ masked + quotes)",
                 fontsize=9)
    ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)
    ax.grid(axis="y", alpha=0.3)
    common.save_fig(fig, "fig19_o1_stress_test")


def job_o1():
    t0 = time.perf_counter()
    new = pd.concat([common.read_csv(ol.PARTS / f"distil_{m}_f{k}_oof.csv") for m in ("P3", "P5", "P6")
                     for k in range(config.N_FOLDS)], ignore_index=True)
    oof = pd.concat([t3cv_oof(), new], ignore_index=True)
    oof["scheme"] = pd.Categorical(oof["scheme"], ["P1", "P2", "P3", "P4", "P5", "P6", "P7"])
    oof = oof.sort_values(["scheme", "input", "fold", "row_id"], kind="stable").reset_index(drop=True)
    oof["scheme"] = oof["scheme"].astype(str)
    folds = fold_metrics(oof)
    summ = summarize(folds, oof)
    chosen, dec = select(folds, summ)
    # 复现核对：P3 在 V4 预处理后的 V0 输入 = V4 文本，对照 P4 的 T4cv 折外预测
    p4 = common.read_csv(config.TABLE_DIR / "p4_bert_oof.csv")
    t4 = p4[(p4.config == "T4cv") & (p4.eval_text == "V4")].set_index("row_id")
    p3 = oof[(oof.scheme == "P3") & (oof.input == "V0")].set_index("row_id").loc[t4.index]
    agree = float((p3["y_pred"].to_numpy() == t4["y_pred"].to_numpy()).mean())
    dec = pd.concat([dec, pd.DataFrame([{"step": "reproduction check (no threshold)", "scheme": "P3 vs P4-T4cv",
                                         "value": agree, "result": "label agreement on V4 text"}])], ignore_index=True)
    oof["z"] = oof["z"].round(6)
    oof["p_fake"] = oof["p_fake"].round(8)
    ol.osave(oof, "o1_oof")
    ol.osave(folds, "o1_folds")
    ol.osave(summ, "o1_summary")
    ol.osave(dec, "o1_decision")
    fig19(summ)
    ol.orun("s26[o1]", time.perf_counter() - t0)
    with pd.option_context("display.width", 200):
        log(summ.round(4).to_string(index=False))
        log(dec.round(5).to_string(index=False))


def selected_o1():
    d = common.read_csv(ol.OPT_DIR / "o1_decision.csv")
    return d[d.step == "selected"]["scheme"].iloc[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=["cache", "selfcheck", "cv", "o1", "o2", "o3", "o4", "final", "latency"])
    ap.add_argument("--model", choices=["T3cv", "P3", "P5", "P6"])
    ap.add_argument("--fold", type=int, choices=range(config.N_FOLDS))
    ap.add_argument("--backbone", default="distil", choices=list(ol.BACKBONES))
    ap.add_argument("--seed", type=int, choices=[42, 43, 44])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.job == "cache":
        return job_cache()
    if a.job == "selfcheck":
        return job_selfcheck()
    if a.job == "cv":
        return job_cv(a.model, a.fold, a.backbone, a.force)
    if a.job == "o1":
        return job_o1()
    g = globals()[f"job_{a.job}"]
    return g(a)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
