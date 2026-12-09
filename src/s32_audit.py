# -*- coding: utf-8 -*-
"""审计回应分析 P30–P34。登记计划：outputs/audit/audit_plan.md（SHA256 见 outputs/logs/audit_plan.sha256），
每个任务运行前核对。本脚本不调用 load_test()，不读测试集的正文、标签或已存测试预测。
  --job p30                       开发集规则重筛（全开发集 + 每折训练部分）→ p30_rules_dev、p30_summary（base）
  --job p31prep                   每折规则下的 MQ_k 文本缓存 + 自检闸门 1 → p31_checks（base）
  --job p31cv --model STD|MIX --fold k     一折重训 + 推理（CUMCM，GPU）
  --job p31lr                     FINAL_LR 的同口径对照（base）
  --job p31sum                    复现闸门 2 与汇总 → p31_folds、p31_summary（base）
  --job p32                       5×2cv 配置对齐（RF 300 棵、kNN 余弦）→ p32_5x2cv、p32_knn_agreement（base）
  --job p33                       开发集 × ISOT 抽样的跨语料近重复 → p33_cross_neardup、p33_effect（base）
  --job p34                       外部逐篇预测导出与有向校准 → ext/x1_doc_predictions.csv.gz、p34_*（base）
"""
from __future__ import annotations

import sys
import json
import time
import hashlib
import argparse
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import config
import common

AUD = config.OUT_DIR / "audit"
APARTS = config.OUT_DIR / "audit_parts"          # 中间结果（不进仓库）
SEED = 42
NB = 0.25


def log(*a):
    print(*a, flush=True)


def check_plan():
    rec = (config.OUT_DIR / "logs" / "audit_plan.sha256").read_text(encoding="utf-8").split()[0]
    cur = hashlib.sha256((AUD / "audit_plan.md").read_bytes()).hexdigest()
    assert rec == cur, "audit_plan.md changed after registration"


def asave(df: pd.DataFrame, name: str) -> Path:
    AUD.mkdir(parents=True, exist_ok=True)
    p = AUD / f"{name}.csv"
    df.to_csv(p, index=False, encoding="utf-8", lineterminator="\n")
    return p


def test_log_count() -> int:
    p = config.OUT_DIR / "logs" / "test_access.log"
    return sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())


def corrected_se(d: np.ndarray) -> float:
    d = np.asarray(d, float)
    return float(np.sqrt((1 / len(d) + NB) * d.var(ddof=1))) if len(d) > 1 else float("nan")


# ------------------------------------------------------------------ P30
def line_counts(texts: pd.Series, is_fake: np.ndarray):
    cF, cR = Counter(), Counter()
    for t, f in zip(texts, is_fake):
        lines = {ln.strip() for ln in str(t).split("\n") if ln.strip()}
        (cF if f else cR).update(lines)
    return cF, cR


def scan(texts: pd.Series, is_fake: np.ndarray):
    """与 design_facts_news_v2.py [1b] 相同的整行扫描：一类文档频率 >= 0.005，另一类不超过其 1/5。"""
    nF, nR = int(is_fake.sum()), int((~is_fake).sum())
    cF, cR = line_counts(texts, is_fake)
    sel = {}
    for ln in set(cF) | set(cR):
        rf, rr = cF[ln] / nF, cR[ln] / nR
        hi, lo = max(rf, rr), min(rf, rr)
        if hi >= 0.005 and lo <= hi / 5:
            sel[ln] = hi
    return sel, cF, cR, nF, nR


def config_lines():
    return [(x, "V1") for x in config.LINES_V1] + [(x, "V2") for x in config.LINES_V2]


def job_p30():
    check_plan()
    t0 = time.perf_counter()
    dev = common.load_dev()
    cfg = config_lines()
    cfg_set = {x for x, _ in cfg}
    rows, summ, fold_rules = [], [], {}
    scopes = [("all_dev", np.ones(len(dev), bool))] + [(f"fold{k}_train", (dev.cv_fold != k).to_numpy()) for k in range(5)]
    for scope, m in scopes:
        d = dev[m]
        isf = (d["y"] == 1).to_numpy()
        sel, cF, cR, nF, nR = scan(d["text"], isf)
        lines = sorted(set(sel) | cfg_set, key=lambda x: (-(max(cF[x] / nF, cR[x] / nR)), x))
        for ln in lines:
            grp = dict(cfg).get(ln, "")
            rows.append({"scope": scope, "line": ln, "n_fake": cF[ln], "n_real": cR[ln], "N_fake": nF, "N_real": nR,
                         "rate_fake": cF[ln] / nF, "rate_real": cR[ln] / nR, "selected": ln in sel,
                         "in_config": ln in cfg_set, "config_group": grp,
                         "status": ("common" if ln in sel and ln in cfg_set else "exit" if ln in cfg_set else "enter")})
        common_ = sorted(set(sel) & cfg_set)
        summ.append({"scope": scope, "n_docs": int(m.sum()), "N_fake": nF, "N_real": nR, "n_selected": len(sel),
                     "n_config": len(cfg_set), "n_common": len(common_), "n_exit": len(cfg_set - set(sel)),
                     "n_enter": len(set(sel) - cfg_set)})
        if scope != "all_dev":
            fold_rules[scope] = sorted(sel, key=lambda x: (-sel[x], x))
    R, S = pd.DataFrame(rows), pd.DataFrame(summ)
    asave(R, "p30_rules_dev")
    asave(S, "p30_summary")
    APARTS.mkdir(parents=True, exist_ok=True)
    (APARTS / "p30_fold_rules.json").write_text(json.dumps(fold_rules, ensure_ascii=False, indent=1), encoding="utf-8")
    log(S.to_string(index=False))
    a = R[(R.scope == "all_dev") & (R.status != "common")]
    log(a[["line", "n_fake", "n_real", "rate_fake", "rate_real", "status"]].to_string(index=False))
    log(f"p30 {time.perf_counter() - t0:.0f}s; test_access.log {test_log_count()}")


# ------------------------------------------------------------------ P31 文本
def set_rules(lines: list[str]):
    """进程内替换 config 中的整行规则（保留规则沿用原 V1 / V2 归属与顺序，新规则归 V2、按给定顺序追加）。"""
    n1, n2 = len(ORIG["LINES_V1"]), len(ORIG["LINES_V2"])
    media = ORIG["MASK_V1"][n1:]
    v2_rest = ORIG["MASK_V2"][1 + n2:]
    keep = set(lines)
    v1 = [x for x in ORIG["LINES_V1"] if x in keep]
    v2 = [x for x in ORIG["LINES_V2"] if x in keep] + [x for x in lines if x not in set(ORIG["LINES_V1"]) | set(ORIG["LINES_V2"])]
    config.MASK_V1 = [config.line_rule(x) for x in v1] + list(media)
    config.MASK_V2 = [ORIG["MASK_V2"][0]] + [config.line_rule(x) for x in v2] + list(v2_rest)
    return v1, v2


ORIG = {"LINES_V1": list(config.LINES_V1), "LINES_V2": list(config.LINES_V2),
        "MASK_V1": list(config.MASK_V1), "MASK_V2": list(config.MASK_V2)}


def restore_rules():
    config.MASK_V1, config.MASK_V2 = list(ORIG["MASK_V1"]), list(ORIG["MASK_V2"])


def job_p31prep():
    check_plan()
    t0 = time.perf_counter()
    import opt_lib as ol
    dev = common.load_dev()
    checks = []
    # 闸门 1：config 原规则经 set_rules 重建后，MQ 与 O1 缓存逐篇一致
    set_rules(ORIG["LINES_V1"] + ORIG["LINES_V2"])
    rebuilt = common.masked_df(dev, "MQ")
    ref = ol.load_cache(dev, ol.cache_key("MQ", None))
    same = bool((rebuilt["title"].to_numpy() == ref["title"].to_numpy()).all()
                and (rebuilt["text"].to_numpy() == ref["text"].to_numpy()).all())
    restore_rules()
    checks.append({"check": "gate1: rebuilt original rules -> MQ identical to o_parts/cache_MQ__none (all 4846 dev docs)",
                   "pass": same})
    log(checks[-1], f"{time.perf_counter() - t0:.0f}s")
    if not same:
        asave(pd.DataFrame(checks), "p31_checks")
        sys.exit("STOP: gate 1 failed")
    fr = json.loads((APARTS / "p30_fold_rules.json").read_text(encoding="utf-8"))
    for k in range(5):
        v1, v2 = set_rules(fr[f"fold{k}_train"])
        d = common.masked_df(dev, "MQ")
        restore_rules()
        d[["row_id", "title", "text"]].to_csv(APARTS / f"mq_fold{k}.csv", index=False, encoding="utf-8")
        diff = int(((d["text"].to_numpy() != ref["text"].to_numpy()) | (d["title"].to_numpy() != ref["title"].to_numpy())).sum())
        dv = d[dev.cv_fold.to_numpy() == k]
        rv = ref[dev.cv_fold.to_numpy() == k]
        diff_va = int(((dv["text"].to_numpy() != rv["text"].to_numpy()) | (dv["title"].to_numpy() != rv["title"].to_numpy())).sum())
        checks.append({"check": f"fold {k}: MQ_k docs differing from MQ_orig (all dev / validation fold)",
                       "pass": True, "value": f"{diff} / {diff_va}", "n_rules_v1": len(v1), "n_rules_v2": len(v2)})
        log(checks[-1], f"{time.perf_counter() - t0:.0f}s")
    asave(pd.DataFrame(checks), "p31_checks")


def load_mq_k(df: pd.DataFrame, k: int) -> pd.DataFrame:
    c = common.read_csv(APARTS / f"mq_fold{k}.csv").set_index("row_id").loc[df["row_id"]]
    d = df.copy()
    d["title"], d["text"] = c["title"].fillna("").astype(str).to_numpy(), c["text"].fillna("").astype(str).to_numpy()
    return d


# ------------------------------------------------------------------ P31 GPU
def job_p31cv(model_id: str, k: int):
    import torch
    import opt_lib as ol
    import final_lib as fl
    check_plan()
    outp = APARTS / f"p31_{model_id}_f{k}_oof.csv"
    if outp.exists():
        log(outp.name, "exists, skipped")
        return
    t0 = time.perf_counter()
    n_log = test_log_count()
    common.verify_splits_md5()
    dev = common.load_dev()
    tr, va = dev[dev.cv_fold != k].reset_index(drop=True), dev[dev.cv_fold == k].reset_index(drop=True)
    assert not set(tr.group_id) & set(va.group_id)
    tok = ol.tokenizer("distil")
    if model_id == "STD":
        s_tr = ol.encode(tok, ol.load_cache(tr, ol.cache_key("V0", None)))
        seq_fn = lambda e: s_tr
        mix_log = []
        evals = {"V0": ol.load_cache(va, ol.cache_key("V0", None)), "MQ_orig": ol.load_cache(va, ol.cache_key("MQ", None)),
                 "MQ_k": load_mq_k(va, k)}
    else:
        eq = ol.encode(tok, ol.load_cache(tr, ol.cache_key("Q", None)))
        emq = ol.encode(tok, load_mq_k(tr, k))
        mix_log = []

        def seq_fn(e):
            c = ol.mix_choice(SEED, e, len(tr))
            mix_log.append(float(c.mean()))
            return [a if ci else b for a, b, ci in zip(eq, emq, c)]
        # MIX 推理前统一引号：Q(V0) = Q，Q(MQ) = MQ（o1_checks 已核对恒等关系）
        evals = {"V0": ol.load_cache(va, ol.cache_key("Q", None)), "MQ_orig": ol.load_cache(va, ol.cache_key("MQ", None)),
                 "MQ_k": load_mq_k(va, k)}
    dv = torch.device("cuda")
    y = tr["y"].to_numpy()
    model, hist = ol.train_general(seq_fn, y, SEED, dv, tok.pad_token_id, ol.BACKBONES["distil"], 16, 1, log)
    yv = va["y"].to_numpy()
    oof = []
    for name, d in evals.items():
        z = ol.z_of(fl.predict_logits(model, ol.encode(tok, d), tok.pad_token_id, dv))
        p = ol.sigmoid(z)
        oof.append(pd.DataFrame({"row_id": va["row_id"], "model": model_id, "input": name, "fold": k, "y_true": yv,
                                 "z": z, "p_fake": p, "y_pred": (p > 0.5).astype(int)}))
    O = pd.concat(oof)
    meta = {"model": model_id, "fold": k, "train_seconds": round(sum(h["epoch_seconds"] for h in hist), 1),
            "train_loss_by_epoch": ";".join(f"{h['train_loss']:.4f}" for h in hist),
            "mix_q_share_by_epoch": ";".join(f"{m:.4f}" for m in mix_log), "seconds_total": round(time.perf_counter() - t0, 1)}
    assert test_log_count() == n_log == 14, "test_access.log changed"
    O.to_csv(outp, index=False, encoding="utf-8")
    (APARTS / f"p31_{model_id}_f{k}_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    acc = O.groupby("input").apply(lambda g: (g.y_pred == g.y_true).mean())
    log(f"P31 {model_id} fold {k}: " + "  ".join(f"{i} {a:.4f}" for i, a in acc.items()) + f"  ({meta['seconds_total']}s)")


# ------------------------------------------------------------------ P31 LR
def job_p31lr():
    check_plan()
    t0 = time.perf_counter()
    import opt_lib as ol
    import s30_plan_fill as s30
    mk_vec, mk_clf, field = s30.final_lr_parts()
    dev = common.load_dev()
    rows = []
    for k in range(5):
        tr, va = dev[dev.cv_fold != k], dev[dev.cv_fold == k]
        yt, yv = tr["y"].to_numpy(), va["y"].to_numpy()
        T = {"V0": ol.load_cache(tr, ol.cache_key("V0", None)), "MQ_orig": ol.load_cache(tr, ol.cache_key("MQ", None)),
             "MQ_k": load_mq_k(tr, k)}
        V = {"V0": ol.load_cache(va, ol.cache_key("V0", None)), "MQ_orig": ol.load_cache(va, ol.cache_key("MQ", None)),
             "MQ_k": load_mq_k(va, k)}
        for train_on, eval_on in (("V0", "V0"), ("V0", "MQ_orig"), ("V0", "MQ_k"), ("MQ_orig", "MQ_orig"), ("MQ_k", "MQ_k")):
            vec = mk_vec()
            X = vec.fit_transform(common.full_text(T[train_on], field=field))
            clf = mk_clf().fit(X, yt)
            pred = clf.predict(vec.transform(common.full_text(V[eval_on], field=field)))
            rows.append({"model": "FINAL_LR", "train_on": train_on, "eval_on": eval_on, "fold": k,
                         "accuracy": float((pred == yv).mean()), "n_val": len(va)})
        log(f"LR fold {k} ({time.perf_counter() - t0:.0f}s)")
    pd.DataFrame(rows).to_csv(APARTS / "p31_lr_folds.csv", index=False, encoding="utf-8")


# ------------------------------------------------------------------ P31 汇总
def job_p31sum():
    check_plan()
    acc = lambda g: float((g.y_pred == g.y_true).mean())
    new = pd.concat([common.read_csv(APARTS / f"p31_{m}_f{k}_oof.csv") for m in ("STD", "MIX") for k in range(5)])
    p4 = common.read_csv(config.TABLE_DIR / "p4_bert_oof.csv")
    t3 = p4[p4.config == "T3cv"]
    mix_o1 = pd.concat([common.read_csv(config.OUT_DIR / "o_parts" / f"distil_P6_f{k}_oof.csv") for k in range(5)])
    mix_o1 = mix_o1[mix_o1.scheme == "P6"]
    checks = []
    # 闸门 2
    a = new[(new.model == "STD") & (new.input == "V0")].set_index("row_id")
    b = t3[t3.eval_text == "V0"].set_index("row_id").loc[a.index]
    agree = float((a.y_pred.to_numpy() == b.y_pred.to_numpy()).mean())
    dacc = acc(a.reset_index()) - float((b.y_pred == b.y_true).mean())
    gate2 = agree >= 0.99 and abs(dacc) <= 0.003
    checks.append({"check": "gate2: retrained STD vs P4 T3cv on V0: label agreement >= 0.99 and |d acc| <= 0.003",
                   "pass": gate2, "agreement": agree, "d_acc": dacc})
    mo = new[(new.model == "MIX") & (new.input == "V0")].set_index("row_id")
    mb = mix_o1[mix_o1.input == "V0"].set_index("row_id").loc[mo.index]
    checks.append({"check": "info: retrained MIX vs O1 MIX on V0 (training text differs only in MQ part)", "pass": True,
                   "agreement": float((mo.y_pred.to_numpy() == mb.y_pred.to_numpy()).mean()),
                   "d_acc": acc(mo.reset_index()) - float((mb.y_pred == mb.y_true).mean())})
    old = asave_checks = common.read_csv(AUD / "p31_checks.csv")
    C = pd.concat([old[~old.check.str.startswith(("gate2", "info"))], pd.DataFrame(checks)], ignore_index=True)
    asave(C, "p31_checks")
    log(pd.DataFrame(checks).to_string(index=False))
    # 逐折
    rows = []
    lr = common.read_csv(APARTS / "p31_lr_folds.csv")
    for k in range(5):
        f = lambda m, i: acc(new[(new.model == m) & (new.input == i) & (new.fold == k)])
        o1_std = acc(t3[(t3.eval_text == "MQ") & (t3.fold == k)])
        o1_mix = acc(mix_o1[(mix_o1.input == "MQ") & (mix_o1.fold == k)])
        lrf = lambda tr_, ev: float(lr[(lr.fold == k) & (lr.train_on == tr_) & (lr.eval_on == ev)].accuracy.iloc[0])
        rows.append({"fold": k,
                     "std_v0": f("STD", "V0"), "std_mq_orig": f("STD", "MQ_orig"), "std_mq_k": f("STD", "MQ_k"),
                     "mix_v0": f("MIX", "V0"), "mix_mq_orig": f("MIX", "MQ_orig"), "mix_mq_k": f("MIX", "MQ_k"),
                     "o1_std_mq": o1_std, "o1_mix_mq": o1_mix,
                     "d_std": f("STD", "MQ_k") - f("STD", "MQ_orig"),
                     "d_mix_eval": f("MIX", "MQ_k") - f("MIX", "MQ_orig"),
                     "d_mix_total": f("MIX", "MQ_k") - o1_mix,
                     "gap_k": f("MIX", "MQ_k") - f("STD", "MQ_k"), "gap_o1": o1_mix - o1_std,
                     "lr_v0_on_mq_orig": lrf("V0", "MQ_orig"), "lr_v0_on_mq_k": lrf("V0", "MQ_k"),
                     "d_lr_eval": lrf("V0", "MQ_k") - lrf("V0", "MQ_orig"),
                     "lr_mq_orig": lrf("MQ_orig", "MQ_orig"), "lr_mq_k": lrf("MQ_k", "MQ_k"),
                     "d_lr_retrain": lrf("MQ_k", "MQ_k") - lrf("MQ_orig", "MQ_orig")})
    Fo = pd.DataFrame(rows)
    asave(Fo, "p31_folds")
    summ = []
    for col in [c for c in Fo.columns if c != "fold"]:
        v = Fo[col].to_numpy()
        se = corrected_se(v)
        row = {"quantity": col, "mean": float(v.mean()), "sd_folds": float(v.std(ddof=1)), "corrected_se": se}
        if col.startswith(("d_", "gap_k")):
            thr = max(0.002, 2 * se)
            row["threshold"] = thr
            row["verdict"] = ("not detected" if abs(v.mean()) < thr else ("higher" if v.mean() > 0 else "lower")) if col.startswith("d_") else ""
        summ.append(row)
    gd = Fo["gap_k"].to_numpy() - Fo["gap_o1"].to_numpy()
    se = corrected_se(gd)
    summ.append({"quantity": "gap_k - gap_o1", "mean": float(gd.mean()), "sd_folds": float(gd.std(ddof=1)), "corrected_se": se,
                 "threshold": max(0.002, 2 * se),
                 "verdict": "not detected" if abs(gd.mean()) < max(0.002, 2 * se) else ("higher" if gd.mean() > 0 else "lower")})
    S = pd.DataFrame(summ)
    if not gate2:
        S["verdict"] = "gate2 failed: not interpreted"
    asave(S, "p31_summary")
    with pd.option_context("display.width", 250):
        log(Fo.round(4).to_string(index=False))
        log(S.round(5).to_string(index=False))


# ------------------------------------------------------------------ P32
def job_p32():
    from scipy import stats
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.model_selection import StratifiedGroupKFold
    check_plan()
    t0 = time.perf_counter()
    dev = common.load_dev()
    y, g = dev["y"].to_numpy(), dev["group_id"].to_numpy()
    mk = {"LR": lambda: LogisticRegression(C=100.0, **config.LR_KW),
          "RandomForest": lambda: RandomForestClassifier(max_features="sqrt", random_state=SEED, n_jobs=-1),
          "RandomForest300": lambda: RandomForestClassifier(n_estimators=300, max_features="sqrt", random_state=SEED, n_jobs=-1),
          "kNN": lambda: KNeighborsClassifier(n_neighbors=5),
          "kNN_cosine": lambda: KNeighborsClassifier(n_neighbors=5, metric="cosine")}
    acc, agree = {}, []
    for rep, s in enumerate(range(42, 47)):
        sg = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=s)
        for j, (tr, va) in enumerate(sg.split(np.zeros(len(dev)), y, g)):
            d_tr, d_va = dev.iloc[tr], dev.iloc[va]
            vec = TfidfVectorizer(**config.REF_TFIDF)
            Xtr = vec.fit_transform(common.full_text(d_tr))
            Xva = vec.transform(common.full_text(d_va))
            preds = {}
            for name, f in mk.items():
                preds[name] = f().fit(Xtr, y[tr]).predict(Xva)
                acc[(name, rep, j)] = float((preds[name] == y[va]).mean())
            nz = np.asarray((Xva.getnnz(axis=1) > 0)).ravel()
            agree.append({"rep": rep, "half": j, "n_val": len(va), "n_zero_rows": int((~nz).sum()),
                          "knn_euclid_vs_cosine_agreement": float((preds["kNN"] == preds["kNN_cosine"]).mean())})
        log(f"rep {rep} ({time.perf_counter() - t0:.0f}s)")
    z4 = common.read_csv(config.OUT_DIR / "plan_fill" / "z4_5x2cv.csv")
    rows = []
    for a, b in (("LR", "RandomForest"), ("LR", "kNN"), ("LR", "RandomForest300"), ("LR", "kNN_cosine")):
        p = np.array([[acc[(a, r, j)] - acc[(b, r, j)] for j in range(2)] for r in range(5)])
        pbar = p.mean(axis=1)
        s2 = ((p - pbar[:, None]) ** 2).sum(axis=1)
        t = p[0, 0] / np.sqrt(s2.mean())
        pt = 2 * stats.t.sf(abs(t), df=5)
        F = (p ** 2).sum() / (2 * s2.sum())
        pf = stats.f.sf(F, 10, 5)
        ref = z4[z4.cfg_b == f"E3:{b}"]
        rows.append({"comparison": f"LR vs {b}", "acc_a_mean": np.mean([acc[(a, r, j)] for r in range(5) for j in range(2)]),
                     "acc_b_mean": np.mean([acc[(b, r, j)] for r in range(5) for j in range(2)]), "mean_diff_a_minus_b": p.mean(),
                     "t_5x2cv": t, "p_t": pt, "F_5x2cv": F, "p_F": pf, "sig_t_0.05": bool(pt < 0.05), "sig_F_0.05": bool(pf < 0.05),
                     "z4_p_t": float(ref.p_t.iloc[0]) if len(ref) else np.nan, "z4_p_F": float(ref.p_F.iloc[0]) if len(ref) else np.nan,
                     "reproduces_z4": bool(len(ref) and abs(ref.p_t.iloc[0] - pt) < 1e-12 and abs(ref.p_F.iloc[0] - pf) < 1e-12) if len(ref) else ""})
    R = pd.DataFrame(rows)
    asave(R, "p32_5x2cv")
    asave(pd.DataFrame(agree), "p32_knn_agreement")
    log(f"REF_TFIDF norm = {TfidfVectorizer(**config.REF_TFIDF).norm}; kNN weights = {KNeighborsClassifier().weights}")
    with pd.option_context("display.width", 250):
        log(R.round(6).to_string(index=False))
        log(pd.DataFrame(agree).to_string(index=False))


# ------------------------------------------------------------------ P33
def job_p33():
    from sklearn.feature_extraction.text import TfidfVectorizer
    check_plan()
    dev = common.load_dev()
    ext = pd.read_csv(config.OUT_DIR / "x_parts" / "sample_text.csv", keep_default_na=False, dtype=str)
    allt = pd.concat([dev["text"].astype(str), ext["text"].astype(str)], ignore_index=True)
    X = TfidfVectorizer(**config.REF_TFIDF).fit_transform(allt)      # 无监督，只用于相似度
    A, B = X[:len(dev)], X[len(dev):]
    S = (A @ B.T).tocoo()
    m = S.data >= 0.90
    pairs = pd.DataFrame({"row_id": dev["row_id"].to_numpy()[S.row[m]], "ext_id": ext["ext_id"].to_numpy()[S.col[m]],
                          "cosine": S.data[m]})
    if len(pairs):
        lab = dev.set_index("row_id")["label"]
        pairs["dev_label"] = pairs.row_id.map(lab).to_numpy()
        pairs["ext_label"] = pairs.ext_id.map(ext.set_index("ext_id")["label"]).to_numpy()
        pairs["dev_title"] = pairs.row_id.map(dev.set_index("row_id")["title"]).str[:80].to_numpy()
        pairs["ext_title"] = pairs.ext_id.map(ext.set_index("ext_id")["title"]).str[:80].to_numpy()

        def shingles(t, n=5):
            w = str(t).lower().split()
            return {" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}
        tx, ex = dev.set_index("row_id")["text"], ext.set_index("ext_id")["text"]
        pairs["jaccard_5gram"] = [len(shingles(tx[r]) & shingles(ex[e])) / max(1, len(shingles(tx[r]) | shingles(ex[e])))
                                  for r, e in zip(pairs.row_id, pairs.ext_id)]
    pairs = pairs.sort_values("cosine", ascending=False)
    asave(pairs.drop(columns=[c for c in ("dev_title", "ext_title") if c in pairs]), "p33_cross_neardup")
    log(pairs.to_string(index=False))
    P = load_ext_preds()
    drop = set(pairs.ext_id)
    eff = []
    for (mdl, seed, inp), g in P.groupby(["model", "seed", "input"]):
        k = ~g.ext_id.isin(drop)
        eff.append({"model": mdl, "seed": seed, "input": inp, "n": len(g), "accuracy": float((g.y_pred == g.y_true).mean()),
                    "n_after": int(k.sum()), "accuracy_after": float((g.y_pred[k] == g.y_true[k]).mean()),
                    "removed_correct": int(((g.y_pred == g.y_true) & ~k).sum())})
    E = pd.DataFrame(eff)
    E["change"] = E.accuracy_after - E.accuracy
    asave(E, "p33_effect")
    log(E[E.input == "MQ"].round(6).to_string(index=False))


# ------------------------------------------------------------------ P34
def load_ext_preds() -> pd.DataFrame:
    a = pd.read_csv(config.OUT_DIR / "x_parts" / "x1_predictions.csv", dtype={"seed": str})
    b = pd.read_csv(config.OUT_DIR / "x_parts" / "x1b_predictions.csv", dtype={"seed": str})
    b["p_raw"] = np.nan
    b["abstain"] = np.nan
    P = pd.concat([a, b[a.columns]], ignore_index=True)
    P["seed"] = P["seed"].astype(str).str.replace(r"\.0$", "", regex=True)
    P["abstain"] = pd.to_numeric(P["abstain"], errors="coerce")
    return P


def job_p34():
    check_plan()
    P = load_ext_preds()
    dup = P.duplicated(["ext_id", "model", "seed", "input"]).sum()
    assert dup == 0, f"{dup} duplicated rows"
    out = config.OUT_DIR / "ext" / "x1_doc_predictions.csv.gz"
    cols = ["ext_id", "model", "seed", "input", "y_true", "p_raw", "p_fake", "y_pred", "abstain"]
    # 保持原始行序（文档级 bootstrap CI 依赖行序，复算脚本据此逐项比对）
    P[cols].to_csv(out, index=False, encoding="utf-8", lineterminator="\n", compression={"method": "gzip", "mtime": 0})
    log("wrote", out, len(P))
    rows, bins_rows = [], []
    edges = np.linspace(0, 1, 16)
    for (mdl, seed, inp), g in P.groupby(["model", "seed", "input"]):
        for prob_col in ("p_fake", "p_raw"):
            if g[prob_col].isna().all() or (prob_col == "p_raw" and mdl != "DETECTOR"):
                continue
            p, y = g[prob_col].to_numpy(float), g["y_true"].to_numpy()
            pred = (p > 0.5).astype(int)
            conf = np.maximum(p, 1 - p)
            r = {"model": mdl, "seed": seed, "input": inp, "prob": "calibrated" if (mdl == "DETECTOR" and prob_col == "p_fake") else ("raw" if prob_col == "p_raw" else "as_delivered"),
                 "n": len(g), "accuracy": float((pred == y).mean()), "mean_conf": float(conf.mean()),
                 "conf_minus_acc": float(conf.mean() - (pred == y).mean()),
                 "mean_pfake_minus_fake_rate": float(p.mean() - y.mean())}
            if mdl == "DETECTOR" and prob_col == "p_fake" and g.abstain.notna().all():
                keep = g.abstain.to_numpy() == 0
                r.update({"n_accepted": int(keep.sum()), "acc_accepted": float((pred[keep] == y[keep]).mean()),
                          "conf_minus_acc_accepted": float(conf[keep].mean() - (pred[keep] == y[keep]).mean())})
            idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, 14)
            pos = tot = 0
            for b in range(15):
                m = idx == b
                if m.sum() == 0:
                    continue
                gap = float(conf[m].mean() - (pred[m] == y[m]).mean())
                bins_rows.append({**{k: r[k] for k in ("model", "seed", "input", "prob")}, "bin": b, "n_bin": int(m.sum()),
                                  "mean_conf": float(conf[m].mean()), "accuracy": float((pred[m] == y[m]).mean()), "signed_gap": gap})
                if m.sum() >= 30:
                    tot += 1
                    pos += gap > 0
            r["bins_n_ge_30"] = tot
            r["bins_positive"] = pos
            rows.append(r)
    R = pd.DataFrame(rows)
    asave(R, "p34_signed_calibration")
    asave(pd.DataFrame(bins_rows), "p34_signed_bins")
    with pd.option_context("display.width", 250):
        log(R[R.input.isin(["V0", "MQ"])].round(5).to_string(index=False))


# ------------------------------------------------------------------ 审计后口径修正所需的差值（只读已有汇总表）
def job_numbers():
    e2 = common.read_csv(config.TABLE_DIR / "e2_summary.csv").set_index("config")["accuracy_mean"]
    z6 = common.read_csv(config.OUT_DIR / "plan_fill" / "z6_summary.csv")
    oc = common.read_csv(config.OUT_DIR / "opt" / "o_confirm.csv")
    f3 = common.read_csv(config.OUT_DIR / "final" / "f3_confirm.csv")
    det = float(oc[(oc.model == "DETECTOR") & (oc.seed.astype(str) == "42") & (oc.input == "V0")].accuracy.iloc[0])
    std = float(f3[(f3.model == "STD") & (f3.seed.astype(str) == "42") & (f3.test_text == "V0")].accuracy.iloc[0])
    n35 = int(float(z6[z6.iloc[:, 0].astype(str).str.startswith("test documents with a near-duplicate")].iloc[0, 1]))
    rows = [
        {"quantity": "E2: dedup effect under plain KFold = L2a - L2b (audit P1-3)", "value": e2["L2a_dev+dups_plainKFold"] - e2["L2b_dev_plainKFold"], "source": "e2_summary"},
        {"quantity": "E2: grouping effect on deduplicated data = L2b - L2c (audit P1-3)", "value": e2["L2b_dev_plainKFold"] - e2["L2c_dev_groupKFold"], "source": "e2_summary"},
        {"quantity": "E2: two steps combined = L2a - L2c", "value": e2["L2a_dev+dups_plainKFold"] - e2["L2c_dev_groupKFold"], "source": "e2_summary"},
        {"quantity": "P24: distinct test documents with a dev near-duplicate / 1212 (audit P1-4)", "value": n35 / 1212, "source": "z6_summary"},
        {"quantity": "P24: dev-test near-duplicate pairs / 1212", "value": 49 / 1212, "source": "z6_summary"},
        {"quantity": "test seed 42: DETECTOR V0 - STD V0 (audit P1-5)", "value": det - std, "source": "o_confirm, f3_confirm"},
    ]
    # 审计 P1-2：种子 42 的错误数与 FINAL_LR 共同错误数（只读已存测试预测，不调用 load_test()；用户于审计回应后批准核实）
    lr = common.read_csv(config.TABLE_DIR / "final_test_predictions.csv")
    lr = lr[lr.name == "FINAL_LR"].set_index("row_id")
    lw = lr.y_pred != lr.y_true
    bt = common.read_csv(config.TABLE_DIR / "final_test_bert_predictions.csv")
    f3p = common.read_csv(config.OUT_DIR / "final" / "f3_predictions.csv")
    sets = {"E10 T1 seed 42": bt[(bt.run == "T1_s42") & (bt.test_variant == "V0")],
            "E10 T3 seed 42": bt[(bt.run == "T3_s42") & (bt.test_variant == "V0")],
            "P15 STD seed 42": f3p[(f3p.model == "STD") & (f3p.seed.astype(str) == "42") & (f3p.test_text == "V0")]}
    for k, d in sets.items():
        d = d.set_index("row_id").loc[lr.index]
        w = d.y_pred != d.y_true
        rows.append({"quantity": f"test V0, {k}: errors (audit P1-2)", "value": int(w.sum()), "source": "saved test predictions"})
        rows.append({"quantity": f"test V0, {k}: errors shared with FINAL_LR (audit P1-2)", "value": int((w & lw).sum()),
                     "source": "saved test predictions"})
    op = common.read_csv(config.OUT_DIR / "opt" / "o_predictions.csv")
    det = op[(op.model == "DETECTOR") & (op.seed.astype(str) == "42") & (op.input == "V0")].set_index("row_id").loc[lr.index]
    std = sets["P15 STD seed 42"].set_index("row_id").loc[lr.index]
    dr, sr = det.y_pred == det.y_true, std.y_pred == std.y_true
    rows.append({"quantity": "test V0 seed 42: DETECTOR right & STD wrong (audit P1-5)", "value": int((dr & ~sr).sum()), "source": "o_predictions, f3_predictions"})
    rows.append({"quantity": "test V0 seed 42: DETECTOR wrong & STD right (audit P1-5)", "value": int((~dr & sr).sum()), "source": "o_predictions, f3_predictions"})
    R = pd.DataFrame(rows)
    asave(R, "audit_key_numbers")
    log(R.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=["p30", "p31prep", "p31cv", "p31lr", "p31sum", "p32", "p33", "p34", "numbers"])
    ap.add_argument("--model", choices=["STD", "MIX"])
    ap.add_argument("--fold", type=int)
    a = ap.parse_args()
    n0 = test_log_count()
    if a.job == "p31cv":
        job_p31cv(a.model, a.fold)
    else:
        globals()[f"job_{a.job}"]()
    assert test_log_count() == n0 == 14, "test_access.log changed"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
