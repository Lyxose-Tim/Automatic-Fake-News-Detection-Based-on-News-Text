# -*- coding: utf-8 -*-
"""Task 8 / E6：捷径消融（最终模型 = F_best + L2 LR(C_best)）；写出 E7 候选名单 finalists.json。"""
import sys
import json
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

import config
import common

TRUNC = [50, 100, 200, 400]


def self_check():
    """V4 掩码自检：手写样例包含全部掩码目标。"""
    title = "BREAKING: CNN and Reuters report on October 3, 2016 (VIDEO)"
    body = ("  WASHINGTON — By John Smith of Breitbart. <a href=\"http://x.com\">link</a> <b>bold</b> "
            "Read more at https://www.example.com/story and www.foo.org, follow @someone pic.twitter.com/abc123 "
            "Google Pinterest Digg Linkedin Reddit Stumbleupon Print Delicious Pocket Tumblr "
            "“quoted” ‘text’ (CNN) The Associated Press, AP, Fox News, NPR, RT and Sputnik said on Monday, "
            "November 8, 2016 that the New York Times, Washington Post and Politico agreed.\n"
            + "\n".join(config.SELF_CHECK_TEMPLATES + config.SELF_CHECK_V1_LINES) + "\nThe story continues here.")
    t4 = common.mask_string(title, "V4", is_body=False)
    b4 = common.mask_string(body, "V4", is_body=True)
    out = t4 + "\n" + b4
    for bad in ["CNN", "http", "@", "2016", "October", "November", "Monday", "<", "href", "Reuters", "Breitbart",
                "Associated Press", "Fox News", "WASHINGTON", "By John", "Pinterest", "“", "’"] \
            + config.SELF_CHECK_TEMPLATES + config.SELF_CHECK_V1_LINES:
        assert bad not in out, f"V4 self-check failed: {bad!r} survived in: {out!r}"
    assert "The story continues here." in out, "V4 removed ordinary content"
    return out


def run_cv(dev, fcfg, C, name, fit_variant="V0", val_variant=None, max_tokens=None, oof=False):
    """注意：val_variant 为 None 时验证文本与训练文本同变体。"""
    y = dev["y"].to_numpy()
    rows, preds = [], []
    for k, tr, va in common.iter_folds(dev):
        _, (Xtr, Xva) = common.featurize(fcfg, dev.iloc[tr], [dev.iloc[tr], (dev.iloc[va], val_variant or fit_variant)],
                                         fit_variant=fit_variant, max_tokens=max_tokens)
        clf = LogisticRegression(C=C, penalty="l2", **config.LR_KW)
        t0 = time.perf_counter()
        clf.fit(Xtr, y[tr])
        ft = time.perf_counter() - t0
        pred = clf.predict(Xva)
        sc = clf.decision_function(Xva)
        rows.append({"exp_id": "E6", "config": name, "fold": k, **common.compute_metrics(y[va], pred, sc),
                     "n_train": len(tr), "n_val": len(va), "n_features": Xtr.shape[1], "fit_time_s": round(ft, 3),
                     "train_accuracy": float((clf.predict(Xtr) == y[tr]).mean())})
        if oof:
            preds.append(pd.DataFrame({"row_id": dev["row_id"].to_numpy()[va], "y_true": y[va], "y_pred": pred,
                                       "y_score": sc, "n_tok": dev["n_tok"].to_numpy()[va]}))
    out = pd.DataFrame(rows)
    print(f"  {name}: acc {out['accuracy'].mean():.4f} ± {out['accuracy'].std():.4f}", flush=True)
    return (out, pd.concat(preds, ignore_index=True)) if oof else out


JOBS = {"same:V0": dict(fit_variant="V0", oof=True), "same:V1": dict(fit_variant="V1"),
        "same:V2": dict(fit_variant="V2"), "same:V3": dict(fit_variant="V3"), "same:V4": dict(fit_variant="V4"),
        "transfer:V0->V4": dict(fit_variant="V0", val_variant="V4")}
JOBS.update({f"truncate:{n}": dict(fit_variant="V0", max_tokens=n) for n in TRUNC})
PART_DIR = config.OUT_DIR / "e6_parts"


def part_path(name):
    return PART_DIR / (name.replace(":", "_").replace("->", "_to_") + ".csv")


def main():
    """分批运行（单次前台 ≤ 10 分钟）：--jobs a,b 只算指定配置并缓存到 outputs/e6_parts/；全部齐了才汇总。"""
    t0 = time.perf_counter()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    sample = self_check()
    print("self-check V4 output:", repr(sample[:200]))
    PART_DIR.mkdir(parents=True, exist_ok=True)
    want = list(JOBS)
    if "--jobs" in sys.argv:
        want = sys.argv[sys.argv.index("--jobs") + 1].split(",")
        assert all(w in JOBS for w in want), want
    dev = common.load_dev()
    fcfg = json.load(open(config.OUT_DIR / "f_best.json", encoding="utf-8"))
    cb = json.load(open(config.OUT_DIR / "c_best.json", encoding="utf-8"))
    C = float(cb["C_best"])
    for name in want:
        if part_path(name).exists():
            continue
        t1 = time.perf_counter()
        res = run_cv(dev, fcfg, C, name, **JOBS[name])
        if JOBS[name].get("oof"):
            res, oof_ = res
            oof_.to_csv(PART_DIR / "oof_V0.csv", index=False, encoding="utf-8")
        res.to_csv(part_path(name), index=False, encoding="utf-8")
        common.record_runtime(f"s08_shortcuts[{name}]", time.perf_counter() - t1)
    missing = [n for n in JOBS if not part_path(n).exists()]
    if missing:
        print("parts still missing:", missing)
        return

    folds = pd.concat([common.read_csv(part_path(n)) for n in JOBS], ignore_index=True)
    v0 = folds[folds.config == "same:V0"]
    oof = common.read_csv(PART_DIR / "oof_V0.csv")
    summ = common.summarize(folds, "config")
    common.save_table(folds, "e6_folds")
    common.save_table(summ, "e6_summary")

    # 通过标准：V0 == Task 7 中 C_best 的验证 accuracy
    e5 = common.read_csv(config.TABLE_DIR / "e5_path_folds.csv")
    ref = e5[e5.config == cb["config"]].sort_values("fold")["accuracy"].to_numpy()
    assert np.allclose(v0.sort_values("fold")["accuracy"].to_numpy(), ref, atol=1e-12), "E6 V0 != E5 C_best"

    # 分桶（V0 折外预测）
    oof["bucket"] = pd.cut(oof["n_tok"], bins=config.LEN_BINS, labels=config.LEN_LABELS, right=False)
    bk = oof.groupby("bucket", observed=False).apply(
        lambda d: pd.Series({"n": len(d), "n_fake": int(d.y_true.sum()), "accuracy": (d.y_true == d.y_pred).mean()}),
        include_groups=False).reset_index()
    common.save_table(bk, "e6_length_buckets")
    common.save_table(oof, "e6_oof_v0")

    # 图 7：变体、迁移、截断
    fig, ax = plt.subplots(figsize=(8, 3.8))
    s = summ.set_index("config")
    order = ["same:V0", "same:V1", "same:V2", "same:V3", "same:V4", "transfer:V0->V4"] + [f"truncate:{n}" for n in TRUNC]
    cols = ["#4f81bd"] * 5 + ["#c0504d"] + ["#9bbb59"] * len(TRUNC)
    ax.bar(range(len(order)), s.loc[order, "accuracy_mean"], yerr=s.loc[order, "accuracy_std"], color=cols, capsize=3)
    for i, m in enumerate(s.loc[order, "accuracy_mean"]):
        ax.text(i, m + 0.006, f"{m:.3f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([o.replace("same:", "").replace("truncate:", "first ") for o in order], rotation=30, ha="right", fontsize=8)
    ax.set_ylim(max(0.5, s.loc[order, "accuracy_mean"].min() - 0.08), 1.0)
    ax.set_ylabel("CV accuracy (mean ± std)")
    ax.set_title("E6 shortcut ablation: masks (blue), train V0 / validate V4 (red), body truncation (green)", fontsize=9)
    common.save_fig(fig, "fig07_shortcut_ablation")

    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.bar(bk["bucket"].astype(str), bk["accuracy"], color="#4f81bd")
    for i, (a, n) in enumerate(zip(bk["accuracy"], bk["n"])):
        ax.text(i, a + 0.005, f"{a:.3f}\n(n={n})", ha="center", fontsize=8)
    ax.set_ylim(max(0.5, bk["accuracy"].min() - 0.1), 1.02)
    ax.set_xlabel("body length (tokens)"); ax.set_ylabel("out-of-fold accuracy")
    ax.set_title("Final model accuracy by body length (V0, 5-fold OOF)")
    common.save_fig(fig, "fig10_accuracy_by_length")

    # E7 候选名单（11 个；C6 加 test_variant）
    e3best = common.read_csv(config.TABLE_DIR / "e3_best.csv")
    ref_fcfg = {"vectorizer": {k: (list(v) if isinstance(v, tuple) else v) for k, v in config.REF_TFIDF.items()},
                "field": "both", "consistency": False}
    fin = [
        {"name": "B0_dummy", "kind": "dummy", "estimator": "DummyClassifier", "params": {"strategy": "most_frequent"},
         "features": None, "train_variant": "V0", "test_variant": "V0"},
        {"name": "B1_style6_LR", "kind": "style", "estimator": "LogisticRegression", "params": {"C": 1.0},
         "features": "B1 six style features + StandardScaler", "train_variant": "V0", "test_variant": "V0"},
    ]
    for _, r in e3best.iterrows():
        hp_name, hp_val = r["hyperparam"].split("=")
        try:
            hp_val = float(hp_val)
            hp_val = int(hp_val) if r["model"] == "kNN" else hp_val
        except ValueError:
            pass
        fin.append({"name": f"E3_{r['model']}", "kind": "text", "estimator": r["model"], "params": {hp_name: hp_val},
                    "features": ref_fcfg, "train_variant": "V0", "test_variant": "V0"})
    fin += [
        {"name": "FINAL_LR", "kind": "text", "estimator": "LR", "params": {"C": C, "penalty": "l2"}, "features": fcfg,
         "train_variant": "V0", "test_variant": "V0"},
        {"name": "FINAL_LR_on_V4_test", "kind": "text", "estimator": "LR", "params": {"C": C, "penalty": "l2"},
         "features": fcfg, "train_variant": "V0", "test_variant": "V4", "same_model_as": "FINAL_LR"},
        {"name": "DESHORTCUT_LR_V4", "kind": "text", "estimator": "LR", "params": {"C": C, "penalty": "l2"},
         "features": fcfg, "train_variant": "V4", "test_variant": "V4"},
    ]
    for f in fin:
        if isinstance(f["features"], dict):
            f["features"] = {k: v for k, v in f["features"].items() if k in ("vectorizer", "field", "consistency")}
    json.dump(fin, open(config.OUT_DIR / "finalists.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    common.record_runtime("s08_shortcuts[assemble]", time.perf_counter() - t0)
    print(summ[["config", "accuracy_mean", "accuracy_std"]].round(4).to_string(index=False))
    print(bk.round(4).to_string(index=False))
    print("finalists:", [f["name"] for f in fin])


if __name__ == "__main__":
    main()
