# -*- coding: utf-8 -*-
"""Task 6 / E4：特征消融（LR，C 取 E3 最优）。每次只改一个因素；按 A3 简单优先（配对比较）选 F_best。"""
import sys
import json
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import config
import common

REF = dict(config.REF_TFIDF)

# (配置名, 相对 REF 的覆盖参数, 输入字段)；每组按简单程度从简到繁排列（A3 / C4）。
# B 组四项都做 L2 归一化，唯一差别是加权方式（C5）。
GROUPS = {
    "A_field": [("A:title", {}, "title"), ("A:text", {}, "text"), ("A:title+text", {}, "both"),
                ("A:title+text+consistency", {}, "both+consistency")],
    "B_weighting": [("B:binary", dict(use_idf=False, binary=True, norm="l2", sublinear_tf=False), "both"),
                    ("B:count", dict(use_idf=False, norm="l2", sublinear_tf=False), "both"),
                    ("B:tfidf", dict(sublinear_tf=False), "both"),
                    ("B:tfidf+sublinear", {}, "both")],
    "C_ngram": [("C:word(1,1)", {}, "both"), ("C:word(1,2)", dict(ngram_range=(1, 2)), "both"),
                ("C:word(1,3)", dict(ngram_range=(1, 3)), "both"),
                ("C:char_wb(3,5)", dict(analyzer="char_wb", ngram_range=(3, 5)), "both")],
    "D_max_features": [("D:1000", dict(max_features=1000), "both"), ("D:5000", dict(max_features=5000), "both"),
                       ("D:20000", dict(max_features=20000), "both"), ("D:unlimited", {}, "both")],
    "E_stopwords": [("E:none", {}, "both"), ("E:english", dict(stop_words="english"), "both")],
}
REF_NAMES = {"A:title+text", "B:tfidf+sublinear", "C:word(1,1)", "D:unlimited", "E:none"}


def consistency_cv(dev, C):
    """A 组第 4 个配置：REF 矩阵横向拼接 2 个一致性特征；单独用 iter_folds 写循环，fit 只用训练折。"""
    y = dev["y"].to_numpy()
    rows = []
    for k, tr, va in common.iter_folds(dev):
        vec = TfidfVectorizer(**REF)
        Xtr = vec.fit_transform(common.full_text(dev.iloc[tr]))
        assert Xtr.shape[0] == len(tr)
        Xva = vec.transform(common.full_text(dev.iloc[va]))
        Ftr, Fva = common.consistency_features(dev.iloc[tr], dev.iloc[tr], dev.iloc[va])
        sc = StandardScaler().fit(Ftr)
        Xtr = sparse.hstack([Xtr, sparse.csr_matrix(sc.transform(Ftr))]).tocsr()
        Xva = sparse.hstack([Xva, sparse.csr_matrix(sc.transform(Fva))]).tocsr()
        clf = LogisticRegression(C=C, **config.LR_KW)
        t0 = time.perf_counter()
        clf.fit(Xtr, y[tr])
        ft = time.perf_counter() - t0
        pred = clf.predict(Xva)
        m = common.compute_metrics(y[va], pred, clf.decision_function(Xva))
        rows.append({"exp_id": "E4", "config": "A:title+text+consistency", "fold": k, **m, "n_train": len(tr),
                     "n_val": len(va), "n_features": Xtr.shape[1], "fit_time_s": round(ft, 3),
                     "train_accuracy": float((clf.predict(Xtr) == y[tr]).mean()),
                     "n_nonzero": int(np.count_nonzero(clf.coef_))})
    return pd.DataFrame(rows)


def main():
    t0 = time.perf_counter()
    dev = common.load_dev()
    e3best = common.read_csv(config.TABLE_DIR / "e3_best.csv")
    C = float(e3best.loc[e3best.model == "LR", "hyperparam"].item().split("=")[1])
    lr = lambda: LogisticRegression(C=C, **config.LR_KW)

    done = {}
    for g, cfgs in GROUPS.items():
        for name, ov, field in cfgs:
            key = "REF" if name in REF_NAMES else name
            if key in done or field == "both+consistency":
                continue
            texts = common.full_text(dev, field=field)
            kw = {**REF, **ov}
            f = common.cv_evaluate(dev, texts, lambda kw=kw: TfidfVectorizer(**kw), {key: lr}, "E4")
            done[key] = f
            print(f"  done {key}: acc {f['accuracy'].mean():.4f}", flush=True)
    done["A:title+text+consistency"] = consistency_cv(dev, C)

    rows = []
    for g, cfgs in GROUPS.items():
        for name, kw, field in cfgs:
            key = "REF" if name in REF_NAMES else name
            rows.append(done[key].assign(group=g, config=name, is_ref=name in REF_NAMES))
    folds = pd.concat(rows, ignore_index=True)
    summ = common.summarize(folds, ["group", "config"])
    common.save_table(folds, "e4_folds")
    common.save_table(summ, "e4_summary")

    # 通过标准：REF 行与 E3 中同 C 的 LR 一致
    e3 = common.read_csv(config.TABLE_DIR / "e3_folds.csv")
    e3lr = e3[e3.config == f"LR|C={e3best.loc[e3best.model == 'LR', 'hyperparam'].item().split('=')[1]}"]
    assert np.allclose(done["REF"].sort_values("fold")["accuracy"].to_numpy(),
                       e3lr.sort_values("fold")["accuracy"].to_numpy(), atol=1e-12), "REF != E3 LR"

    # 按组选择（简单优先 / 配对比较）
    dec_rows, winners = [], {}
    for g, cfgs in GROUPS.items():
        names = [n for n, _, _ in cfgs]
        chosen, log = common.choose_simplest(folds[folds.group == g], names)
        winners[g] = chosen
        for r in log:
            dec_rows.append({"group": g, **r, "chosen_after_step": chosen})
    dec = pd.DataFrame(dec_rows)
    common.save_table(dec, "e4_decisions")

    spec = {n: (ov, field) for cfgs in GROUPS.values() for n, ov, field in cfgs}
    vec = dict(REF)
    for g in ("B_weighting", "C_ngram", "D_max_features", "E_stopwords"):
        vec.update(spec[winners[g]][0])        # 各组覆盖的参数互不相交
    field_cfg = spec[winners["A_field"]][1]
    f_best = {
        "vectorizer": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vec.items()},
        "field": "both" if field_cfg == "both+consistency" else field_cfg,
        "consistency": field_cfg == "both+consistency",
        "C_used_in_E4": C,
        "winners": winners,
        "rule": "per factor group: start from the simplest config; a more complex config replaces the current one only "
                "if paired fold differences give d_mean >= 0.002 and d_mean > 2*SE (A3/C4). F_best = REF with each "
                "factor replaced by its group winner.",
        "decisions": dec.to_dict(orient="records"),
    }
    with open(config.OUT_DIR / "f_best.json", "w", encoding="utf-8") as fh:
        json.dump(f_best, fh, indent=2, ensure_ascii=False)

    fig, axes = plt.subplots(1, 5, figsize=(16, 3.6), sharey=True)
    for ax, (g, cfgs) in zip(axes, GROUPS.items()):
        s = summ[summ.group == g]
        cols = ["#c0504d" if c == winners[g] else "#4f81bd" for c in s["config"]]
        ax.bar(range(len(s)), s["accuracy_mean"], yerr=s["accuracy_std"], color=cols, capsize=3)
        ax.set_xticks(range(len(s)))
        ax.set_xticklabels([c.split(":", 1)[1] for c in s["config"]], rotation=35, ha="right", fontsize=8)
        ax.set_title(g, fontsize=9)
    lo = summ["accuracy_mean"].min() - 0.05
    axes[0].set_ylim(max(0.5, lo), 1.0)
    axes[0].set_ylabel("CV accuracy (mean ± std)")
    fig.suptitle(f"E4 feature ablation (LR, C={C}); red = selected by paired simplest-first rule", fontsize=10)
    common.save_fig(fig, "fig04_feature_ablation")

    common.record_runtime("s06_features", time.perf_counter() - t0)
    print(summ[["group", "config", "accuracy_mean", "accuracy_std", "n_features_mean"]].round(4).to_string(index=False))
    print("winners:", winners)
    print("F_best:", json.dumps({k: f_best[k] for k in ("vectorizer", "field", "consistency")}))


if __name__ == "__main__":
    main()
