# -*- coding: utf-8 -*-
"""Task 9 / E8：最终模型的系数、捷径占比、测试集错分样本分析（不做任何选择，只读 s09 的预测）。"""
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
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

import config
import common


def main():
    t0 = time.perf_counter()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    fin = {f["name"]: f for f in json.load(open(config.OUT_DIR / "finalists.json", encoding="utf-8"))}
    f = fin["FINAL_LR"]
    fcfg = f["features"]
    dev = common.load_dev()
    test = common.load_test(tag="E8 error analysis (read-only, after E7)")
    vec, (Xdev, Xte) = common.featurize(fcfg, dev, [dev, test])
    clf = LogisticRegression(C=float(f["params"]["C"]), penalty="l2", **config.LR_KW).fit(Xdev, dev["y"].to_numpy())
    names = common.feature_names(vec, fcfg)
    coef = clf.coef_.ravel()

    # 与 s09 的预测一致性检查
    fp = common.read_csv(config.TABLE_DIR / "final_test_predictions.csv")
    fp = fp[fp.name == "FINAL_LR"].set_index("row_id").loc[test["row_id"]]
    assert (fp["y_pred"].to_numpy() == clf.predict(Xte)).all(), "retrained FINAL_LR differs from s09 predictions"

    # 系数图数据
    order = np.argsort(coef)
    top = pd.concat([
        pd.DataFrame({"direction": "FAKE", "rank": range(1, 31), "feature": names[order[::-1][:30]], "coef": coef[order[::-1][:30]]}),
        pd.DataFrame({"direction": "REAL", "rank": range(1, 31), "feature": names[order[:30]], "coef": coef[order[:30]]}),
    ], ignore_index=True)
    common.save_table(top, "e8_top_coefs")

    # 捷径占比：|coef| 最大的 100 个特征中，有多少个的开发集出现次数在 V4 掩码后减少过半
    idx100 = np.argsort(-np.abs(coef))[:100]
    feats100 = [n for n in names[idx100] if not n.startswith("__")]
    vkw = {k: (tuple(v) if k == "ngram_range" else v) for k, v in fcfg["vectorizer"].items()
           if k in ("lowercase", "ngram_range", "analyzer", "stop_words")}
    cv = CountVectorizer(vocabulary=feats100, **vkw)
    c0 = np.asarray(cv.transform(common.full_text(dev, "V0", field=fcfg["field"])).sum(axis=0)).ravel()
    c4 = np.asarray(cv.transform(common.full_text(dev, "V4", field=fcfg["field"])).sum(axis=0)).ravel()
    cnt = dict(zip(feats100, zip(c0, c4)))
    sh = pd.DataFrame({"rank": range(1, 101), "feature": names[idx100], "coef": coef[idx100]})
    sh["direction"] = np.where(sh["coef"] > 0, "FAKE", "REAL")
    sh["count_dev_V0"] = [cnt.get(n, (np.nan, np.nan))[0] for n in sh["feature"]]
    sh["count_dev_V4"] = [cnt.get(n, (np.nan, np.nan))[1] for n in sh["feature"]]
    sh["removed_share"] = 1 - sh["count_dev_V4"] / sh["count_dev_V0"].replace(0, np.nan)
    sh["is_shortcut"] = sh["removed_share"] > 0.5
    common.save_table(sh, "e8_shortcut_share")
    ssum = pd.DataFrame([{"top_k": 100, "n_shortcut": int(sh["is_shortcut"].sum()),
                          "n_shortcut_fake_dir": int((sh["is_shortcut"] & (sh["direction"] == "FAKE")).sum()),
                          "n_shortcut_real_dir": int((sh["is_shortcut"] & (sh["direction"] == "REAL")).sum()),
                          "rule": "removed_share = 1 - count(V4 dev text)/count(V0 dev text) > 0.5"}])
    common.save_table(ssum, "e8_shortcut_summary")

    # 错分样本
    prob = clf.predict_proba(Xte)[:, 1]
    pred = clf.predict(Xte)
    y = test["y"].to_numpy()
    err = np.where(pred != y)[0]
    rows = []
    for i in err:
        row = Xte[i].tocsr()
        j = row.indices
        v = row.data * coef[j]
        top5 = np.argsort(-np.abs(v))[:5]
        rows.append({"row_id": int(test["row_id"].iloc[i]), "title": test["title"].iloc[i],
                     "text_head300": test["text"].iloc[i][:300].replace("\n", " "),
                     "true": test["label"].iloc[i], "pred": "FAKE" if pred[i] == 1 else "REAL",
                     "prob_fake": round(float(prob[i]), 4), "prob_pred_class": round(float(max(prob[i], 1 - prob[i])), 4),
                     "n_tok": int(test["n_tok"].iloc[i]),
                     "top5_contrib": "; ".join(f"{names[j[t]]}:{v[t]:+.3f}" for t in top5)})
    errs = pd.DataFrame(rows)
    common.save_table(errs, "e8_errors")
    errs["bucket"] = pd.cut(errs["n_tok"], bins=config.LEN_BINS, labels=config.LEN_LABELS, right=False)
    tb = pd.cut(test["n_tok"], bins=config.LEN_BINS, labels=config.LEN_LABELS, right=False)
    es = pd.DataFrame({"bucket": config.LEN_LABELS,
                       "n_test": [int((tb == b).sum()) for b in config.LEN_LABELS],
                       "n_errors": [int((errs["bucket"] == b).sum()) for b in config.LEN_LABELS]})
    es["error_rate"] = es["n_errors"] / es["n_test"]
    es = pd.concat([es, pd.DataFrame([{"bucket": "ALL", "n_test": len(test), "n_errors": len(errs),
                                       "error_rate": len(errs) / len(test)}])], ignore_index=True)
    es["n_high_conf_errors(p>0.9)"] = [int(((errs["bucket"] == b) & (errs["prob_pred_class"] > 0.9)).sum()) for b in config.LEN_LABELS] \
        + [int((errs["prob_pred_class"] > 0.9).sum())]
    es["n_false_fake(REAL->FAKE)"] = [int(((errs["bucket"] == b) & (errs["true"] == "REAL")).sum()) for b in config.LEN_LABELS] \
        + [int((errs["true"] == "REAL").sum())]
    common.save_table(es, "e8_error_summary")

    ft = common.read_csv(config.TABLE_DIR / "final_test.csv")
    assert len(errs) == int(ft.loc[ft.name == "FINAL_LR", "n_errors"].item()), "e8_errors rows != FINAL_LR errors"

    fig, axes = plt.subplots(1, 2, figsize=(11, 7))
    for ax, d, col in ((axes[0], "FAKE", "#c0504d"), (axes[1], "REAL", "#4f81bd")):
        t = top[top.direction == d].iloc[::-1]
        ax.barh(t["feature"], t["coef"], color=col)
        ax.set_title(f"Top 30 words pushing towards {d}"); ax.set_xlabel("LR coefficient")
        ax.tick_params(axis="y", labelsize=8)
    common.save_fig(fig, "fig09_top_coefficients")

    common.record_runtime("s10_interpret", time.perf_counter() - t0)
    print(top.groupby("direction").head(12).to_string(index=False))
    print(ssum.to_string(index=False))
    print(es.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
