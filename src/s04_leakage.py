# -*- coding: utf-8 -*-
"""Task 4 / E2：泄漏演示。L1（orig_id 单列）；L2a/L2b/L2c（重复样本与分组划分）。"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

import config
import common


def with_plain_kfold(df: pd.DataFrame) -> pd.DataFrame:
    """L2a / L2b 故意不看分组：普通 StratifiedKFold；每行视为独立一组，以便复用 cv_evaluate。"""
    d = df.copy().reset_index(drop=True)
    d["group_id"] = np.arange(len(d))
    d["cv_fold"] = -1
    skf = StratifiedKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=config.SEED)
    for k, (_, va) in enumerate(skf.split(np.zeros(len(d)), d["y"].to_numpy())):
        d.loc[va, "cv_fold"] = k
    return d


def main():
    t0 = time.perf_counter()
    dev = common.load_dev()
    y = dev["y"].to_numpy()

    # L1：全项目唯一允许读 orig_id 的地方
    rows = []
    for k, tr, va in common.iter_folds(dev):
        X = dev[["orig_id"]].to_numpy()
        clf = DecisionTreeClassifier(max_depth=1, random_state=config.SEED).fit(X[tr], y[tr])
        pred = clf.predict(X[va])
        m = common.compute_metrics(y[va], pred, clf.predict_proba(X[va])[:, 1])
        rows.append({"exp_id": "E2", "config": "L1_orig_id_stump", "fold": k, **m, "n_train": len(tr), "n_val": len(va),
                     "n_features": 1, "fit_time_s": 0.0, "train_accuracy": float((clf.predict(X[tr]) == y[tr]).mean()),
                     "threshold": float(clf.tree_.threshold[0])})
    l1 = pd.DataFrame(rows)
    assert (l1["accuracy"] == 1.0).all(), l1["accuracy"].tolist()

    vec = lambda: TfidfVectorizer(**config.REF_TFIDF)
    lr = {"B2_REF_LR_C1": lambda: LogisticRegression(C=1.0, **config.LR_KW)}

    # L2a：开发集 + 其被去重删掉的副本
    dropped = common.read_csv(config.DATA_DIR / "news_dropped.csv")
    dup = dropped[(dropped["reason"] == "duplicate") & dropped["dup_of"].isin(dev["row_id"])]
    raw = pd.read_csv(config.RAW_CSV, keep_default_na=False, encoding="utf-8")
    raw = raw.rename(columns={raw.columns[0]: "orig_id"})
    raw["row_id"] = np.arange(len(raw))
    add = raw.set_index("row_id").loc[dup["row_id"], ["orig_id", "title", "text", "label"]].reset_index()
    add["y"] = (add["label"] == config.POS_LABEL).astype(int)
    add["n_tok"] = 0
    add["group_id"] = -1
    add["cv_fold"] = -1
    l2a_df = with_plain_kfold(pd.concat([dev, add[dev.columns]], ignore_index=True))
    l2a = common.cv_evaluate(l2a_df, common.full_text(l2a_df), vec, lr, "E2").assign(config="L2a_dev+dups_plainKFold")
    # L2b：去重后的开发集，普通 StratifiedKFold
    l2b_df = with_plain_kfold(dev)
    l2b = common.cv_evaluate(l2b_df, common.full_text(l2b_df), vec, lr, "E2").assign(config="L2b_dev_plainKFold")
    # L2c：正式协议
    l2c = common.cv_evaluate(dev, common.full_text(dev), vec, lr, "E2").assign(config="L2c_dev_groupKFold")

    folds = pd.concat([l1, l2a, l2b, l2c], ignore_index=True)
    summ = common.summarize(folds, "config")
    summ["n_rows"] = [len(dev), len(l2a_df), len(dev), len(dev)]
    common.save_table(folds, "e2_folds")
    common.save_table(summ, "e2_summary")

    # 通过标准：L2c 与 Task 3 的 B2 完全一致
    e1 = common.read_csv(config.TABLE_DIR / "e1_folds.csv")
    b2 = e1[e1.config == "B2_REF_LR_C1"].sort_values("fold")["accuracy"].to_numpy()
    assert np.allclose(l2c.sort_values("fold")["accuracy"].to_numpy(), b2, atol=1e-12), "L2c != B2"
    common.record_runtime("s04_leakage", time.perf_counter() - t0)
    print(f"L2a added duplicate rows: {len(add)}")
    print(summ[["config", "n_rows", "accuracy_mean", "accuracy_std"]].round(4).to_string(index=False))
    print("L1 thresholds:", l1["threshold"].tolist())


if __name__ == "__main__":
    main()
