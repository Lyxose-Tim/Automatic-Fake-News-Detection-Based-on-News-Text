# -*- coding: utf-8 -*-
"""Task 3 / E1：基线 B0、B1、B1c、B2。"""
import sys
import re
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import config
import common

TOK = re.compile(r"[a-z0-9']+")
B1_FEATURES = ["log1p_body_tokens", "title_tokens", "upper_ratio", "excl_per_1k_words", "has_url", "newlines_per_1k_chars"]


def style_features(df: pd.DataFrame) -> np.ndarray:
    """B1 的 6 个手工风格特征（名单写死，重点防范 3）。"""
    text = df["text"].astype(str)
    title = df["title"].astype(str)
    n_tok = df["n_tok"].to_numpy()
    letters = text.map(lambda s: sum(c.isalpha() for c in s)).to_numpy()
    upper = text.map(lambda s: sum(c.isupper() for c in s)).to_numpy()
    feats = np.column_stack([
        np.log1p(n_tok),
        title.map(lambda s: len(TOK.findall(s.lower()))).to_numpy(),
        upper / np.maximum(letters, 1),
        text.str.count("!").to_numpy() / np.maximum(n_tok, 1) * 1000,
        text.str.contains(config.URL_PATTERN, regex=True).astype(int).to_numpy(),
        text.str.count("\n").to_numpy() / np.maximum(text.str.len().to_numpy(), 1) * 1000,
    ]).astype(float)
    assert feats.shape[1] == len(B1_FEATURES)
    return feats


def dense_cv(dev, make_X, make_clf, name):
    """非文本特征的单独 CV 循环；StandardScaler 只在训练折 fit。make_X(tr_df, va_df) -> (Xtr, Xva)。"""
    y = dev["y"].to_numpy()
    rows = []
    for k, tr, va in common.iter_folds(dev):
        Xtr, Xva = make_X(dev.iloc[tr], dev.iloc[va])
        assert Xtr.shape[0] == len(tr)
        sc = StandardScaler().fit(Xtr)
        Xtr, Xva = sc.transform(Xtr), sc.transform(Xva)
        clf = make_clf()
        t0 = time.perf_counter()
        clf.fit(Xtr, y[tr])
        ft = time.perf_counter() - t0
        pred = clf.predict(Xva)
        m = common.compute_metrics(y[va], pred, common.score_of(clf, Xva))
        rows.append({"exp_id": "E1", "config": name, "fold": k, **m, "n_train": len(tr), "n_val": len(va),
                     "n_features": Xtr.shape[1], "fit_time_s": round(ft, 3),
                     "train_accuracy": float((clf.predict(Xtr) == y[tr]).mean())})
    return pd.DataFrame(rows)


def main():
    t0 = time.perf_counter()
    dev = common.load_dev()
    y = dev["y"].to_numpy()
    folds = []

    # B0
    rows = []
    for k, tr, va in common.iter_folds(dev):
        clf = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(tr), 1)), y[tr])
        pred = clf.predict(np.zeros((len(va), 1)))
        m = common.compute_metrics(y[va], pred, clf.predict_proba(np.zeros((len(va), 1)))[:, 1])
        rows.append({"exp_id": "E1", "config": "B0_dummy", "fold": k, **m, "n_train": len(tr), "n_val": len(va),
                     "n_features": 0, "fit_time_s": 0.0, "train_accuracy": float((clf.predict(np.zeros((len(tr), 1))) == y[tr]).mean())})
    folds.append(pd.DataFrame(rows))

    lr1 = lambda: LogisticRegression(C=1.0, **config.LR_KW)
    # B1：6 个风格特征
    folds.append(dense_cv(dev, lambda a, b: (style_features(a), style_features(b)), lr1, "B1_style6_LR"))
    # B1c：2 个标题-正文一致性特征（C3）
    folds.append(dense_cv(dev, lambda a, b: tuple(common.consistency_features(a, a, b)), lr1, "B1c_consistency2_LR"))
    # B2：REF + LR(C=1)
    folds.append(common.cv_evaluate(dev, common.full_text(dev), lambda: TfidfVectorizer(**config.REF_TFIDF),
                                    {"B2_REF_LR_C1": lr1}, "E1"))

    folds = pd.concat(folds, ignore_index=True)
    summ = common.summarize(folds, "config")
    common.save_table(folds, "e1_folds")
    common.save_table(summ, "e1_summary")
    common.record_runtime("s03_baselines", time.perf_counter() - t0)
    print(summ[["config", "accuracy_mean", "accuracy_std", "f1_macro_mean", "roc_auc_mean"]].round(4).to_string(index=False))

    b0 = summ.loc[summ.config == "B0_dummy", "accuracy_mean"].item()
    assert 0.49 <= b0 <= 0.52, f"B0 accuracy {b0} outside 0.49-0.52"
    b2 = summ.loc[summ.config == "B2_REF_LR_C1", "accuracy_mean"].item()
    if not (0.85 <= b2 <= 0.985):
        print(f"STOP-CHECK TRIGGERED: B2 CV accuracy {b2:.4f} outside [0.85, 0.985]")
        sys.exit(2)
    print(f"STOP-CHECK OK: B2 CV accuracy {b2:.4f}")


if __name__ == "__main__":
    main()
