# -*- coding: utf-8 -*-
"""公共接口：读数据、折迭代、文本掩码、指标、CV 评估、配对比较、统计检验、存表存图。
兼容 Python 3.9 / 3.11 / 3.13（base、task_adapter_pp、CUMCM 三个环境共用）。
"""
from __future__ import annotations

import datetime
import hashlib
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

METRICS = ["accuracy", "f1_macro", "precision_fake", "recall_fake", "f1_fake", "roc_auc"]

for _d in (config.DATA_DIR, config.TABLE_DIR, config.FIG_DIR, config.LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- 读写
def read_csv(path) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False, encoding="utf-8")


def save_table(df: pd.DataFrame, name: str) -> Path:
    path = config.TABLE_DIR / f"{name}.csv"
    df.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    return path


def save_fig(fig, name: str) -> Path:
    import matplotlib.pyplot as plt
    path = config.FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def record_runtime(stage: str, seconds: float) -> None:
    """把各脚本 / 阶段耗时追加到 outputs/tables/runtime.csv（RESULTS 第 1 节引用）。"""
    path = config.TABLE_DIR / "runtime.csv"
    row = pd.DataFrame([{"stage": stage, "seconds": round(float(seconds), 1),
                         "finished_at": datetime.datetime.now().isoformat(timespec="seconds"),
                         "python": sys.version.split()[0]}])
    if path.exists():
        old = read_csv(path)
        old = old[old["stage"] != stage]
        row = pd.concat([old, row], ignore_index=True)
    row.to_csv(path, index=False, encoding="utf-8")


def file_md5(path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def verify_splits_md5() -> None:
    expected = (config.DATA_DIR / "splits.md5").read_text(encoding="utf-8").strip()
    actual = file_md5(config.DATA_DIR / "splits.csv")
    assert actual == expected, f"splits.csv MD5 mismatch: {actual} != {expected}"


# ---------------------------------------------------------------- 数据
def _load_all() -> pd.DataFrame:
    clean = read_csv(config.DATA_DIR / "news_clean.csv")
    splits = read_csv(config.DATA_DIR / "splits.csv")
    df = clean.merge(splits, on="row_id", how="inner", validate="one_to_one")
    assert len(df) == len(clean) == len(splits)
    return df


def load_dev() -> pd.DataFrame:
    df = _load_all()
    df = df[df["split"] == "dev"].drop(columns="split").reset_index(drop=True)
    return df[["row_id", "orig_id", "title", "text", "label", "y", "n_tok", "group_id", "cv_fold"]]


def load_test(tag: str = "") -> pd.DataFrame:
    """唯一能读到测试行的入口；每次调用都写访问日志。"""
    df = _load_all()
    df = df[df["split"] == "test"].drop(columns="split").reset_index(drop=True)
    script = Path(sys.argv[0]).name
    line = f"{datetime.datetime.now().isoformat(timespec='seconds')}\t{script}\t{tag}\t{len(df)}\n"
    with open(config.LOG_DIR / "test_access.log", "a", encoding="utf-8") as f:
        f.write(line)
    return df[["row_id", "orig_id", "title", "text", "label", "y", "n_tok", "group_id", "cv_fold"]]


def iter_folds(df: pd.DataFrame):
    folds = df["cv_fold"].to_numpy()
    for k in range(config.N_FOLDS):
        tr = np.where(folds != k)[0]
        va = np.where(folds == k)[0]
        assert len(tr) + len(va) == len(df) and len(va) > 0
        assert not set(df["group_id"].iloc[tr]) & set(df["group_id"].iloc[va])
        yield k, tr, va


# ---------------------------------------------------------------- 文本与掩码
_RX = {}


def _rx(pattern: str):
    if pattern not in _RX:
        _RX[pattern] = re.compile(pattern)
    return _RX[pattern]


_GROUPS = {"V0": [], "V1": ["V1"], "V2": ["V2"], "V3": ["V3"], "V4": ["V1", "V2", "V3"]}


def mask_string(s: str, variant: str, is_body: bool) -> str:
    """按变体掩码单个字符串。V4 的执行顺序固定为 V1 → V2 → V3（见 A4-E6）。Q / M / MQ 为事后分析新增变体。"""
    if variant in _SPECIAL:
        return _mask_special(s, variant, is_body)
    for g in _GROUPS[variant]:
        if g == "V2":
            for p in config.MASK_V2:
                s = _rx(p).sub(" ", s)
            for k, v in config.QUOTE_MAP.items():
                s = s.replace(k, v)
        elif g == "V1":
            for p in config.MASK_V1:
                s = _rx(p).sub(" ", s)
            if is_body:
                for p in config.MASK_V1_HEAD:
                    s = _rx(p).sub(" ", s)
        elif g == "V3":
            for p in config.MASK_V3:
                s = _rx(p).sub(" ", s)
    return s


# ---- 事后分析 P3 / P4 新增变体（不改变 V0–V4）：Q = 只做 QUOTE_MAP；M = V4 的全部掩码但不做 QUOTE_MAP、
#      不留空格伪影；MQ = M 再做 QUOTE_MAP。M 的匹配过程与 V4 完全相同（同样替换为空格），同时记录每个替换字符
#      的位置；输出时把这些位置换成哨兵 \x00，再按规则清理：哨兵后面紧跟标点时连同两侧空白删去，其余替换为一个空格。
_SPECIAL = ("Q", "M", "MQ", "S")   # S（第三轮事后分析 P13）：只做 TYPO 中的空格归一化，不改引号、不掩码
_SENT_PUNCT = re.compile(r"(?:[ \t]*\x00)+[ \t]*(?=[,.;:!?%)\]'\"’”])")
_SENT_REST = re.compile(r"(?:[ \t]*\x00)+[ \t]*")


def _sub_track(rx, s, fl):
    ms = list(rx.finditer(s))
    if not ms:
        return s, fl
    out, nf, pos = [], bytearray(), 0
    for m in ms:
        a, b = m.span()
        out.append(s[pos:a])
        nf += fl[pos:a]
        out.append(" ")
        nf.append(1)
        pos = b
    out.append(s[pos:])
    nf += fl[pos:]
    return "".join(out), nf


def mask_tracked(s: str, is_body: bool, quote: bool):
    """与 mask_string(s, "V4") 相同的规则与顺序（V1 → V2 → V3），返回 (文本, 每个字符是否为掩码替换字符)。
    quote=True 时在 V2 之后做 QUOTE_MAP（结果应与 V4 逐字相同）。"""
    fl = bytearray(len(s))
    for p in config.MASK_V1:
        s, fl = _sub_track(_rx(p), s, fl)
    if is_body:
        for p in config.MASK_V1_HEAD:
            s, fl = _sub_track(_rx(p), s, fl)
    for p in config.MASK_V2:
        s, fl = _sub_track(_rx(p), s, fl)
    if quote:
        for k, v in config.QUOTE_MAP.items():
            s = s.replace(k, v)          # 单字符对单字符，位置标记不变
    for p in config.MASK_V3:
        s, fl = _sub_track(_rx(p), s, fl)
    assert len(s) == len(fl)
    return s, fl


def _mask_special(s: str, variant: str, is_body: bool) -> str:
    if variant == "S":
        s = re.sub(r"[ \t]+([,.;:!?%)\]])", r"\1", s)
        s = re.sub(r"([(\[])[ \t]+", r"\1", s)
        return re.sub(r"[ \t]{2,}", " ", s)
    if variant == "Q":
        for k, v in config.QUOTE_MAP.items():
            s = s.replace(k, v)
        return s
    t, fl = mask_tracked(s, is_body, quote=False)
    t = "".join("\x00" if f else c for c, f in zip(t, fl))
    t = _SENT_PUNCT.sub("", t)
    t = _SENT_REST.sub(" ", t)
    if variant == "MQ":
        for k, v in config.QUOTE_MAP.items():
            t = t.replace(k, v)
    return t


def full_text(df: pd.DataFrame, variant: str = "V0", max_tokens: int | None = None,
              field: str = "both", sep: str = "\n") -> pd.Series:
    assert variant in _GROUPS or variant in _SPECIAL, variant
    title = df["title"].astype(str)
    text = df["text"].astype(str)
    if variant != "V0":
        title = title.map(lambda s: mask_string(s, variant, is_body=False))
        text = text.map(lambda s: mask_string(s, variant, is_body=True))
    if max_tokens is not None:
        text = text.map(lambda s: " ".join(s.split()[:max_tokens]))
    if field == "title":
        out = title
    elif field == "text":
        out = text
    elif field == "both":
        out = title + sep + text
    else:
        raise ValueError(field)
    return out.reset_index(drop=True)


# ---------------------------------------------------------------- C3 标题-正文一致性特征
_TOK = re.compile(r"[a-z0-9']+")


def title_overlap(title: str, text: str, stop) -> float:
    words = [w for w in _TOK.findall(title.lower()) if w not in stop]
    if not words:
        return 0.0
    body = set(_TOK.findall(text.lower()))
    return float(np.mean([w in body for w in words]))


def consistency_features(fit_df: pd.DataFrame, *apply_dfs):
    """(a) 标题与正文 TF-IDF 余弦相似度：向量化器（REF 参数）只在 fit_df 的 title+"\\n"+text 上 fit；
    (b) 标题实词（去掉 sklearn 英文停用词的 [a-z0-9']+ 词）在正文中出现的比例。
    返回与 apply_dfs 一一对应的 (n, 2) 数组列表。"""
    from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
    vec = TfidfVectorizer(**config.REF_TFIDF)
    Xfit = vec.fit_transform(full_text(fit_df))
    assert Xfit.shape[0] == len(fit_df)
    outs = []
    for d in apply_dfs:
        T = vec.transform(d["title"].astype(str))
        B = vec.transform(d["text"].astype(str))
        cos = np.asarray(T.multiply(B).sum(axis=1)).ravel()     # 两者均已 L2 归一化
        ov = np.array([title_overlap(t, x, ENGLISH_STOP_WORDS) for t, x in zip(d["title"], d["text"])])
        outs.append(np.column_stack([cos, ov]))
    return outs


def masked_df(df: pd.DataFrame, variant: str) -> pd.DataFrame:
    """返回 title / text 已按变体掩码的副本（供一致性特征在掩码文本上计算）。"""
    d = df.copy()
    if variant != "V0":
        d["title"] = d["title"].astype(str).map(lambda s: mask_string(s, variant, is_body=False))
        d["text"] = d["text"].astype(str).map(lambda s: mask_string(s, variant, is_body=True))
    return d


def prepared_df(df: pd.DataFrame, variant: str = "V0", max_tokens: int | None = None) -> pd.DataFrame:
    """掩码（variant）后再截断正文（max_tokens 个按空白切分的词）的副本。"""
    d = masked_df(df, variant)
    if max_tokens is not None:
        d["text"] = d["text"].astype(str).map(lambda s: " ".join(s.split()[:max_tokens]))
    return d


def featurize(fcfg: dict, fit_df: pd.DataFrame, apply_dfs, fit_variant: str = "V0", apply_variant: str | None = None,
              max_tokens: int | None = None):
    """按特征配置 fcfg（f_best.json 的结构：vectorizer / field / consistency）构造矩阵。
    向量化器与标准化器只在 fit_df 上 fit。apply_dfs 的元素可以是 df（用 apply_variant，默认同 fit_variant），
    也可以是 (df, variant) 元组（E6 迁移：V0 训练、V4 验证）。max_tokens 对所有文本生效（E6 截断）。"""
    from scipy import sparse
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import StandardScaler
    apply_variant = apply_variant or fit_variant
    kw = dict(fcfg["vectorizer"])
    if "ngram_range" in kw:
        kw["ngram_range"] = tuple(kw["ngram_range"])
    fit_p = prepared_df(fit_df, fit_variant, max_tokens)
    app_p = [prepared_df(d[0], d[1], max_tokens) if isinstance(d, tuple) else prepared_df(d, apply_variant, max_tokens)
             for d in apply_dfs]
    vec = TfidfVectorizer(**kw)
    Xfit = vec.fit_transform(full_text(fit_p, field=fcfg["field"]))
    assert Xfit.shape[0] == len(fit_df)
    outs = [vec.transform(full_text(d, field=fcfg["field"])) for d in app_p]
    if fcfg.get("consistency"):
        feats = consistency_features(fit_p, fit_p, *app_p)
        sc = StandardScaler().fit(feats[0])
        outs = [sparse.hstack([X, sparse.csr_matrix(sc.transform(F))]).tocsr() for X, F in zip(outs, feats[1:])]
    return vec, outs


def feature_names(vec, fcfg: dict):
    names = list(vec.get_feature_names_out())
    if fcfg.get("consistency"):
        names += ["__title_body_cosine", "__title_overlap"]
    return np.array(names, dtype=object)


# ---------------------------------------------------------------- 指标与评估
def score_of(clf, X):
    if hasattr(clf, "decision_function"):
        return clf.decision_function(X)
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)[:, 1]
    return None


def compute_metrics(y_true, y_pred, y_score) -> dict:
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_fake": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall_fake": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1_fake": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "roc_auc": float("nan"),
    }
    if y_score is not None and len(np.unique(y_true)) == 2:
        out["roc_auc"] = roc_auc_score(y_true, np.asarray(y_score))
    return out


def cv_evaluate(df, texts, make_vectorizer, clf_factories, exp_id, val_texts=None, return_oof=False):
    """每折只在训练部分 fit 向量化器一次，矩阵在 clf_factories 的所有分类器间复用。"""
    assert isinstance(texts, pd.Series) and len(texts) == len(df), "texts must be one text Series aligned with df"
    if val_texts is not None:
        assert isinstance(val_texts, pd.Series) and len(val_texts) == len(df)
    texts = texts.reset_index(drop=True)
    vt = texts if val_texts is None else val_texts.reset_index(drop=True)
    y = df["y"].to_numpy()
    rid = df["row_id"].to_numpy()
    rows, oof = [], []
    for k, tr, va in iter_folds(df):
        vec = make_vectorizer()
        Xtr = vec.fit_transform(texts.iloc[tr])
        # 重点防范 1：fit 的文档数必须等于训练折大小，且训练 / 验证不重叠
        assert Xtr.shape[0] == len(tr), (Xtr.shape, len(tr))
        assert not set(rid[tr]) & set(rid[va])
        Xva = vec.transform(vt.iloc[va])
        for name, factory in clf_factories.items():
            clf = factory()
            t0 = time.perf_counter()
            clf.fit(Xtr, y[tr])
            fit_time = time.perf_counter() - t0
            pred = clf.predict(Xva)
            sc = score_of(clf, Xva)
            m = compute_metrics(y[va], pred, sc)
            row = {"exp_id": exp_id, "config": name, "fold": k, **m,
                   "n_train": len(tr), "n_val": len(va), "n_features": Xtr.shape[1],
                   "fit_time_s": round(fit_time, 3),
                   "train_accuracy": float((clf.predict(Xtr) == y[tr]).mean())}
            if hasattr(clf, "coef_"):
                row["n_nonzero"] = int(np.count_nonzero(clf.coef_))
            rows.append(row)
            if return_oof:
                oof.append(pd.DataFrame({"row_id": rid[va], "config": name, "y_true": y[va], "y_pred": pred,
                                         "y_score": sc if sc is not None else np.nan}))
    folds = pd.DataFrame(rows)
    if return_oof:
        return folds, pd.concat(oof, ignore_index=True)
    return folds


def summarize(folds: pd.DataFrame, by) -> pd.DataFrame:
    by = [by] if isinstance(by, str) else list(by)
    cols = [c for c in METRICS + ["train_accuracy", "fit_time_s", "n_features", "n_nonzero"] if c in folds.columns]
    g = folds.groupby(by, sort=False)[cols]
    mean = g.mean().add_suffix("_mean")
    std = g.std(ddof=1).add_suffix("_std")
    out = pd.concat([mean, std], axis=1)
    order = [c for col in cols for c in (f"{col}_mean", f"{col}_std")]
    out = out[order].reset_index()
    out.insert(len(by), "n_folds", g.size().to_numpy())
    return out


def paired_compare(folds: pd.DataFrame, cfg_a: str, cfg_b: str, col: str = "config") -> dict:
    """配对比较（A3 决策规则）：d_k = acc(cfg_b) - acc(cfg_a)；cfg_b 胜出当且仅当 d̄ >= 0.002 且 d̄ > 2·SE。"""
    a = folds[folds[col] == cfg_a].set_index("fold")["accuracy"].sort_index()
    b = folds[folds[col] == cfg_b].set_index("fold")["accuracy"].sort_index()
    assert list(a.index) == list(b.index) and len(a) == config.N_FOLDS, (cfg_a, cfg_b)
    d = (b - a).to_numpy()
    d_mean = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(len(d)))
    return {"cfg_a": cfg_a, "cfg_b": cfg_b, "d_mean": d_mean, "se": se,
            "b_wins": bool(d_mean >= 0.002 and d_mean > 2 * se)}


def choose_simplest(folds: pd.DataFrame, ordered_cfgs, col: str = "config"):
    """简单优先：从最简单的配置开始作为当前选择，按简单程度依次与更复杂的配置配对比较，后者胜出才替换。"""
    current, log = ordered_cfgs[0], []
    for cand in ordered_cfgs[1:]:
        r = paired_compare(folds, current, cand, col)
        log.append(r)
        if r["b_wins"]:
            current = cand
    return current, log


def choose_c(folds: pd.DataFrame, cs_ordered, col: str = "config"):
    """正则化：从均值最优的 C 开始，依次与更小的 C 配对比较；最优 C 明显更好时停止，取最后一个"不明显更差"的 C。
    cs_ordered 为按 C 从小到大排列的配置名。"""
    means = folds.groupby(col)["accuracy"].mean()
    best = max(cs_ordered, key=lambda c: means[c])
    i = list(cs_ordered).index(best)
    chosen, log = best, []
    for j in range(i - 1, -1, -1):
        r = paired_compare(folds, cs_ordered[j], best, col)
        log.append(r)
        if r["b_wins"]:
            break
        chosen = cs_ordered[j]
    return chosen, best, log


def bootstrap_ci(y_true, y_pred, n: int = 1000, seed: int = 42):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y_true), size=(n, len(y_true)))
    acc = (y_true[idx] == y_pred[idx]).mean(axis=1)
    return float(np.percentile(acc, 2.5)), float(np.percentile(acc, 97.5))


def mcnemar_p(y_true, pred_a, pred_b) -> float:
    from scipy.stats import binomtest
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    ca, cb = pred_a == y_true, pred_b == y_true
    b = int((ca & ~cb).sum())
    c = int((~ca & cb).sum())
    if b + c == 0:
        return 1.0
    return float(binomtest(b, b + c, 0.5).pvalue)


# ---------------------------------------------------------------- 冻结划分（审计 P1-13 后新增；只读核对）
FROZEN_SPLIT_MD5 = "aee617d3771a64ca48d077cb5cf64920"      # 第一轮冻结的 splits.csv（见 RESULTS 执行进度 Task 2）
FROZEN_SPLIT_FILE = config.OUT_DIR / "logs" / "frozen_split.csv"   # 与冻结 splits.csv 逐字节相同的公开副本


def verify_frozen_split(path=None, data: bytes | None = None) -> str:
    """核对划分是否与冻结版本逐字节一致（只读，不写任何文件）。
    path 默认为 data/splits.csv；也可以传入尚未写盘的 CSV 字节 data。返回 MD5；不一致时抛出 AssertionError。
    不一致通常来自 scikit-learn 版本不同（GroupShuffleSplit / StratifiedGroupKFold 的随机划分随版本变化），见 README_run。"""
    if data is None:
        data = Path(path or (config.DATA_DIR / "splits.csv")).read_bytes()
    md5 = hashlib.md5(data).hexdigest()
    assert md5 == FROZEN_SPLIT_MD5, (
        f"split differs from the frozen split: MD5 {md5} != {FROZEN_SPLIT_MD5}. "
        f"Use scikit-learn 1.7.2 (see README_run) or copy {FROZEN_SPLIT_FILE.name} to data/splits.csv.")
    if FROZEN_SPLIT_FILE.exists():
        assert hashlib.md5(FROZEN_SPLIT_FILE.read_bytes()).hexdigest() == FROZEN_SPLIT_MD5, "frozen_split.csv was modified"
    return md5