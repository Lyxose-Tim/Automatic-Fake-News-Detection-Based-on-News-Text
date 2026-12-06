# -*- coding: utf-8 -*-
"""Task 1 / E0：清洗与 EDA（A2）。news.csv 只读。"""
import sys
import re
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
import common


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


TOK = re.compile(r"[a-z0-9']+")


def union_groups(keys_a, keys_b):
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(keys_a, keys_b):
        ra, rb = find(("g", a)), find(("t", b))
        if ra != rb:
            parent[ra] = rb
    roots = [find(("g", a)) for a in keys_a]
    return pd.factorize(pd.Series([repr(r) for r in roots]))[0]


def cue_rules():
    """eda_cues 覆盖的全部掩码规则：(group, name, pattern, applies_to)。"""
    rules = [("V1", f"MASK_V1[{i}]", p, "title+text") for i, p in enumerate(config.MASK_V1)]
    rules += [("V1", f"MASK_V1_HEAD[{i}]", p, "text") for i, p in enumerate(config.MASK_V1_HEAD)]
    rules += [("V2", f"MASK_V2[{i}]", p, "title+text") for i, p in enumerate(config.MASK_V2)]
    rules += [("V2", "QUOTE_MAP", "[" + "".join(config.QUOTE_MAP) + "]", "title+text")]
    rules += [("V3", f"MASK_V3[{i}]", p, "title+text") for i, p in enumerate(config.MASK_V3)]
    return rules


def main():
    t0 = time.perf_counter()
    raw = pd.read_csv(config.RAW_CSV, keep_default_na=False, encoding="utf-8")
    assert raw.shape == (6335, 4), raw.shape
    df = raw.rename(columns={raw.columns[0]: "orig_id"})
    df.insert(0, "row_id", np.arange(len(df)))
    df["text_norm"] = df["text"].map(norm)
    df["title_norm"] = df["title"].map(norm)

    # 步骤 3：空正文
    empty = df["text_norm"].str.len() == 0
    dropped = [pd.DataFrame({"row_id": df.loc[empty, "row_id"], "orig_id": df.loc[empty, "orig_id"],
                             "label": df.loc[empty, "label"], "reason": "empty", "dup_of": -1})]
    d1 = df[~empty].copy()
    assert len(d1) == 6299, len(d1)
    # 步骤 4：按 text_norm 去重，保留首次出现
    first_rid = d1.groupby("text_norm", sort=False)["row_id"].transform("first")
    dup = d1["text_norm"].duplicated(keep="first")
    assert (d1.loc[dup].groupby("text_norm")["label"].nunique() <= 1).all()
    lab_first = d1.set_index("row_id")["label"]
    assert (d1.loc[dup, "label"].to_numpy() == lab_first.loc[first_rid[dup]].to_numpy()).all(), "dup label conflict"
    dropped.append(pd.DataFrame({"row_id": d1.loc[dup, "row_id"], "orig_id": d1.loc[dup, "orig_id"],
                                 "label": d1.loc[dup, "label"], "reason": "duplicate", "dup_of": first_rid[dup]}))
    d2 = d1[~dup].copy().reset_index(drop=True)
    assert len(d2) == 6058, len(d2)
    vc = d2["label"].value_counts().to_dict()
    assert vc == {"FAKE": 3069, "REAL": 2989}, vc

    d2["y"] = (d2["label"] == config.POS_LABEL).astype(int)
    d2["n_tok"] = d2["text_norm"].map(lambda s: len(TOK.findall(s)))
    d2["group_id"] = union_groups(d2["text_norm"].str[:300].tolist(), d2["title_norm"].tolist())
    gs = d2["group_id"].value_counts()
    assert d2["group_id"].nunique() == 5981 and gs.max() == 3, (d2["group_id"].nunique(), gs.max())
    assert (d2.groupby("group_id")["label"].nunique() == 1).all()
    assert d2.loc[d2.label == "REAL", "orig_id"].max() == 5276 and d2.loc[d2.label == "FAKE", "orig_id"].min() == 5280

    cols = ["row_id", "orig_id", "title", "text", "label", "y", "n_tok", "group_id"]
    clean = d2[cols].reset_index(drop=True)
    clean.to_csv(config.DATA_DIR / "news_clean.csv", index=False, encoding="utf-8", lineterminator="\n")
    back = common.read_csv(config.DATA_DIR / "news_clean.csv")
    for c in cols:
        assert (back[c].to_numpy() == clean[c].to_numpy()).all(), f"round-trip mismatch in column {c}"
    drop_df = pd.concat(dropped, ignore_index=True)
    assert len(drop_df) == 6335 - 6058
    drop_df.to_csv(config.DATA_DIR / "news_dropped.csv", index=False, encoding="utf-8", lineterminator="\n")

    # ---------------- EDA 表
    lc = pd.DataFrame({
        "stage": ["raw", "raw", "after_drop_empty", "after_drop_empty", "clean", "clean"],
        "label": ["FAKE", "REAL"] * 3,
        "count": [int((df.label == "FAKE").sum()), int((df.label == "REAL").sum()),
                  int((d1.label == "FAKE").sum()), int((d1.label == "REAL").sum()),
                  vc["FAKE"], vc["REAL"]],
    })
    common.save_table(lc, "eda_label_counts")
    q = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
    ln = clean.groupby("label")["n_tok"].quantile(q).unstack()
    ln.columns = [f"q{int(x * 100):02d}" for x in q]
    ln.insert(0, "mean", clean.groupby("label")["n_tok"].mean().round(1))
    ln.insert(0, "n", clean.groupby("label").size())
    common.save_table(ln.reset_index(), "eda_length_by_label")

    both = clean["title"] + "\n" + clean["text"]
    isF = (clean["label"] == "FAKE").to_numpy()
    rows = []
    for g, name, pat, where in cue_rules():
        src = clean["text"] if where == "text" else both
        m = src.str.contains(pat, regex=True).to_numpy()
        rows.append({"group": g, "rule": name, "pattern": pat, "applies_to": where,
                     "rate_fake": round(m[isF].mean(), 4), "rate_real": round(m[~isF].mean(), 4),
                     "n_fake": int(m[isF].sum()), "n_real": int(m[~isF].sum())})
    common.save_table(pd.DataFrame(rows), "eda_cues")

    # ---------------- 图
    fig, ax = plt.subplots(figsize=(6, 3.5))
    piv = lc.pivot(index="stage", columns="label", values="count").loc[["raw", "after_drop_empty", "clean"]]
    piv.plot.bar(ax=ax, rot=0, color=["#c0504d", "#4f81bd"])
    ax.set_ylabel("documents"); ax.set_title("Label counts before / after cleaning")
    for c in ax.containers:
        ax.bar_label(c, fontsize=8)
    common.save_fig(fig, "fig01_label_counts")

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    bins = np.logspace(0, np.log10(clean["n_tok"].max() + 1), 50)
    for lab, col in (("FAKE", "#c0504d"), ("REAL", "#4f81bd")):
        ax.hist(clean.loc[clean.label == lab, "n_tok"] + 1, bins=bins, alpha=0.55, label=lab, color=col)
    ax.set_xscale("log"); ax.set_xlabel("body length (tokens + 1, log scale)"); ax.set_ylabel("documents")
    ax.legend(); ax.set_title("Body length by label (clean data)")
    common.save_fig(fig, "fig02_length_hist")

    common.record_runtime("s01_clean", time.perf_counter() - t0)
    print("dropped:", drop_df["reason"].value_counts().to_dict(), " groups:", clean["group_id"].nunique())
    print(f"clean rows: {len(clean)}")


if __name__ == "__main__":
    main()
