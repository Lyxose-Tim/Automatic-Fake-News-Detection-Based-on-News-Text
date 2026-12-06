# -*- coding: utf-8 -*-
"""只读 profiling：news.csv。不训练模型，不写回原始数据。
用法: python -I profile_news.py <data_dir> <out_dir>
"""
import sys, io, os, re
import numpy as np
import pandas as pd

data_dir, out_dir = sys.argv[1], sys.argv[2]
os.makedirs(out_dir, exist_ok=True)
out = io.open(os.path.join(out_dir, "news_profile.txt"), "w", encoding="utf-8")


def p(*a):
    print(*a, file=out)


pd.set_option("display.width", 200, "display.max_columns", 50, "display.max_rows", 200)
df = pd.read_csv(os.path.join(data_dir, "news.csv"))
p("== shape", df.shape)
p("== columns", df.columns.tolist())
p("== dtypes\n", df.dtypes.to_string())
p("== missing per column\n", df.isna().sum().to_string())
p("== label counts\n", df["label"].value_counts().to_string())

idc = df.columns[0]
p("== id col:", idc, "min", df[idc].min(), "max", df[idc].max(), "unique", df[idc].nunique())

# 空/极短文本
txt = df["text"].fillna("")
ttl = df["title"].fillna("")
strip_len = txt.str.strip().str.len()
p("== empty/whitespace-only text", int((strip_len == 0).sum()))
p("   by label\n", df.loc[strip_len == 0, "label"].value_counts().to_string())
for th in (50, 200, 500):
    m = strip_len < th
    p(f"== text < {th} chars: {int(m.sum())}  by label: {df.loc[m, 'label'].value_counts().to_dict()}")
p("== empty title", int((ttl.str.strip().str.len() == 0).sum()))

# 长度分布
df["n_char"] = txt.str.len()
df["n_word"] = txt.str.split().str.len()
df["t_word"] = ttl.str.split().str.len()
p("== text chars describe by label\n", df.groupby("label")["n_char"].describe(percentiles=[.05, .25, .5, .75, .95, .99]).round(0).to_string())
p("== text words describe by label\n", df.groupby("label")["n_word"].describe(percentiles=[.05, .25, .5, .75, .95, .99]).round(0).to_string())
p("== title words describe by label\n", df.groupby("label")["t_word"].describe().round(1).to_string())
p("== texts > 5000 words", int((df["n_word"] > 5000).sum()), " max words", int(df["n_word"].max()))

# 重复
p("== full-row dup (excluding id)", int(df[["title", "text", "label"]].duplicated().sum()))
p("== duplicate text (rows beyond first)", int(txt.duplicated().sum()))
nonempty = strip_len > 0
p("== duplicate non-empty text (rows beyond first)", int(txt[nonempty].duplicated().sum()))
p("== duplicate title", int(ttl.duplicated().sum()))
grp = df[nonempty].groupby("text")["label"].nunique()
p("== duplicated texts with conflicting labels", int((grp > 1).sum()))
norm = txt.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
p("== duplicate normalized text (lower+ws) among non-empty", int(norm[nonempty].duplicated().sum()))
tg = df.groupby("title")["label"].nunique()
p("== duplicated titles with conflicting labels", int((tg > 1).sum()))
# 前 300 字符相同的近重复
pre = norm.str[:300]
p("== duplicate first-300-chars among non-empty", int(pre[nonempty].duplicated().sum()))

# id 与标签的关系（泄漏检查）：Mann-Whitney AUC
y = (df["label"] == "FAKE").astype(int).to_numpy()
r = df[idc].rank().to_numpy()
n1, n0 = y.sum(), (1 - y).sum()
auc = (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
p("== AUC of id column alone for FAKE (0.5 = no leak)", round(float(auc), 4))
p("== id quantiles by label\n", df.groupby("label")[idc].describe().round(0).to_string())
bins = pd.cut(df[idc], bins=10)
p("== FAKE share by id decile-bin\n", df.groupby(bins, observed=True)["label"].apply(lambda s: round((s == "FAKE").mean(), 3)).to_string())
p("== is file order sorted by id?", bool(df[idc].is_monotonic_increasing), " label runs in file order:", int((df["label"] != df["label"].shift()).sum()))

# 风格/来源线索（shortcut 检查）
def share(mask, name):
    d = df.groupby("label").apply(lambda s: round(mask[s.index].mean(), 4)).to_dict()
    p(f"   {name:<34} overall={mask.mean():.4f}  {d}")

p("== cue shares by label")
share(txt.str.contains(r"\(Reuters\)", regex=True), "(Reuters)")
share(txt.str.contains("Reuters", regex=False), "Reuters anywhere")
share(txt.str.contains(r"\(CNN\)", regex=True), "(CNN)")
share(txt.str.contains(r"\bAP\b|Associated Press", regex=True), "AP/Associated Press")
share(txt.str.contains(r"https?://|www\.", regex=True), "URL in text")
share(txt.str.contains(r"@\w+", regex=True), "@mention")
share(txt.str.contains(r"\bsaid\b", regex=True), "'said'")
share(txt.str.contains(r"[Ѐ-ӿ]", regex=True), "Cyrillic chars")
share(txt.str.contains(r"[^\x00-\x7F]", regex=True), "any non-ASCII")
share(ttl.str.contains(r"[!?]", regex=True), "title has ! or ?")
share(ttl.apply(lambda s: sum(w.isupper() and len(w) > 2 for w in s.split()) >= 2), "title >=2 ALLCAPS words")
share(ttl.str.contains(r"\|", regex=True), "title has '|'")
share(txt.str.contains(r"\b2016\b", regex=True), "'2016'")
share(txt.str.contains(r"\b2015\b", regex=True), "'2015'")
share(txt.str.contains(r"October|November", regex=True), "'October|November'")
share(txt.str.contains(r"Hillary", regex=False), "'Hillary'")
share(txt.str.contains(r"Trump", regex=False), "'Trump'")
upper_ratio = txt.apply(lambda s: sum(c.isupper() for c in s) / max(1, sum(c.isalpha() for c in s)))
p("== uppercase-letter ratio in text by label\n", upper_ratio.groupby(df["label"]).describe().round(4).to_string())
excl = txt.str.count("!") / df["n_word"].clip(lower=1) * 1000
p("== '!' per 1000 words by label\n", excl.groupby(df["label"]).describe().round(2).to_string())

# 非英文粗查：ASCII 字母占比很低的文本
ascii_ratio = txt.apply(lambda s: sum(c.isascii() for c in s) / max(1, len(s)))
m = (ascii_ratio < 0.8) & nonempty
p("== texts with ASCII ratio < 0.8", int(m.sum()), df.loc[m, "label"].value_counts().to_dict())

p("== sample titles FAKE\n", "\n".join("   " + t[:110] for t in df[df.label == "FAKE"]["title"].head(6)))
p("== sample titles REAL\n", "\n".join("   " + t[:110] for t in df[df.label == "REAL"]["title"].head(6)))
p("== sample text heads FAKE\n", "\n".join("   " + re.sub(r"\s+", " ", t[:160]) for t in df[df.label == "FAKE"]["text"].head(4)))
p("== sample text heads REAL\n", "\n".join("   " + re.sub(r"\s+", " ", t[:160]) for t in df[df.label == "REAL"]["text"].head(4)))
out.close()
print("done")
