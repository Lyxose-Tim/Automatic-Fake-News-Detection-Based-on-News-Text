# -*- coding: utf-8 -*-
"""只读事实核查（为实验设计定参数用）：清洗后规模、近重复分组、长度分位数、词表规模、来源线索。
不训练任何分类模型。用法: python -I design_facts_news.py <data_dir> <out_dir>
"""
import sys, io, os, re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

data_dir, out_dir = sys.argv[1], sys.argv[2]
out = io.open(os.path.join(out_dir, "news_design_facts.txt"), "w", encoding="utf-8")


def p(*a):
    print(*a, file=out)


pd.set_option("display.width", 200, "display.max_columns", 50, "display.max_rows", 200)
df = pd.read_csv(os.path.join(data_dir, "news.csv"))
df = df.rename(columns={df.columns[0]: "orig_id"})


def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()


df["text_norm"] = df["text"].map(norm)
df["title_norm"] = df["title"].map(norm)
n0 = len(df)
empty = df["text_norm"].str.len() == 0
p("== step1 drop empty text:", int(empty.sum()), "->", n0 - int(empty.sum()))
d1 = df[~empty].copy()
dup = d1["text_norm"].duplicated(keep="first")
p("== step2 drop dup text_norm:", int(dup.sum()), "->", len(d1) - int(dup.sum()))
p("   dropped dup rows by label:", d1.loc[dup, "label"].value_counts().to_dict())
d2 = d1[~dup].copy()
p("== clean label counts:", d2["label"].value_counts().to_dict())

# 近重复分组：前 300 字符 / 标题
d2["g300"] = d2["text_norm"].str[:300]
p("== unique g300 groups:", d2["g300"].nunique(), " rows in groups of size>1:", int(d2["g300"].duplicated(keep=False).sum()))
gs = d2.groupby("g300")["label"].nunique()
p("   g300 groups with mixed labels:", int((gs > 1).sum()))
p("== remaining dup title_norm rows (keep=False):", int(d2["title_norm"].duplicated(keep=False).sum()),
  " title groups w/ mixed labels:", int((d2.groupby("title_norm")["label"].nunique() > 1).sum()))
for k in (100, 200):
    key = d2["text_norm"].str[:k]
    p(f"   unique first-{k}-char groups: {key.nunique()}  rows in size>1 groups: {int(key.duplicated(keep=False).sum())}")
# 并查集式分组：g300 或 title 相同即同组，统计组数
parent = {}


def find(x):
    while parent.setdefault(x, x) != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


for i, (a, b) in enumerate(zip(d2["g300"], d2["title_norm"])):
    ra, rb = find(("g", a)), find(("t", b))
    if ra != rb:
        parent[ra] = rb
grp = [find(("g", a)) for a in d2["g300"]]
gid = pd.Series(pd.factorize(pd.Series([str(g) for g in grp]))[0], index=d2.index)
sz = gid.value_counts()
p("== union(g300,title) groups:", gid.nunique(), " max group size:", int(sz.max()), " rows in size>1 groups:", int(sz[sz > 1].sum()))
p("   group size distribution:", sz.value_counts().sort_index().to_dict())
p("   union groups with mixed labels:", int((d2.groupby(gid)["label"].nunique() > 1).sum()))

# 长度（regex token）
tok = re.compile(r"[a-z0-9']+")
d2["n_tok"] = d2["text_norm"].map(lambda s: len(tok.findall(s)))
d2["t_tok"] = d2["title_norm"].map(lambda s: len(tok.findall(s)))
p("== text tokens quantiles by label\n", d2.groupby("label")["n_tok"].quantile([.01, .05, .1, .25, .5, .75, .9, .95, .99]).unstack().round(0).to_string())
p("== title tokens quantiles overall", d2["t_tok"].quantile([.5, .95, .99, 1]).to_dict())
for th in (10, 20, 50, 100):
    m = d2["n_tok"] < th
    p(f"   text < {th} tokens: {int(m.sum())} {d2.loc[m, 'label'].value_counts().to_dict()}")
for th in (300, 500, 1000, 2000):
    p(f"   share of texts with <= {th} tokens: {round(float((d2['n_tok'] <= th).mean()), 3)}")

p("== short REAL samples (<40 tokens)")
for t in d2[(d2.label == "REAL") & (d2.n_tok < 40)]["text"].head(8):
    p("   R|", re.sub(r"\s+", " ", t)[:200])
p("== short FAKE samples (<40 tokens)")
for t in d2[(d2.label == "FAKE") & (d2.n_tok < 40)]["text"].head(8):
    p("   F|", re.sub(r"\s+", " ", t)[:200])

# 词表规模（仅统计，不建分类器）
full = (d2["title"] + " " + d2["text"])
for ng, mindf in (((1, 1), 1), ((1, 1), 2), ((1, 1), 5), ((1, 2), 2), ((1, 2), 5)):
    cv = CountVectorizer(lowercase=True, ngram_range=ng, min_df=mindf)
    X = cv.fit_transform(full)
    p(f"== vocab size ngram={ng} min_df={mindf}: {X.shape[1]}  nnz/doc={X.nnz / X.shape[0]:.0f}")

# 来源/样板线索
txt = d2["text"]


def share(pat, name, flags=0, col=None):
    s = (txt if col is None else col).str.contains(pat, regex=True, flags=flags)
    d = s.groupby(d2["label"]).mean().round(4).to_dict()
    p(f"   {name:<40} n={int(s.sum()):<5} {d}")


p("== cue shares after cleaning")
share(r"\(CNN\)", "(CNN)")
share(r"\bCNN\b", "CNN anywhere")
share(r"\(Reuters\)|\bReuters\b", "Reuters")
share(r"\bAP\b|Associated Press", "AP")
share(r"Fox News", "Fox News")
share(r"Washington Post|New York Times|Politico|NPR", "WaPo/NYT/Politico/NPR")
share(r"https?://\S+|www\.\S+", "URL")
share(r"pic\.twitter\.com|@\w+", "twitter handle/pic")
share(r"Google Pinterest Digg Linkedin Reddit", "share-button boilerplate")
share(r"^\s*(By|Posted by|Posted on)\b", "starts with By/Posted")
share(r"\b(Share|Tweet|Email|Print)\b.{0,40}\b(Share|Tweet|Email|Print)\b", "share/tweet/email cluster")
share(r"\b0 comments\b|\bLeave a (reply|comment)\b|\bcomments?\b", "comments", flags=re.I)
share(r"\b(19|20)\d{2}\b", "any 4-digit year")
share(r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\b", "month name")
share(r"Infowars|Breitbart|Activist Post|Natural News|RT\b|Sputnik|Zero Hedge|21st Century Wire", "known alt-site names")
share(r"[“”‘’]", "curly quotes")
share(r"\n", "has newline")
share(r"^[A-Z ,.]{3,40}\s*(—|--|-)\s", "dateline CITY —")
p("== newlines per 1000 chars by label\n", (txt.str.count("\n") / txt.str.len().clip(lower=1) * 1000).groupby(d2["label"]).describe().round(2).to_string())
p("== orig_id threshold check: max REAL", int(d2.loc[d2.label == "REAL", "orig_id"].max()), " min FAKE", int(d2.loc[d2.label == "FAKE", "orig_id"].min()))
out.close()
print("done")
