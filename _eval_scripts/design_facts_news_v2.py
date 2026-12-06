# -*- coding: utf-8 -*-
"""阶段 2 补充测量（只读，不训练模型）。在 CUMCM 环境运行（需要 transformers 的 DistilBERT tokenizer）。
用法: python -I design_facts_news_v2.py <data_dir> <out_dir>
"""
import sys, io, os, re
from collections import Counter
import numpy as np
import pandas as pd

data_dir, out_dir = sys.argv[1], sys.argv[2]
out = io.open(os.path.join(out_dir, "news_design_facts_v2.txt"), "w", encoding="utf-8")


def p(*a):
    print(*a, file=out)
    out.flush()


pd.set_option("display.width", 220, "display.max_columns", 50, "display.max_rows", 200)

# ---------- 清洗（与实验设计 A2 一致） ----------
df = pd.read_csv(os.path.join(data_dir, "news.csv"), keep_default_na=False)
df = df.rename(columns={df.columns[0]: "orig_id"})
norm = lambda s: re.sub(r"\s+", " ", s.lower()).strip()
df["text_norm"] = df["text"].map(norm)
df = df[df["text_norm"].str.len() > 0]
df = df[~df["text_norm"].duplicated(keep="first")].reset_index(drop=True)
assert len(df) == 6058, len(df)
nF, nR = int((df.label == "FAKE").sum()), int((df.label == "REAL").sum())
p(f"== clean rows {len(df)}  FAKE {nF}  REAL {nR}")
isF = (df.label == "FAKE").to_numpy()


def rates(mask):
    m = np.asarray(mask, dtype=bool)
    return m[isF].mean(), m[~isF].mean(), int(m[isF].sum()), int(m[~isF].sum())


def verdict(rf, rr):
    hi, lo = max(rf, rr), min(rf, rr)
    ok = hi >= 0.005 and (lo == 0 or hi / lo >= 5)
    side = "FAKE" if rf >= rr else "REAL"
    ratio = "inf" if lo == 0 else f"{hi / lo:.1f}"
    return ok, side, ratio


# ---------- 1. 候选规则命中率 ----------
p("\n== [1] candidate rules: hit rate by label  (rule: max>=0.5% and ratio>=5)")
p(f"   {'rule':<44}{'FAKE':>9}{'REAL':>9}{'nF':>6}{'nR':>6}{'ratio':>8}  include  side")
text = df["text"]
tail200 = text.str[-200:]
cands = [
    ("HTML tag <[^>]+>", text.str.contains(r"<[^>]+>", regex=True)),
    ("HTML entity", text.str.contains(r"&nbsp;|&amp;|&quot;|&#\d+;", regex=True)),
    ("tmpl: Be the First to Comment", text.str.contains("Be the First to Comment", regex=False)),
    ("tmpl: Advertisement", text.str.contains("Advertisement", regex=False)),
    ("tmpl: Search articles", text.str.contains("Search articles", regex=False)),
    ("site sig in last 200 chars", tail200.str.contains(r"\b[\w-]+\.(?:org|com|net)\b", regex=True)),
]
for name, m in cands:
    rf, rr, cf, cr = rates(m)
    ok, side, ratio = verdict(rf, rr)
    p(f"   {name:<44}{rf:>9.4f}{rr:>9.4f}{cf:>6}{cr:>6}{ratio:>8}  {'YES' if ok else 'no':<7}  {side}")

# 示例：HTML 标签、站点署名长什么样
tags = Counter()
for t in text[text.str.contains(r"<[^>]+>", regex=True)]:
    tags.update(x[:40] for x in re.findall(r"<[^>]+>", t))
p("   top HTML tag strings:", tags.most_common(12))
sites = Counter()
for t in tail200:
    sites.update(x.lower() for x in re.findall(r"\b[\w-]+\.(?:org|com|net)\b", t))
p("   top site signatures in last 200 chars:", sites.most_common(15))
ad = Counter()
for t in text[text.str.contains("Advertisement", regex=False)]:
    for line in t.split("\n"):
        if "Advertisement" in line:
            ad[line.strip()[:60]] += 1
p("   lines containing 'Advertisement' (top):", ad.most_common(5))

# ---------- 1b. 高频整行自动扫描 ----------
p("\n== [1b] auto-scan: identical stripped lines (doc frequency), one class >=0.5% and other <= 1/5 of it; top 20")
cF, cR = Counter(), Counter()
for t, f in zip(text, isF):
    lines = {ln.strip() for ln in t.split("\n") if ln.strip()}
    (cF if f else cR).update(lines)
rows = []
for ln in set(cF) | set(cR):
    rf, rr = cF[ln] / nF, cR[ln] / nR
    hi, lo = max(rf, rr), min(rf, rr)
    if hi >= 0.005 and lo <= hi / 5:
        rows.append((hi, rf, rr, cF[ln], cR[ln], ln))
rows.sort(key=lambda x: -x[0])
p(f"   n lines satisfying the condition: {len(rows)}")
p(f"   {'FAKE':>8}{'REAL':>8}{'nF':>6}{'nR':>6}  line")
for hi, rf, rr, a, b, ln in rows[:20]:
    p(f"   {rf:>8.4f}{rr:>8.4f}{a:>6}{b:>6}  {ln[:110]!r}  (len {len(ln)})")

# ---------- 现有与修订后的 V1–V3 掩码规则（与实验设计 A4-E6 一致） ----------
MASK_V1 = [r"\(CNN\)", r"\bCNN\b", r"\(Reuters\)", r"\bReuters\b", r"\bAP\b", r"Associated Press",
           r"Fox News", r"Washington Post", r"New York Times", r"Politico", r"\bNPR\b", r"Infowars",
           r"Breitbart", r"Activist Post", r"Natural News", r"Zero Hedge", r"21st Century Wire", r"\bRT\b", r"Sputnik"]
MASK_V1_HEAD = {"dateline_old": r"^[A-Z ,.]{3,40}\s*(—|--|-)\s",
                "dateline_new": r"^\s*[A-Z ,.]{3,40}\s*(—|--|-)\s",
                "byline": r"^\s*(By|Posted by|Posted on)\b[^\n.]{0,80}"}
MASK_V2 = {"url": r"https?://\S+|www\.\S+", "twitter_pic": r"pic\.twitter\.com/\S+", "mention": r"@\w+",
           "share_buttons": r"Google Pinterest Digg Linkedin Reddit Stumbleupon Print Delicious Pocket Tumblr",
           "curly_quotes": r"[“”‘’]",
           "html_tag": r"<[^>]+>", "html_entity": r"&nbsp;|&amp;|&quot;|&#\d+;",
           "tmpl_first_comment": r"Be the First to Comment", "tmpl_advertisement": r"Advertisement",
           "tmpl_search_articles": r"Search articles"}
MASK_V3 = {"year": r"\b(19|20)\d{2}\b",
           "month": r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\b",
           "weekday": r"\b(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b"}
if len(sys.argv) > 3:   # 用修订后（C2）的最终掩码集合：项目 src/config.py
    sys.path.insert(0, sys.argv[3])
    import config as C
    TARGETS = {}
    for i, r in enumerate(C.MASK_V1):
        nm = ("line:" + C.LINES_V1[i][:28]) if i < len(C.LINES_V1) else ("media:" + r)
        TARGETS[("V1", nm)] = r
    TARGETS[("V1", "dateline")] = C.MASK_V1_HEAD[0]
    TARGETS[("V1", "byline")] = C.MASK_V1_HEAD[1]
    for i, r in enumerate(C.MASK_V2):
        j = i - 1
        nm = "html_tag" if i == 0 else (("line:" + C.LINES_V2[j][:28]) if 0 <= j < len(C.LINES_V2) else r[:30])
        TARGETS[("V2", nm)] = r
    TARGETS[("V2", "curly_quotes")] = r"[“”‘’]"
    TARGETS.update({("V3", k): v for k, v in MASK_V3.items()})
    p("\n== masks for [4] taken from", sys.argv[3])
else:
    TARGETS = {("V1", "media:" + r): r for r in MASK_V1}
    TARGETS.update({("V1", k): v for k, v in MASK_V1_HEAD.items()})
    TARGETS.update({("V2", k): v for k, v in MASK_V2.items()})
    TARGETS.update({("V3", k): v for k, v in MASK_V3.items()})

p("\n== [1c] dateline rule old vs new (on full text)")
for k in ("dateline_old", "dateline_new"):
    rf, rr, cf, cr = rates(text.str.contains(MASK_V1_HEAD[k], regex=True))
    p(f"   {k:<14} FAKE {rf:.4f} ({cf})  REAL {rr:.4f} ({cr})")

# ---------- 3. DistilBERT token 长度 ----------
try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
except Exception as e:  # base 环境没有 transformers：只输出 [1]–[1c]
    p(f"\n== [3]/[4] skipped in this environment: {type(e).__name__}: {e}")
    out.close()
    print("done (parts 1-1c only)")
    sys.exit(0)
p("\n== [3] tokenizer:", type(tok).__name__, " is_fast:", tok.is_fast, " name_or_path:", tok.name_or_path)
inp = (df["title"] + ". " + df["text"]).tolist()
lens = np.array([len(x) for x in tok(inp, add_special_tokens=False, truncation=False)["input_ids"]])
q = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
p("   content tokens (title + '. ' + text, no special tokens) quantiles:",
  {k: int(v) for k, v in zip(q, np.quantile(lens, q))}, " max", int(lens.max()))
for lab in ("FAKE", "REAL"):
    l = lens[(df.label == lab).to_numpy()]
    p(f"   {lab}: median {int(np.median(l))}  p90 {int(np.quantile(l, .9))}")
p(f"   share with content tokens <= 510 (fits in 512 incl. [CLS][SEP]): {np.mean(lens <= 510):.4f}")
for lab in ("FAKE", "REAL"):
    p(f"     {lab}: {np.mean(lens[(df.label == lab).to_numpy()] <= 510):.4f}")
p(f"   share <= 128: {np.mean(lens <= 128):.4f}   share <= 256: {np.mean(lens <= 256):.4f}   share <= 1024: {np.mean(lens <= 1024):.4f}")

# ---------- 4. 正文前 382 / 后 382 token 内的掩码目标命中率 ----------
enc = tok(df["text"].tolist(), add_special_tokens=False, truncation=False, return_offsets_mapping=True)
heads, tails, nbody = [], [], []
for t, offs in zip(df["text"], enc["offset_mapping"]):
    nbody.append(len(offs))
    if len(offs) == 0:
        heads.append(""); tails.append(""); continue
    k = min(382, len(offs))
    heads.append(t[: offs[k - 1][1]])
    tails.append(t[offs[len(offs) - k][0]:])
heads, tails, nbody = pd.Series(heads), pd.Series(tails), np.array(nbody)
p(f"\n== [4] body tokens: share of bodies longer than 382 tokens: {np.mean(nbody > 382):.4f}  (others: head == tail == whole body)")
p(f"   {'group':<5}{'rule':<34}{'head F':>9}{'head R':>9}{'tail F':>9}{'tail R':>9}")
grp_any = {}
for (g, name), rx in TARGETS.items():
    if name == "dateline" or name == "byline" or name.startswith("dateline_"):
        mh = heads.str.contains(rx, regex=True)      # 锚定正文开头：只在 head 中有意义
        mt = pd.Series(np.where(nbody <= 382, mh, False))
    else:
        mh = heads.str.contains(rx, regex=True)
        mt = tails.str.contains(rx, regex=True)
    grp_any.setdefault(g, [np.zeros(len(df), bool), np.zeros(len(df), bool)])
    grp_any[g][0] |= mh.to_numpy(); grp_any[g][1] |= mt.to_numpy()
    hf, hr, _, _ = rates(mh); tf, tr, _, _ = rates(mt)
    if max(hf, hr, tf, tr) > 0:
        p(f"   {g:<5}{name[:33]:<34}{hf:>9.4f}{hr:>9.4f}{tf:>9.4f}{tr:>9.4f}")
p("   -- any rule in group --")
for g, (mh, mt) in sorted(grp_any.items()):
    hf, hr, _, _ = rates(mh); tf, tr, _, _ = rates(mt)
    p(f"   {g:<5}{'ANY':<34}{hf:>9.4f}{hr:>9.4f}{tf:>9.4f}{tr:>9.4f}")
out.close()
print("done")
