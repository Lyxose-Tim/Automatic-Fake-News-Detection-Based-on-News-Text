# -*- coding: utf-8 -*-
"""路径、种子、REF 配置、掩码正则（与 实验设计.md A4 一致）。"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # 项目根目录（仓库根目录）
DATA_DIR = ROOT / "data"
# 原始数据（只读，不在仓库中）：优先 data/news.csv，否则取项目根目录的上一级目录
RAW_CSV = DATA_DIR / "news.csv" if (DATA_DIR / "news.csv").exists() else ROOT.parent / "news.csv"
OUT_DIR = ROOT / "outputs"
TABLE_DIR = OUT_DIR / "tables"
FIG_DIR = OUT_DIR / "figures"
LOG_DIR = OUT_DIR / "logs"

SEED = 42
N_FOLDS = 5
POS_LABEL = "FAKE"

REF_TFIDF = dict(lowercase=True, ngram_range=(1, 1), min_df=2, max_df=0.9, sublinear_tf=True)
LR_KW = dict(solver="liblinear", max_iter=1000, random_state=SEED)

LEN_BINS = [0, 100, 300, 1000, 10**9]
LEN_LABELS = ["<100", "100-300", "300-1000", ">1000"]

# E10（阶段 1 冒烟测试决定）
BERT_MICRO_BATCH = 16
BERT_ACCUM = 1


# ---- A4-E6 掩码 ----
def line_rule(line: str) -> str:
    """整行规则：该行（去首尾空白后）与 line 完全相同才命中；不开 re.MULTILINE，用环视锚定行首行尾；
    词间空白写成 \\s+，直引号与弯引号互相匹配。"""
    def piece(w):
        out = []
        for ch in w:
            if ch in "'‘’":
                out.append("['‘’]")
            elif ch in '"“”':
                out.append('["“”]')
            else:
                out.append(re.escape(ch))
        return "".join(out)
    return r"(?<![^\n])[^\S\n]*" + r"\s+".join(piece(w) for w in line.split()) + r"[^\S\n]*(?![^\n])"


# C2：阶段 2 自动扫描纳入的整行（来源 / 作者署名 → V1；网页模板 → V2）
LINES_V1 = [
    "The Associated Press contributed to this report.",
    "Howard Kurtz is a Fox News analyst and the host of \"MediaBuzz\" (Sundays 11 a.m. and 5 p.m. ET). He is the "
    "author of five books and is based in Washington. Follow him at @HowardKurtz. Click here for more information "
    "on Howard Kurtz.",
    "We Are Change",
    "Read more from Dana Milbank’s archive, follow him on Twitter or subscribe to his updates on Facebook.",
    "by Yves Smith",
    "We believe Christians need and deserve their own global news network to keep the worldwide Church informed, and "
    "to offer Christians a positive alternative to the anti-Christian bigotry of the mainstream news media Top Stories",
]
LINES_V2 = [
    "Email", "Print", "Source", "Comments",
    "We encourage you to share and republish our reports, analyses, breaking news and videos ( Click for details ).",
    "Share:", "0 Add Comment", "FOR ENTIRE ARTICLE CLICK LINK",
    "How SNL's 'the bubble' sketch about polarization is all too true",
    "Leave a reply", "Sources:", "{snip}", "Follow us on Facebook!", "Donate!", "0 comments", "Follow us on Twitter!",
    "You must be logged in to post a comment Login WHAT'S HOT",
]

MASK_V1 = [line_rule(x) for x in LINES_V1] + [
    r"\(CNN\)", r"\bCNN\b", r"\(Reuters\)", r"\bReuters\b", r"\bAP\b",
    r"Associated Press", r"Fox News", r"Washington Post", r"New York Times",
    r"Politico", r"\bNPR\b", r"Infowars", r"Breitbart", r"Activist Post",
    r"Natural News", r"Zero Hedge", r"21st Century Wire", r"\bRT\b", r"Sputnik",
]
MASK_V1_HEAD = [
    r"^\s*[A-Z ,.]{3,40}\s*(—|--|-)\s",
    r"^\s*(By|Posted by|Posted on)\b[^\n.]{0,80}",
]
HTML_TAG_PATTERN = r"<[^>]+>"
URL_PATTERN = r"https?://\S+|www\.\S+"
MASK_V2 = [HTML_TAG_PATTERN] + [line_rule(x) for x in LINES_V2] + [
    URL_PATTERN, r"pic\.twitter\.com/\S+", r"@\w+",
    r"Google Pinterest Digg Linkedin Reddit Stumbleupon Print Delicious Pocket Tumblr",
    r"Advertisement",
]
QUOTE_MAP = {"“": '"', "”": '"', "‘": "'", "’": "'"}   # 属于 V2
MASK_V3 = [
    r"\b(19|20)\d{2}\b",
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\b",
    r"\b(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b",
]

# Task 8 自检：纳入的模板文字（各占一行放进样例），V4 后都不应残留
SELF_CHECK_TEMPLATES = LINES_V2 + ["Advertisement"]
SELF_CHECK_V1_LINES = LINES_V1
