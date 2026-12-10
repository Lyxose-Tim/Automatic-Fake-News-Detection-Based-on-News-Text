# -*- coding: utf-8 -*-
"""由 报告正文_src.md 生成 报告正文.md（base 环境，只用标准库 + pandas）：
  1) 引用键【ref:key】按正文中首次出现的顺序编号（GB/T 7714 顺序编码制），连续编号压缩为范围；
  2) 生成参考文献表与新旧编号对照表（report_build/ref_mapping.md）；核对正文中每个标号都在文献表中、每条文献都被引用；
  3) 填入第 7 章代码全文与附录 F 的复核表；图片路径改为相对文稿目录（仓库的上一级目录）。
用法: python -I build_report.py [--no-code]
  --no-code  不生成第 7 章（代码全文），正文中指向第 7 章的引用改为指向代码仓库。"""
import os
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent              # <仓库>/report_build
FN = HERE.parent                                    # 仓库根目录（fake_news）
ROOT = Path(os.environ.get("REPORT_DOC_DIR", FN.parent)).resolve()   # 文稿目录：模板与生成的报告放在这里
REPO_URL = "https://github.com/Lyxose-Tim/Automatic-Fake-News-Detection-Based-on-News-Text"
REPO_NAME = FN.name

# key: (任务点 1 / 大纲中的旧编号, GB/T 7714 条目)
REFS = {
    "lazer": (1, "Lazer D M J, Baum M A, Benkler Y, et al. The science of fake news[J]. Science, 2018, 359(6380): 1094-1096. DOI: 10.1126/science.aao2998."),
    "vosoughi": (2, "Vosoughi S, Roy D, Aral S. The spread of true and false news online[J]. Science, 2018, 359(6380): 1146-1151. DOI: 10.1126/science.aap9559."),
    "shu": (3, "Shu K, Sliva A, Wang S, et al. Fake news detection on social media: a data mining perspective[J]. ACM SIGKDD Explorations Newsletter, 2017, 19(1): 22-36. DOI: 10.1145/3137597.3137600."),
    "zhouz": (4, "Zhou X, Zafarani R. A survey of fake news: fundamental theories, detection methods, and opportunities[J]. ACM Computing Surveys, 2020, 53(5): 109. DOI: 10.1145/3395046."),
    "zhang": (5, "Zhang X, Ghorbani A A. An overview of online fake news: characterization, detection, and discussion[J]. Information Processing & Management, 2020, 57(2): 102025. DOI: 10.1016/j.ipm.2019.03.004."),
    "mcintire": (6, "McIntire G. How to build a \"fake news\" classification model[EB/OL]. ODSC, (2017-03-22)[2026-11-30]. https://opendatascience.com/how-to-build-a-fake-news-classification-model/."),
    "risdal": (7, "Risdal M. Getting real about fake news[DB/OL]. Kaggle, 2016[2026-11-30]. https://www.kaggle.com/datasets/mrisdal/fake-news."),
    "zhoub": (8, "Zhou X, Elfardy H, Christodoulopoulos C, et al. Hidden biases in unreliable news detection datasets[C]//Proceedings of the 16th Conference of the European Chapter of the Association for Computational Linguistics: Main Volume. Online: ACL, 2021: 2482-2492. DOI: 10.18653/v1/2021.eacl-main.211."),
    "geirhos": (9, "Geirhos R, Jacobsen J H, Michaelis C, et al. Shortcut learning in deep neural networks[J]. Nature Machine Intelligence, 2020, 2(11): 665-673. DOI: 10.1038/s42256-020-00257-z."),
    "granik": (10, "Granik M, Mesyura V. Fake news detection using naive Bayes classifier[C]//2017 IEEE First Ukraine Conference on Electrical and Computer Engineering (UKRCON). Kyiv: IEEE, 2017: 900-903. DOI: 10.1109/UKRCON.2017.8100379."),
    "ahmed18": (11, "Ahmed H, Traore I, Saad S. Detecting opinion spams and fake news using text classification[J]. Security and Privacy, 2018, 1(1): e9. DOI: 10.1002/spy2.9."),
    "ozbay": (12, "Ozbay F A, Alatas B. Fake news detection within online social media using supervised artificial intelligence algorithms[J]. Physica A: Statistical Mechanics and its Applications, 2020, 540: 123174. DOI: 10.1016/j.physa.2019.123174."),
    "crammer": (13, "Crammer K, Dekel O, Keshet J, et al. Online passive-aggressive algorithms[J]. Journal of Machine Learning Research, 2006, 7: 551-585."),
    "perez": (14, "Pérez-Rosas V, Kleinberg B, Lefevre A, et al. Automatic detection of fake news[C]//Proceedings of the 27th International Conference on Computational Linguistics. Santa Fe: ACL, 2018: 3391-3401."),
    "potthast": (15, "Potthast M, Kiesel J, Reinartz K, et al. A stylometric inquiry into hyperpartisan and fake news[C]//Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics. Melbourne: ACL, 2018: 231-240. DOI: 10.18653/v1/P18-1022."),
    "horne": (16, "Horne B D, Adalı S. This just in: fake news packs a lot in title, uses simpler, repetitive content in text body, more similar to satire than real news[C]//Proceedings of the International AAAI Conference on Web and Social Media, 2017, 11(1): 759-766. DOI: 10.1609/icwsm.v11i1.14976."),
    "glove": (17, "Pennington J, Socher R, Manning C D. GloVe: global vectors for word representation[C]//Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing. Doha: ACL, 2014: 1532-1543. DOI: 10.3115/v1/D14-1162."),
    "liar": (18, "Wang W Y. \"Liar, liar pants on fire\": a new benchmark dataset for fake news detection[C]//Proceedings of the 55th Annual Meeting of the Association for Computational Linguistics. Vancouver: ACL, 2017: 422-426. DOI: 10.18653/v1/P17-2067."),
    "kim": (19, "Kim Y. Convolutional neural networks for sentence classification[C]//Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing. Doha: ACL, 2014: 1746-1751. DOI: 10.3115/v1/D14-1181."),
    "nasir": (20, "Nasir J A, Khan O S, Varlamis I. Fake news detection: a hybrid CNN-RNN based deep learning approach[J]. International Journal of Information Management Data Insights, 2021, 1(1): 100007. DOI: 10.1016/j.jjimei.2020.100007."),
    "bert": (21, "Devlin J, Chang M W, Lee K, et al. BERT: pre-training of deep bidirectional transformers for language understanding[C]//Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies. Minneapolis: ACL, 2019: 4171-4186. DOI: 10.18653/v1/N19-1423."),
    "fakebert": (22, "Kaliyar R K, Goswami A, Narang P. FakeBERT: fake news detection in social media with a BERT-based deep learning approach[J]. Multimedia Tools and Applications, 2021, 80(8): 11765-11788. DOI: 10.1007/s11042-020-10183-2."),
    "mwpbert": (23, "Farokhian M, Rafe V, Veisi H. Fake news detection using dual BERT deep neural networks[J]. Multimedia Tools and Applications, 2024, 83: 43831-43848. DOI: 10.1007/s11042-023-17115-w."),
    "yoon": (24, "Yoon S, Park K, Shin J, et al. Detecting incongruity between news headline and body text via a deep hierarchical encoder[C]//Proceedings of the AAAI Conference on Artificial Intelligence, 2019, 33(1): 791-800. DOI: 10.1609/aaai.v33i01.3301791."),
    "dietterich": (25, "Dietterich T G. Approximate statistical tests for comparing supervised classification learning algorithms[J]. Neural Computation, 1998, 10(7): 1895-1923. DOI: 10.1162/089976698300017197."),
    "sanh": (26, "Sanh V, Debut L, Chaumond J, et al. DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter[EB/OL]. arXiv: 1910.01108, (2019-10-02)[2026-12-06]. https://arxiv.org/abs/1910.01108."),
    "sun": (27, "Sun C, Qiu X, Xu Y, et al. How to fine-tune BERT for text classification?[C]//Chinese Computational Linguistics. Cham: Springer, 2019: 194-206. DOI: 10.1007/978-3-030-32381-3_16."),
    "guo": (28, "Guo C, Pleiss G, Sun Y, et al. On calibration of modern neural networks[C]//Proceedings of the 34th International Conference on Machine Learning. PMLR, 2017, 70: 1321-1330."),
    "alpaydin": ("新增", "Alpaydın E. Combined 5×2 cv F test for comparing supervised classification learning algorithms[J]. Neural Computation, 1999, 11(8): 1885-1892."),
    "nadeau": (29, "Nadeau C, Bengio Y. Inference for the generalization error[J]. Machine Learning, 2003, 52(3): 239-281. DOI: 10.1023/A:1024068626366."),
    "ahmed17": (30, "Ahmed H, Traore I, Saad S. Detection of online fake news using n-gram analysis and machine learning techniques[C]//Intelligent, Secure, and Dependable Systems in Distributed and Cloud Environments. Cham: Springer, 2017: 127-138. DOI: 10.1007/978-3-319-69155-8_9."),
    # 补全阶段新增（VADER 元数据来自 Crossref；积分梯度与 SHAP 的会议版页码由用户核实）
    "hutto": ("新增", "Hutto C, Gilbert E. VADER: a parsimonious rule-based model for sentiment analysis of social media text[C]//Proceedings of the International AAAI Conference on Web and Social Media, 2014, 8(1): 216-225. DOI: 10.1609/icwsm.v8i1.14550."),
    "sundararajan": ("新增", "Sundararajan M, Taly A, Yan Q. Axiomatic attribution for deep networks[C]//Proceedings of the 34th International Conference on Machine Learning. PMLR, 2017, 70: 3319-3328."),
    "lundberg": ("新增", "Lundberg S M, Lee S I. A unified approach to interpreting model predictions[C]//Advances in Neural Information Processing Systems 30 (NIPS 2017). 2017: 4765-4774."),
}


def compress(nums):
    nums = sorted(set(nums))
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(f"{nums[i]}–{nums[j]}" if j - i >= 2 else ",".join(str(n) for n in nums[i:j + 1]))
        i = j + 1
    return ",".join(out)


def main():
    src = (HERE / "报告正文_src.md").read_text(encoding="utf-8")
    # 第 7 章（代码全文）可独立删除：--no-code 时整章去掉，【CODEREF】改为指向代码仓库
    no_code = "--no-code" in sys.argv[1:]
    assert src.count("【CODECHAPTER_BEGIN】") == 1 and src.count("【CODECHAPTER_END】") == 1
    if no_code:
        src = re.sub(r"【CODECHAPTER_BEGIN】.*?【CODECHAPTER_END】\n*", "", src, flags=re.S)
        src = src.replace("【CODEREF】", "代码仓库")
    else:
        src = src.replace("【CODECHAPTER_BEGIN】\n", "").replace("【CODECHAPTER_END】\n", "").replace("【CODEREF】", "第 7 章")
    src = src.replace("【REPO】", REPO_URL)
    assert "【CODE" not in src.replace("【CODE:", "") and "【REPO】" not in src
    order = {}
    for m in re.finditer(r"【ref:([^】]+)】", src):
        for k in m.group(1).split(","):
            k = k.strip()
            assert k in REFS, f"unknown ref key {k}"
            if k not in order:
                order[k] = len(order) + 1
    missing = [k for k in REFS if k not in order]
    assert not missing, f"references never cited: {missing}"

    def cite(m):
        nums = [order[k.strip()] for k in m.group(1).split(",")]
        return "^\\[" + compress(nums) + "\\]^"
    body = re.sub(r"【ref:([^】]+)】", cite, src)
    refs = "\n".join(f"::: {{custom-style=\"Bibliography\"}}\n\\[{n}\\] {REFS[k][1]}\n:::\n" for k, n in sorted(order.items(), key=lambda x: x[1]))
    body = body.replace("【REFERENCES】", refs)
    for m in re.findall(r"【CODE:([^】]+)】", body):
        code = (FN / m).read_text(encoding="utf-8").rstrip()
        body = body.replace(f"【CODE:{m}】", f"```python\n{code}\n```")
    rv = pd.read_csv(FN / "outputs" / "ext" / "x2_error_review.csv", keep_default_na=False)
    g = rv.groupby("row_id", sort=False).agg(models=("source_model", lambda x: "、".join(s.split(" ")[0].replace("FINAL_LR", "LR 基线") for s in x)),
                                              true=("true_label", "first"), pred=("pred_label", "first"),
                                              cat=("category", "first"), reason=("reason", "first")).reset_index()
    # X2：有人工抽查结果（import_x2_review.py 生成）时以人工类别为准，否则用模型标注并注明"待抽查"
    hp, sp = FN / "outputs" / "ext" / "x2_human_review.csv", FN / "outputs" / "ext" / "x2_human_summary.csv"
    human = pd.read_csv(hp, keep_default_na=False).set_index("row_id") if hp.exists() else None
    if human is not None:
        assert set(human.index) == set(g.row_id) and len(human) == 30, "x2_human_review.csv does not match the 30 reviewed rows"
        summ = pd.read_csv(sp).iloc[0]
        cats = [human.loc[r, "human_category"] for r in g.row_id]
    else:
        cats = list(g.cat)
    cnt = {c: cats.count(c) for c in "ABCD"}
    # 审计 P0-2：不再由 A + B 的比例推断"约一半错误受标签限制"
    tok = {"【X2_A】": str(cnt["A"]), "【X2_B】": str(cnt["B"]), "【X2_C】": str(cnt["C"]), "【X2_D】": str(cnt["D"])}
    if human is None:
        tok.update({
            "【X2_STATUS】": "模型辅助的主观标注，待 Tianle Lee 人工抽查",
            "【X2_DETAIL】": (f"A 疑似标签问题 {cnt['A']} 篇（模型标注理由为\"疑似主流媒体稿件被不可靠网站转载\"，未逐篇核对原报道）；B 观点或评论类、真假边界模糊 {cnt['B']} 篇；"
                             f"C 可以从内容判断的模型错误 {cnt['C']} 篇；D 正文过短或残缺 {cnt['D']} 篇，主要出现在 LR 基线的错误中。"),
            "【X2_LIMIT】": "由模型辅助标注，尚待人工抽查，证据等级较低。",
            "【X2_EVID_NOTE】": "（模型辅助标注，待人工抽查）", "【X2_EVID】": "D",
            "【X2_F_STATUS】": "由模型辅助标注；Tianle Lee 负责人工抽查，抽查结果由 yx Lee 导入附表 F1 的\"人工抽查\"列（当前均为\"待抽查\"）。\"理由\"列是模型标注的理由，未经核实。"})
        col = ["待抽查"] * len(g)
    else:
        agree = f"人工与模型标注一致 {int(summ.n_agree)} / 30 篇（一致率 {summ.agreement:.3f}，Cohen's κ = {summ.kappa:.3f}）"
        tok.update({
            "【X2_STATUS】": "模型辅助标注后经 Tianle Lee 逐篇人工抽查，以人工类别为准",
            "【X2_DETAIL】": (f"A 疑似标签问题 {cnt['A']} 篇（其中给出原报道出处的 {int(summ.get('human_A_with_source', 0))} 篇）；B 观点或评论类、真假边界模糊 {cnt['B']} 篇；C 可以从内容判断的模型错误 {cnt['C']} 篇；"
                             f"D 正文过短或残缺 {cnt['D']} 篇。{agree}。"),
            "【X2_LIMIT】": f"经人工抽查，与模型辅助标注一致 {int(summ.n_agree)} / 30 篇，仍属主观判断；样本是高置信精选个案。",
            "【X2_EVID_NOTE】": "（经人工抽查）", "【X2_EVID】": "C",
            "【X2_F_STATUS】": (f"由模型辅助标注，Tianle Lee 逐篇人工抽查；附表 F1 的\"类别\"列为模型标注，\"人工抽查\"列为人工类别"
                                f"（与模型不同时标 *）。{agree}。")})
        col = [human.loc[r, "human_category"] + ("" if str(human.loc[r, "agree"]) == "是" else " *") for r in g.row_id]
    for k, v in tok.items():
        body = body.replace(k, v)
    lines = ["Table: 附表 F1 高置信错误复核（30 篇，按开发集行号；\"类别\"为模型标注，\"人工抽查\"为抽查人给出的类别）", "",
             "| 行号 | 出错的模型 | 真实 / 预测 | 类别 | 理由 | 人工抽查 |", "|---|---|---|---|---|---|"]
    for r, c in zip(g.itertuples(), col):
        lines.append(f"| {r.row_id} | {r.models.replace('DETECTOR', 'detector')} | {r.true} / {r.pred} | {r.cat} | {r.reason} | {c} |")
    body = body.replace("【X2TABLE】", "\n".join(lines))
    assert "【X2" not in body, "unfilled X2 token"
    rel = Path(os.path.relpath(FN, ROOT)).as_posix()
    body = body.replace("](../fake_news/", f"]({rel}/").replace("](media/", f"]({rel}/report_build/media/")
    # 中文语境的直双引号改为成对的中文引号（代码块与反引号内容除外）
    parts = re.split(r"(```.*?```)", body, flags=re.S)
    for i in range(0, len(parts), 2):
        segs = re.split(r"(`[^`\n]*`)", parts[i])
        for j in range(0, len(segs), 2):
            segs[j] = "\n".join(ln if ln.lstrip().startswith(":::") else re.sub(r'"([^"\n]{1,200}?)"', "\u201c\\1\u201d", ln)
                                for ln in segs[j].split("\n"))
        parts[i] = "".join(segs)
    body = "".join(parts)
    (ROOT / "报告正文.md").write_text(body, encoding="utf-8")

    # 核对：正文中每个上标标号都在文献表中
    used = set()
    for m in re.finditer(r"\^\\\[([^\\]+)\\\]\^", body):
        for part in m.group(1).split(","):
            part = part.strip()
            if "–" in part:
                a, b = map(int, part.split("–"))
                used |= set(range(a, b + 1))
            else:
                used.add(int(part))
    assert used == set(order.values()), (sorted(used), len(order))
    mp = ["| 新编号 | 旧编号（任务点 1 / 大纲） | 文献（第一作者，年份） |", "|---|---|---|"]
    for k, n in sorted(order.items(), key=lambda x: x[1]):
        old, ent = REFS[k]
        authors = re.split(r"\. (?=[A-Z\"“])", ent, maxsplit=1)[0]
        first = authors.split(",")[0].strip()
        year = (re.search(r"(?:\]\. |, |\[J\]\. )[^0-9]*?((?:19|20)\d{2})(?![\d.])", ent) or re.search(r"\((\d{4})-", ent)
                or re.search(r", ((?:19|20)\d{2})\.$", ent) or re.search(r"\b((?:19|20)\d{2})\b", ent))
        etal = " 等" if "," in authors else ""
        mp.append(f"| [{n}] | [{old}] | {first}{etal}，{year.group(1)} |")
    mp += ["", "注：Granik M 等（2017）的 IEEE 原文未取得，仅核对了引用格式与上下文的一致性，未核验原文；正文只引用其\"朴素贝叶斯\"这一事实性提及。"]
    (HERE / "ref_mapping.md").write_text("\n".join(mp) + "\n", encoding="utf-8")
    print("references:", len(order), "all cited and all citations resolved")
    print("\n".join(mp))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
