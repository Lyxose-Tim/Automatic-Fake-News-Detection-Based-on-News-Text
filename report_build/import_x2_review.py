# -*- coding: utf-8 -*-
"""导入 X2 人工抽查表（make_x2_sheet.py 生成、抽查人填好的 X2_抽查表.xlsx）。base 环境（pandas、openpyxl、scikit-learn）。
1) 检查是否填写完整：30 行、row_id 与模型标注未被改动、抽查类别 ∈ {A,B,C,D}、是否同意 ∈ {是,否}、"是否同意"与两种类别是否一致；
2) 计算人工与模型标注的一致率与 Cohen's κ；
3) 写 outputs/ext/x2_human_review.csv（逐篇）与 x2_human_summary.csv（汇总），并在 RESULTS.md 第 12.5 节末尾写入人工抽查结果；
4) 运行 RESULTS 数字核对，并调用 build_all.ps1 重新生成报告（附录 F"人工抽查"列、第 3.8 节统计与证据等级由 build_report.py 按人工结果填写）。
用法: python -I import_x2_review.py [X2_抽查表.xlsx 路径] [--reviewer "Tianle Lee"] [--check-only] [--no-build]
  默认路径为文稿目录（仓库的上一级目录，或环境变量 REPORT_DOC_DIR）下的 X2_抽查表.xlsx。
  --check-only  只检查与计算，不写任何文件；--no-build  写结果但不重新生成报告。
退出码：0 成功；2 表格未填完或有矛盾（会逐行列出）。"""
import argparse
import datetime
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
FN = HERE.parent
DOC = Path(os.environ.get("REPORT_DOC_DIR", FN.parent)).resolve()
EXT = FN / "outputs" / "ext"
COL_CAT, COL_AGREE, COL_NOTE = "抽查类别（A/B/C/D）", "是否同意（是/否）", "备注"
COL_EVID = "A 类证据（原报道链接或出处）"   # 审计后新增的可选列（旧表没有时按空处理）
BEGIN, END = "<!-- X2_HUMAN_BEGIN -->", "<!-- X2_HUMAN_END -->"


def load(path):
    df = pd.read_excel(path, sheet_name="抽查", dtype=str, keep_default_na=False)
    need = ["编号", "row_id", "模型标注类别", COL_CAT, COL_AGREE, COL_NOTE]
    miss = [c for c in need if c not in df.columns]
    if miss:
        sys.exit(f"工作表\"抽查\"缺少列：{miss}（请不要修改表头）")
    if COL_EVID not in df.columns:
        df[COL_EVID] = ""
    return df


def validate(df):
    ref = pd.read_csv(EXT / "x2_error_review.csv", keep_default_na=False).groupby("row_id", sort=False)["category"].first()
    errs = []
    if len(df) != 30:
        errs.append(f"应为 30 行，实际 {len(df)} 行（请不要增删行）")
    rid = pd.to_numeric(df["row_id"], errors="coerce")
    if list(rid) != list(ref.index):
        errs.append("row_id 或行的顺序与原表不同（请不要修改 row_id、不要排序后保存）")
    cat = df[COL_CAT].str.strip().str.upper()
    agree = df[COL_AGREE].str.strip()
    model = df["模型标注类别"].str.strip()
    for i in range(len(df)):
        no = df["编号"].iloc[i]
        if len(ref) == len(df) and model.iloc[i] != ref.iloc[i]:
            errs.append(f"第 {no} 行：\"模型标注类别\"被改动（应为 {ref.iloc[i]}）")
        if cat.iloc[i] not in ("A", "B", "C", "D"):
            errs.append(f"第 {no} 行：抽查类别未填或不是 A/B/C/D（当前：{df[COL_CAT].iloc[i]!r}）")
        if agree.iloc[i] not in ("是", "否"):
            errs.append(f"第 {no} 行：是否同意未填或不是 是/否（当前：{df[COL_AGREE].iloc[i]!r}）")
        elif cat.iloc[i] in ("A", "B", "C", "D"):
            if agree.iloc[i] == "是" and cat.iloc[i] != model.iloc[i]:
                errs.append(f"第 {no} 行：选了\"是\"，但抽查类别 {cat.iloc[i]} 与模型类别 {model.iloc[i]} 不同")
            if agree.iloc[i] == "否" and cat.iloc[i] == model.iloc[i]:
                errs.append(f"第 {no} 行：选了\"否\"，但抽查类别与模型类别相同（{cat.iloc[i]}）")
    return errs, cat, agree, model, rid


def kappa(a, b):
    from sklearn.metrics import cohen_kappa_score
    return float(cohen_kappa_score(a, b, labels=["A", "B", "C", "D"]))


def update_results(text_block):
    p = FN / "RESULTS.md"
    s = p.read_text(encoding="utf-8")
    block = f"{BEGIN}\n{text_block}\n{END}"
    if BEGIN in s:
        s = re.sub(re.escape(BEGIN) + r".*?" + re.escape(END), lambda m: block, s, flags=re.S)
    else:
        i = s.index("### 12.6")
        s = s[:i] + block + "\n\n" + s[i:]
    p.write_text(s, encoding="utf-8", newline="\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xlsx", nargs="?", default=str(DOC / "X2_抽查表.xlsx"))
    ap.add_argument("--reviewer", default="Tianle Lee")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--no-build", action="store_true")
    a = ap.parse_args()
    path = Path(a.xlsx)
    df = load(path)
    errs, cat, agree, model, rid = validate(df)
    if errs:
        print(f"抽查表未通过检查（{len(errs)} 处），请修改后重新导入：")
        for e in errs:
            print("  -", e)
        sys.exit(2)
    n_agree = int((cat == model).sum())
    k = kappa(model, cat)
    summ = {"reviewer": a.reviewer, "n": 30, "n_agree": n_agree, "agreement": n_agree / 30, "kappa": k}
    summ.update({f"human_{c}": int((cat == c).sum()) for c in "ABCD"})
    summ.update({f"model_{c}": int((model == c).sum()) for c in "ABCD"})
    evid = df[COL_EVID].str.strip()
    summ["human_A_with_source"] = int(((cat == "A") & (evid != "")).sum())
    summ.update({"source_file": path.name, "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                 "imported_at": datetime.datetime.now().isoformat(timespec="seconds")})
    print("检查通过。人工 A/B/C/D =", [summ[f"human_{c}"] for c in "ABCD"], " 模型 A/B/C/D =", [summ[f"model_{c}"] for c in "ABCD"])
    print(f"一致 {n_agree}/30，一致率 {n_agree / 30:.3f}，Cohen's κ = {k:.3f}")
    if a.check_only:
        return
    rows = pd.DataFrame({"row_id": rid.astype(int), "model_category": model, "human_category": cat, "agree": agree,
                         "note": df[COL_NOTE].str.strip(), "a_source": evid})
    rows.to_csv(EXT / "x2_human_review.csv", index=False, encoding="utf-8", lineterminator="\n")
    pd.DataFrame([summ]).to_csv(EXT / "x2_human_summary.csv", index=False, encoding="utf-8", lineterminator="\n")
    update_results(
        f"**人工抽查（{a.reviewer}，导入于 {summ['imported_at'][:10]}；`x2_human_review`、`x2_human_summary`）：** 30 篇逐篇抽查，"
        f"人工类别 A {summ['human_A']} / B {summ['human_B']} / C {summ['human_C']} / D {summ['human_D']}"
        f"（模型标注为 {summ['model_A']} / {summ['model_B']} / {summ['model_C']} / {summ['model_D']}）；"
        f"与模型标注一致 {n_agree} / 30 篇，一致率 {n_agree / 30:.3f}，Cohen's κ = {k:.3f}；人工判为 A 且给出原报道出处的 {summ['human_A_with_source']} 篇，只有这些篇目可写作\"转载\"。报告中的 P22 统计以人工类别为准，"
        f"证据等级由 D（未经人工复核的主观标注）改为 C（经人工复核）。")
    py = sys.executable
    r = subprocess.run([py, "-I", str(FN / "_eval_scripts" / "check_results_numbers.py"), str(FN)], capture_output=True, text=True, encoding="utf-8")
    print(r.stdout.strip())
    if "[]" not in r.stdout.splitlines()[-1]:
        sys.exit("RESULTS.md 数字核对未通过，请检查")
    if a.no_build:
        return
    env = dict(os.environ, FAKE_NEWS_BASE_PY=py)
    r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(HERE / "build_all.ps1")], env=env)
    if r.returncode != 0:
        sys.exit("报告重新生成失败")
    print("报告已重新生成：", DOC / "报告初稿.docx", "与", HERE / "报告初稿.pdf")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
