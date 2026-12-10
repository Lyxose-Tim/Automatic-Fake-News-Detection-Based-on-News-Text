# -*- coding: utf-8 -*-
"""结果冻结：计算 outputs/tables/、outputs/figures/ 下全部文件与 RESULTS.md 的 SHA256，写入 outputs/logs/results_freeze.txt。
用法: python -I freeze_results.py <fake_news_dir> [verify]"""
import sys, hashlib, datetime
from pathlib import Path

root = Path(sys.argv[1])
if len(sys.argv) > 2 and sys.argv[2] == "verify-v2-data":
    # O 阶段：v2 快照中 outputs/final/**（表格与模型文件）必须不变；deliver/** 与 RESULTS.md 按要求更新，哈希预期改变
    o2 = root / "outputs" / "logs" / "results_freeze_v2.txt"
    old = [l for l in o2.read_text(encoding="utf-8").splitlines() if "  " in l and not l.startswith("#")]
    keep = [l for l in old if l.split("  ", 1)[1].startswith("outputs/final/")]
    bad = [l for l in keep if not (root / l.split("  ", 1)[1]).exists()
           or hashlib.sha256((root / l.split("  ", 1)[1]).read_bytes()).hexdigest() != l.split("  ", 1)[0]]
    changed = [l.split("  ", 1)[1] for l in old if not l.split("  ", 1)[1].startswith("outputs/final/")
               and (not (root / l.split("  ", 1)[1]).exists()
                    or hashlib.sha256((root / l.split("  ", 1)[1]).read_bytes()).hexdigest() != l.split("  ", 1)[0])]
    assert not bad, f"v2 outputs/final files changed: {bad[:5]}"
    print("V2 DATA VERIFIED:", len(keep), "outputs/final files unchanged; updated deliver/RESULTS files:", changed)
    sys.exit(0)
if len(sys.argv) > 2 and sys.argv[2] == "verify-v3-data":
    # X 阶段：v3 快照中 outputs/opt/**（表格与模型文件）与 deliver/** 必须不变；RESULTS.md 按要求更新
    o3 = root / "outputs" / "logs" / "snapshot_v3.txt"
    old = [l for l in o3.read_text(encoding="utf-8").splitlines() if "  " in l and not l.startswith("#")]
    # Y 阶段起 deliver/model_card.md 按用户要求更新（D18），不再参与比对
    keep = [l for l in old if not l.endswith("  RESULTS.md") and not l.endswith("  deliver/model_card.md")]
    # 审计回应阶段起，三个交付代码文件按审计意见修改（D20：演示入口、pred_label 列名、回归测试输出目录），不再参与比对
    keep = [l for l in keep if not l.endswith(("  deliver/demo_server.py", "  deliver/predict.py", "  deliver/tests/test_deliver.py"))]
    bad = [l for l in keep if not (root / l.split("  ", 1)[1]).exists()
           or hashlib.sha256((root / l.split("  ", 1)[1]).read_bytes()).hexdigest() != l.split("  ", 1)[0]]
    assert not bad, f"v3 data files changed: {bad[:5]}"
    print("V3 DATA VERIFIED:", len(keep), "outputs/opt + deliver files unchanged (RESULTS.md, model_card.md updated as required)")
    sys.exit(0)
if len(sys.argv) > 2 and sys.argv[2] == "verify-v4-data":
    # Y 阶段：v4 中 outputs/ext/** 的已有文件必须不变；RESULTS.md、FIGURES_v3.md、README_run.md 按要求更新
    o4 = root / "outputs" / "logs" / "snapshot_v4.txt"
    old = [l for l in o4.read_text(encoding="utf-8").splitlines() if "  " in l and not l.startswith("#")]
    keep = [l for l in old if l.split("  ", 1)[1].startswith("outputs/ext/")]
    bad = [l for l in keep if not (root / l.split("  ", 1)[1]).exists()
           or hashlib.sha256((root / l.split("  ", 1)[1]).read_bytes()).hexdigest() != l.split("  ", 1)[0]]
    assert not bad, f"v4 outputs/ext files changed: {bad[:5]}"
    print("V4 DATA VERIFIED:", len(keep), "outputs/ext files unchanged (documents updated as required)")
    sys.exit(0)
if len(sys.argv) > 2 and sys.argv[2] == "v16":
    # 结论改为 IEEE Transactions 式连续论述（D28）
    doc = root.parent
    fs = sorted((root / "outputs" / "figures").glob("*.png")) + sorted((root / "report_build" / "drawio").glob("*"))
    fs += [root / n for n in ("RESULTS.md", "outputs/figures/FIGURES_v3.md", "_eval_scripts/redraw_zh_figs.py",
                              "report_build/make_figs.py", "report_build/number_equations.py", "report_build/format_docx.py",
                              "report_build/postprocess.ps1", "report_build/build_all.ps1", "report_build/报告正文_src.md",
                              "report_build/报告初稿.pdf") if (root / n).exists()]
    fs = [f for f in fs if f.is_file() and "__pycache__" not in f.parts]
    ls = [f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(root).as_posix()}" for f in fs]
    ls += [f"{hashlib.sha256((doc / n).read_bytes()).hexdigest()}  ../{n}" for n in ("报告正文.md", "报告初稿.docx") if (doc / n).exists()]
    o16 = root / "outputs" / "logs" / "snapshot_v16.txt"
    head = [f"# milestone snapshot v16 (IEEE-style conclusion; D28) at {datetime.datetime.now().isoformat(timespec='seconds')}",
            f"# {len(ls)} files (SHA256); paths relative to the repository root, ../ = document folder"]
    o16.write_text("\n".join(head + ls) + "\n", encoding="utf-8")
    print("snapshot v16", len(ls), "files ->", o16)
    sys.exit(0)
if len(sys.argv) > 2 and sys.argv[2] == "v15":
    # 去掉表注、结论按作业要求重写（D27）
    doc = root.parent
    fs = sorted((root / "outputs" / "figures").glob("*.png")) + sorted((root / "report_build" / "drawio").glob("*"))
    fs += [root / n for n in ("RESULTS.md", "outputs/figures/FIGURES_v3.md", "_eval_scripts/redraw_zh_figs.py",
                              "report_build/make_figs.py", "report_build/number_equations.py", "report_build/format_docx.py",
                              "report_build/postprocess.ps1", "report_build/build_all.ps1", "report_build/报告正文_src.md",
                              "report_build/报告初稿.pdf") if (root / n).exists()]
    fs = [f for f in fs if f.is_file() and "__pycache__" not in f.parts]
    ls = [f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(root).as_posix()}" for f in fs]
    ls += [f"{hashlib.sha256((doc / n).read_bytes()).hexdigest()}  ../{n}" for n in ("报告正文.md", "报告初稿.docx") if (doc / n).exists()]
    o15 = root / "outputs" / "logs" / "snapshot_v15.txt"
    head = [f"# milestone snapshot v15 (table notes removed, conclusion rewritten; D27) at {datetime.datetime.now().isoformat(timespec='seconds')}",
            f"# {len(ls)} files (SHA256); paths relative to the repository root, ../ = document folder"]
    o15.write_text("\n".join(head + ls) + "\n", encoding="utf-8")
    print("snapshot v15", len(ls), "files ->", o15)
    sys.exit(0)
if len(sys.argv) > 2 and sys.argv[2] == "v14":
    # 中文版报告图、题注与表格版式、分页调整（D26）
    doc = root.parent
    fs = sorted((root / "outputs" / "figures").glob("*.png")) + sorted((root / "report_build" / "drawio").glob("*"))
    fs += [root / n for n in ("RESULTS.md", "outputs/figures/FIGURES_v3.md", "_eval_scripts/redraw_zh_figs.py",
                              "report_build/make_figs.py", "report_build/number_equations.py", "report_build/format_docx.py",
                              "report_build/postprocess.ps1", "report_build/build_all.ps1", "report_build/报告正文_src.md",
                              "report_build/报告初稿.pdf") if (root / n).exists()]
    fs = [f for f in fs if f.is_file() and "__pycache__" not in f.parts]
    ls = [f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(root).as_posix()}" for f in fs]
    ls += [f"{hashlib.sha256((doc / n).read_bytes()).hexdigest()}  ../{n}" for n in ("报告正文.md", "报告初稿.docx") if (doc / n).exists()]
    o14 = root / "outputs" / "logs" / "snapshot_v14.txt"
    head = [f"# milestone snapshot v14 (Chinese figures, caption and table layout, pagination; D26) at {datetime.datetime.now().isoformat(timespec='seconds')}",
            f"# {len(ls)} files (SHA256); paths relative to the repository root, ../ = document folder"]
    o14.write_text("\n".join(head + ls) + "\n", encoding="utf-8")
    print("snapshot v14", len(ls), "files ->", o14)
    sys.exit(0)
if len(sys.argv) > 2 and sys.argv[2] == "v13":
    # 报告图 draw.io 重绘、数据图明亮配色、公式编号（D25）
    doc = root.parent
    fs = sorted((root / "outputs" / "figures").glob("*.png")) + sorted((root / "report_build" / "drawio").glob("*"))
    fs += [root / n for n in ("RESULTS.md", "outputs/figures/FIGURES_v3.md", "_eval_scripts/recolor_figs.py",
                              "report_build/make_figs.py", "report_build/number_equations.py", "report_build/build_all.ps1",
                              "report_build/报告正文_src.md", "report_build/报告初稿.pdf") if (root / n).exists()]
    fs = [f for f in fs if f.is_file() and "__pycache__" not in f.parts]
    ls = [f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(root).as_posix()}" for f in fs]
    ls += [f"{hashlib.sha256((doc / n).read_bytes()).hexdigest()}  ../{n}" for n in ("报告正文.md", "报告初稿.docx") if (doc / n).exists()]
    o13 = root / "outputs" / "logs" / "snapshot_v13.txt"
    head = [f"# milestone snapshot v13 (draw.io figures, bright palette, numbered equations; D25) at {datetime.datetime.now().isoformat(timespec='seconds')}",
            f"# {len(ls)} files (SHA256); paths relative to the repository root, ../ = document folder"]
    o13.write_text("\n".join(head + ls) + "\n", encoding="utf-8")
    print("snapshot v13", len(ls), "files ->", o13)
    sys.exit(0)
if len(sys.argv) > 2 and sys.argv[2] == "v12":
    # X2 人工抽查导入（D23）与报告摘要、引导语改写（D24）
    doc = root.parent
    names = ["RESULTS.md", "outputs/ext/x2_human_review.csv", "outputs/ext/x2_human_summary.csv",
             "report_build/报告正文_src.md", "report_build/build_report.py", "report_build/make_x2_sheet.py",
             "report_build/import_x2_review.py", "report_build/报告初稿.pdf"]
    fs = [root / n for n in names if (root / n).exists()]
    ls = [f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(root).as_posix()}" for f in fs]
    ls += [f"{hashlib.sha256((doc / n).read_bytes()).hexdigest()}  ../{n}" for n in ("报告正文.md", "报告初稿.docx", "X2_抽查表.xlsx")
           if (doc / n).exists()]
    o12 = root / "outputs" / "logs" / "snapshot_v12.txt"
    head = [f"# milestone snapshot v12 (X2 human review imported, abstract and lead-ins rewritten; D23, D24) at {datetime.datetime.now().isoformat(timespec='seconds')}",
            f"# {len(ls)} files (SHA256); paths relative to the repository root, ../ = document folder (the filled X2 workbook is recorded by hash only)"]
    o12.write_text("\n".join(head + ls) + "\n", encoding="utf-8")
    print("snapshot v12", len(ls), "files ->", o12)
    sys.exit(0)
if len(sys.argv) > 2 and sys.argv[2] == "v11":
    # 图中旧代号改为新编号、报告文字按审读意见修订（D22）
    doc = root.parent
    names = ["RESULTS.md", "src/s26_opt.py", "src/s26b_opt_post.py", "src/s28_ext.py",
             "_eval_scripts/redraw_relabelled_figs.py", "_eval_scripts/check_old_codes.py", "outputs/figures/FIGURES_v3.md",
             "outputs/figures/fig19_o1_stress_test.png", "outputs/figures/fig20_reliability.png", "outputs/figures/fig21_risk_coverage.png",
             "outputs/figures/fig22_error_breakdown.png", "outputs/figures/fig23_external_stress.png", "outputs/figures/fig25_external_seeds.png",
             "report_build/报告正文_src.md", "report_build/build_report.py", "report_build/报告初稿.pdf"]
    fs = [root / n for n in names if (root / n).exists()]
    ls = [f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(root).as_posix()}" for f in fs]
    ls += [f"{hashlib.sha256((doc / n).read_bytes()).hexdigest()}  ../{n}" for n in ("报告正文.md", "报告初稿.docx") if (doc / n).exists()]
    o11 = root / "outputs" / "logs" / "snapshot_v11.txt"
    head = [f"# milestone snapshot v11 (figure relabelling and prose revision, D22) at {datetime.datetime.now().isoformat(timespec='seconds')}",
            f"# {len(ls)} files (SHA256); paths relative to the repository root, ../ = document folder"]
    o11.write_text("\n".join(head + ls) + "\n", encoding="utf-8")
    print("snapshot v11", len(ls), "files ->", o11)
    sys.exit(0)
if len(sys.argv) > 2 and sys.argv[2] == "v10":
    # 报告按审计修订（D21）：报告源稿与生成脚本、X2 流程脚本、两张报告示意图、文档；文稿目录中的报告成品与审计文档
    doc = root.parent
    names = ["RESULTS.md", "README_run.md", "deliver/predict.py", "src/s32_audit.py", "outputs/audit/audit_key_numbers.csv",
             "outputs/figures/fig26_research_framework.png", "outputs/figures/fig27_data_evaluation_flow.png",
             "report_build/报告正文_src.md", "report_build/build_report.py", "report_build/check_report_numbers.py",
             "report_build/make_figs.py", "report_build/make_x2_sheet.py", "report_build/import_x2_review.py",
             "report_build/ref_mapping.md", "report_build/报告初稿.pdf"]
    fs = [root / n for n in names if (root / n).exists()]
    ls = [f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(root).as_posix()}" for f in fs]
    ls += [f"{hashlib.sha256((doc / n).read_bytes()).hexdigest()}  ../{n}" for n in
           ("报告正文.md", "报告初稿.docx", "报告修订清单_审计.md") if (doc / n).exists()]
    o10 = root / "outputs" / "logs" / "snapshot_v10.txt"
    head = [f"# milestone snapshot v10 (report revised per the independent audit, D21) at {datetime.datetime.now().isoformat(timespec='seconds')}",
            f"# {len(ls)} files (SHA256); paths relative to the repository root, ../ = document folder; the X2 workbook is not recorded (it will be filled in)"]
    o10.write_text("\n".join(head + ls) + "\n", encoding="utf-8")
    print("snapshot v10", len(ls), "files ->", o10)
    sys.exit(0)
if len(sys.argv) > 2 and sys.argv[2] == "v9":
    # 独立审计后的修正：审计回应分析 P30–P34 的全部输出、登记计划、新增与修改的脚本和文档（已有结果表不变）
    names = ["RESULTS.md", "README.md", "README_run.md", "实验编号对照.md", ".gitignore",
             "src/common.py", "src/s02_split.py", "src/s23_f2_train.py", "src/s32_audit.py",
             "deliver/predict.py", "deliver/demo_server.py", "deliver/tests/test_deliver.py", "deliver/model_card.md",
             "_eval_scripts/check_old_codes.py", "_eval_scripts/check_ext_doc_preds.py",
             "_eval_scripts/check_results_numbers.py", "_eval_scripts/freeze_results.py",
             "outputs/logs/audit_plan.sha256", "outputs/logs/frozen_split.csv", "outputs/final/lr_vocab_frozen.json",
             "outputs/ext/x1_doc_predictions.csv.gz"]
    fs = [root / n for n in names if (root / n).exists()] + sorted((root / "outputs" / "audit").glob("*"))
    ls = [f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(root).as_posix()}" for f in fs]
    o9 = root / "outputs" / "logs" / "snapshot_v9.txt"
    head = [f"# milestone snapshot v9 (independent-audit revision: P30-P34, renumbering, reproducibility fixes) at {datetime.datetime.now().isoformat(timespec='seconds')}",
            f"# {len(ls)} files (SHA256); paths relative to the repository root; result files that existed before this stage are unchanged"]
    o9.write_text("\n".join(head + ls) + "\n", encoding="utf-8")
    print("snapshot v9", len(ls), "files ->", o9)
    sys.exit(0)
if len(sys.argv) > 2 and sys.argv[2] == "v8":
    # 定稿前修订：报告源文件与构建脚本、X2 抽查流程脚本、文档；文稿目录中的报告成品与检查清单（抽查表不记录，可能已被填写）
    doc = root.parent
    names = ["RESULTS.md", "README.md", "README_run.md", ".gitignore", "outputs/figures/FIGURES_v3.md",
             "report_build/报告正文_src.md", "report_build/build_report.py", "report_build/check_report_numbers.py",
             "report_build/make_figs.py", "report_build/postprocess.ps1", "report_build/build_all.ps1",
             "report_build/ref_mapping.md", "report_build/make_x2_sheet.py", "report_build/import_x2_review.py",
             "report_build/报告初稿.pdf", "outputs/ext/x2_error_review.csv"]
    fs = [root / n for n in names if (root / n).exists()]
    ls = [f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(root).as_posix()}" for f in fs]
    ls += [f"{hashlib.sha256((doc / n).read_bytes()).hexdigest()}  ../{n}" for n in ("报告正文.md", "报告初稿.docx", "定稿检查清单.md")
           if (doc / n).exists()]
    o8 = root / "outputs" / "logs" / "snapshot_v8.txt"
    head = [f"# milestone snapshot v8 (pre-final revision: proofreading, references, X2 review workflow) at {datetime.datetime.now().isoformat(timespec='seconds')}",
            f"# {len(ls)} files (SHA256); paths relative to the repository root, ../ = document folder; results tables unchanged since v7"]
    o8.write_text("\n".join(head + ls) + "\n", encoding="utf-8")
    print("snapshot v8", len(ls), "files ->", o8)
    sys.exit(0)
if len(sys.argv) > 2 and sys.argv[2] == "v7":
    # Z 阶段：outputs/plan_fill/**（不含模型权重）、fig29–fig31、新脚本、文档与报告文件
    doc = root.parent
    fs = sorted(p for p in (root / "outputs" / "plan_fill").rglob("*") if p.is_file() and "models" not in p.parts)
    fs += sorted((root / "outputs" / "figures").glob("fig29_*.png")) + sorted((root / "outputs" / "figures").glob("fig3[01]_*.png"))
    fs += [root / x for x in ("RESULTS.md", "README.md", "README_run.md", ".gitignore", "outputs/figures/FIGURES_v3.md",
                              "outputs/logs/z_plan.sha256", "src/s30_plan_fill.py", "src/s31_plan_fill_bert.py", "src/config.py",
                              "report_build/报告正文_src.md", "report_build/build_report.py", "report_build/check_report_numbers.py",
                              "report_build/make_figs.py", "report_build/postprocess.ps1", "report_build/build_all.ps1",
                              "report_build/ref_mapping.md", "report_build/报告初稿.pdf")]
    fs = [f for f in fs if f.exists()]
    ls = [f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(root).as_posix()}" for f in fs]
    ls += [f"{hashlib.sha256((doc / n).read_bytes()).hexdigest()}  ../{n}" for n in ("报告正文.md", "报告初稿.docx") if (doc / n).exists()]
    o7 = root / "outputs" / "logs" / "snapshot_v7.txt"
    head = [f"# milestone snapshot v7 (Z stage: completing the task-1 plan + report update) at {datetime.datetime.now().isoformat(timespec='seconds')}",
            f"# {len(ls)} files: outputs/plan_fill/** (no model weights), fig29-fig31, new scripts, documents and report files (SHA256);"
            " paths relative to the repository root, ../ = document folder"]
    o7.write_text("\n".join(head + ls) + "\n", encoding="utf-8")
    print("snapshot v7", len(ls), "files ->", o7)
    sys.exit(0)
if len(sys.argv) > 2 and sys.argv[2] == "v5":
    fs = sorted(p for p in (root / "outputs" / "ext").rglob("*") if p.is_file()) + \
        [root / "RESULTS.md", root / "outputs" / "figures" / "FIGURES_v3.md", root / "README_run.md", root / "deliver" / "model_card.md"]
    ls = [f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(root).as_posix()}" for f in fs]
    o5 = root / "outputs" / "logs" / "snapshot_v5.txt"
    head = [f"# milestone snapshot v5 (Y stage: seed-level supplement + consistency) at {datetime.datetime.now().isoformat(timespec='seconds')}",
            f"# {len(ls)} files: outputs/ext/**, RESULTS.md, FIGURES_v3.md, README_run.md, deliver/model_card.md (SHA256)"]
    o5.write_text("\n".join(head + ls) + "\n", encoding="utf-8")
    print("snapshot v5", len(ls), "files ->", o5)
    sys.exit(0)
if len(sys.argv) > 2 and sys.argv[2] == "v4":
    # 里程碑快照 v4（X 阶段，最后一轮实验）：outputs/ext/**、RESULTS.md、FIGURES_v3.md、README_run.md
    fs = sorted(p for p in (root / "outputs" / "ext").rglob("*") if p.is_file()) + \
        [root / "RESULTS.md", root / "outputs" / "figures" / "FIGURES_v3.md", root / "README_run.md"]
    ls = [f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(root).as_posix()}" for f in fs]
    o4 = root / "outputs" / "logs" / "snapshot_v4.txt"
    head = [f"# milestone snapshot v4 (X stage, last experiments) at {datetime.datetime.now().isoformat(timespec='seconds')}",
            f"# {len(ls)} files: outputs/ext/**, RESULTS.md, outputs/figures/FIGURES_v3.md, README_run.md (SHA256); "
            "earlier: results_freeze.txt (v1), results_freeze_v2.txt (v2), snapshot_v3.txt (v3)"]
    o4.write_text("\n".join(head + ls) + "\n", encoding="utf-8")
    print("snapshot v4", len(ls), "files ->", o4)
    sys.exit(0)
if len(sys.argv) > 2 and sys.argv[2] == "v3":
    # 里程碑快照 v3（不是冻结）：outputs/opt/**（含模型权重）、deliver/** 与 RESULTS.md
    fs = sorted(p for d in ("outputs/opt", "deliver") for p in (root / d).rglob("*") if p.is_file()
                and "__pycache__" not in p.parts) + [root / "RESULTS.md"]
    ls = [f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(root).as_posix()}" for f in fs]
    o3 = root / "outputs" / "logs" / "snapshot_v3.txt"
    head = [f"# milestone snapshot v3 (O stage; not a freeze) at {datetime.datetime.now().isoformat(timespec='seconds')}",
            f"# {len(ls)} files: outputs/opt/**, deliver/**, RESULTS.md (SHA256); earlier: results_freeze.txt (v1), results_freeze_v2.txt (v2)"]
    o3.write_text("\n".join(head + ls) + "\n", encoding="utf-8")
    print("snapshot v3", len(ls), "files ->", o3)
    sys.exit(0)
if len(sys.argv) > 2 and sys.argv[2] == "v2":
    # v2：outputs/final/（含模型权重）、deliver/ 与 RESULTS.md
    fs = sorted(p for d in ("outputs/final", "deliver") for p in (root / d).rglob("*") if p.is_file()
                and "__pycache__" not in p.parts) + [root / "RESULTS.md"]
    ls = [f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(root).as_posix()}" for f in fs]
    o2 = root / "outputs" / "logs" / "results_freeze_v2.txt"
    head = [f"# results frozen (v2, final delivery) at {datetime.datetime.now().isoformat(timespec='seconds')}",
            f"# {len(ls)} files: outputs/final/**, deliver/**, RESULTS.md (SHA256); v1 = results_freeze.txt"]
    o2.write_text("\n".join(head + ls) + "\n", encoding="utf-8")
    print("frozen v2", len(ls), "files ->", o2)
    sys.exit(0)
files = sorted(list((root / "outputs" / "tables").glob("*")) + list((root / "outputs" / "figures").glob("*"))) \
    + [root / "RESULTS.md"]
files = [f for f in files if f.is_file()]
lines = [f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(root).as_posix()}" for f in files]
out = root / "outputs" / "logs" / "results_freeze.txt"
if len(sys.argv) > 2 and sys.argv[2] == "verify":
    old = [l for l in out.read_text(encoding="utf-8").splitlines() if "  " in l and not l.startswith("#")]
    assert old == lines, "frozen results changed!"
    print("FREEZE VERIFIED:", len(lines), "files unchanged")
elif len(sys.argv) > 2 and sys.argv[2] == "verify-v1-data":
    # 最终交付阶段：v1 的表格与图必须不变；RESULTS.md 按要求新增第 10 节，哈希预期改变（新哈希记入 v2）
    old = [l for l in out.read_text(encoding="utf-8").splitlines() if "  " in l and not l.startswith("#")]
    # D25/D26：报告用图换成明亮配色并改为中文（_eval_scripts/redraw_zh_figs.py 按已存结果表重画，数字不变），
    # 这些 PNG 不再参与比对；换色前的版本在 git 历史（f47cd94）中。表格仍须逐个不变。
    D25 = {f"outputs/figures/{n}.png" for n in ("fig03_model_comparison", "fig04_feature_ablation", "fig05_validation_curve",
           "fig07_shortcut_ablation", "fig09_top_coefficients", "fig12_bert_vs_lr", "fig13_transfer_decomposition",
           "fig15_textcnn_60_epochs", "fig16_bert_truncation_cv")}
    keep = lambda ls: [l for l in ls if not l.endswith("  RESULTS.md") and l.split("  ", 1)[1] not in D25]
    cur = {l.split("  ", 1)[1]: l for l in lines}
    missing = [l for l in keep(old) if l.split("  ", 1)[1] not in cur or cur[l.split("  ", 1)[1]] != l]
    extra = sorted(set(cur) - {l.split("  ", 1)[1] for l in old})
    assert not missing, f"v1 frozen files changed: {missing[:5]}"
    print("V1 DATA VERIFIED:", len(keep(old)), "tables/figures unchanged; files added since v1:", extra)
else:
    head = [f"# results frozen at {datetime.datetime.now().isoformat(timespec='seconds')}",
            f"# {len(lines)} files: outputs/tables/*, outputs/figures/*, RESULTS.md (SHA256)"]
    out.write_text("\n".join(head + lines) + "\n", encoding="utf-8")
    print("frozen", len(lines), "files ->", out)
