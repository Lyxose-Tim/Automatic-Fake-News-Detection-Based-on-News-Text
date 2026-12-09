# 复现说明（选题二 真假新闻识别）

所有命令都在项目根目录（即本仓库根目录）下、PowerShell 中运行，统一加 `-I`（隔离模式）。`news.csv` 不在仓库中，放在 `data/news.csv` 或项目根目录的上一级目录均可（见 `src/config.py`），只读，任何脚本都不会写它。设计文件 `实验设计.md` 已冻结，执行结果与偏离记录见 `RESULTS.md`。

## 1. 环境

| 名称 | python.exe | 版本要点 | 用途 |
|---|---|---|---|
| base | Anaconda 基础环境的 `python.exe` | Python 3.13.9、scikit-learn 1.7.2、pandas 2.3.3、numpy 2.3.5、scipy 1.16.3、matplotlib 3.10.6 | s01–s10、s13、s14、s16 |
| task_adapter_pp | `<conda 目录>\envs\task_adapter_pp\python.exe` | Python 3.9.25、torch 2.0.1（CUDA 11.8）、scikit-learn 1.2.2、pandas 2.0.3 | s11、s17 |
| CUMCM | `<conda 目录>\envs\CUMCM\python.exe` | Python 3.11.15、torch 2.14.1+cu130、transformers 5.26.0、scikit-learn 1.5.2、pandas 2.2.3 | s12、s15 |

- 完整包清单：`env/base_pip_freeze.txt`、`env/task_adapter_pp_pip_freeze.txt`、`env/CUMCM_pip_freeze.txt`（`pip freeze` 导出；conda 安装的包会显示为本地路径）。
- CUMCM 的 torch 与 transformers 是阶段 1 安装的，安装时钉住了原有全部包，见 `_eval_scripts/out/env_cumcm.txt`。
- DistilBERT 权重离线读取自 `%USERPROFILE%\.cache\huggingface\hub\models--distilbert-base-uncased`；s12 / s15 会设置 `HF_HUB_OFFLINE=1` 和 `USE_HUB_KERNELS=NO`。
- GPU：RTX 4060 Laptop 8 GB。s11、s12、s15、s17 需要 CUDA。
- **跨机器复现（审计 P1-13 后补充）：** 划分依赖 scikit-learn 版本。用 1.8.0 运行 `s02` 会得到另一份测试集（只有 241 篇相同）；必须用 base 的 scikit-learn 1.7.2。`s02` 写盘前会与 `outputs/logs/frozen_split.csv`（与冻结的 `data/splits.csv` 逐字节相同，MD5 `aee617d3…`）核对，不一致时报错且不覆盖已有划分；也可以直接把该文件复制为 `data/splits.csv`，并用 `common.verify_frozen_split()` 只读核对。
- FINAL_LR 的字符词表在第 20,000 位有 26 个同频（234 次）词项，不同 CPU 指令路径（NumPy 的 AVX2 / AVX-512 分派）可能取舍不同，导致极少数样本的预测不同。两种处理：用 `s23_f2_train.py --job lr --frozen-vocab` 读取冻结词表 `outputs/final/lr_vocab_frozen.json`；或在运行前设置 `$env:NPY_DISABLE_CPU_FEATURES = "AVX2,AVX512F,AVX512CD,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL"`。

下文用 `$base`、`$tap`、`$cumcm` 指代上表三个 python.exe 路径，例如 `$base = "<Anaconda 目录>\python.exe"`、`$cumcm = "<conda 目录>\envs\CUMCM\python.exe"`。

## 2. 主线实验（按顺序）

"读测试集"一列为"是"的脚本会调用 `load_test()` 并写 `outputs/logs/test_access.log`；它们在结果文件已存在时拒绝运行（除非加 `--force`），**不要重复运行**。

| 顺序 | 命令 | 输入 | 主要输出（`outputs/tables/` 除非另注） | 耗时 | 读测试集 |
|---|---|---|---|---|---|
| 1 | `& $base -I src\s01_clean.py` | `news.csv` | `data/news_clean.csv`、`data/news_dropped.csv`、`eda_*`、fig01–02 | 约 11 s | 否 |
| 2 | `& $base -I src\s02_split.py` | news_clean | `data/splits.csv`、`data/splits.md5`、`split_sizes` | 约 1 s | 否 |
| 3 | `& $base -I src\s03_baselines.py` | 开发集 | `e1_*` | 约 34 s | 否 |
| 4 | `& $base -I src\s04_leakage.py` | 开发集、news_dropped | `e2_*` | 约 22 s | 否 |
| 5 | `& $base -I src\s05_models.py` | 开发集 | `e3_*`、fig03 | 约 54 s | 否 |
| 6 | `& $base -I src\s06_features.py` | 开发集、e3_best | `e4_*`、`outputs/f_best.json`、fig04 | 约 4 min | 否 |
| 7 | `& $base -I src\s07_tuning.py` | 开发集、f_best | `e5_*`、`outputs/c_best.json`、fig05–06 | 约 11 min | 否 |
| 8 | `& $base -I src\s08_shortcuts.py --jobs "same:V0,same:V1,same:V2"`，再依次 `--jobs "same:V3,same:V4"`、`--jobs "transfer:V0->V4,truncate:50,truncate:100"`、`--jobs "truncate:200,truncate:400"`（最后一批齐全后自动汇总） | 开发集、f_best、c_best | `outputs/e6_parts/`、`e6_*`、`outputs/finalists.json`、fig07、fig10 | 合计约 16 min | 否 |
| 9 | `& $base -I src\s09_final_test.py` | 开发集、**测试集**、finalists | `final_test`、`final_test_predictions`、fig08 | 约 2 min | **是** |
| 10 | `& $base -I src\s10_interpret.py` | 开发集、**测试集**、s09 预测 | `e8_*`、fig09 | 约 1 min | **是** |
| 11 | `& $tap -I src\s11_textcnn.py --stage cv` | 开发集 | `e9_cv_epochs`、`e9_summary` | 约 1 min | 否 |
| 12 | `& $tap -I src\s11_textcnn.py --stage final` | 开发集、**测试集** | `final_test_textcnn*`、fig11 | 约 40 s | **是** |
| 13 | `& $cumcm -I src\s12_bert.py --stage smoke` | 开发集 | `e10_smoke` | 约 2.5 min | 否 |
| 14 | `& $cumcm -I src\s12_bert.py --stage run --variant T1 --seed 42`，变体 T1/T2/T3 × 种子 42/43/44 共 9 条命令 | 开发集、**测试集** | `outputs/e10_parts/` | 每条约 3 min | **是** |
| 15 | `& $cumcm -I src\s12_bert.py --stage report` | e10_parts、s09 / s11 结果 | `e10_runs`、`e10_summary`、`e10_error_overlap`、`final_test_bert_predictions`、fig12 | <10 s | 否 |
| 16 | `& $base -I src\s13_key_numbers.py` | 已有结果表 | `key_numbers`（主线部分） | <5 s | 否 |

## 3. 事后补充分析（设计冻结后新增，只用开发集 CV 和已有预测）

| 顺序 | 命令 | 输出 | 耗时 | 读测试集 |
|---|---|---|---|---|
| 17 | `& $base -I src\s14_posthoc.py --jobs "p2_flip,p2_spacing,p1:20000"`，再 `--jobs "p1:100000,p1:None"`、`--jobs "typo:V5,typo:V6"`、`--jobs "typo:V5->V6,assemble"` | `outputs/p_parts/`、`p1_*`、`p2_*`，追加 `key_numbers` | 合计约 12 min | 否 |
| 18 | `& $cumcm -I _eval_scripts\check_bert_tokenizer.py "$PWD\src"` | `p2_bert_tokenizer_check` | <30 s | 否 |
| 19 | `& $base -I src\s16_posthoc2.py --jobs p3_cache`，再 `--jobs p3_decomp`、`--jobs "p3_retrain,p3_assemble"` | `outputs/p_parts/masked_dev_*.csv`、`p3_*` | 约 40 s + 3.5 min + 2.5 min | 否 |
| 20 | `& $cumcm -I src\s15_bert_cv.py --config T1cv --fold 0`，配置 T1cv/T3cv/T2cv/T4cv × 折 0–4 共 20 条命令；最后 `--stage assemble` | `outputs/p4_parts/`、`p4_*` | 每条约 2.5 min，合计约 50 min | 否 |
| 21 | `& $tap -I src\s17_textcnn_epochs.py` | `p5_*` | 约 2 min | 否 |
| 22 | `& $base -I src\s16_posthoc2.py --jobs "p6,p7,keynumbers"` | `p6_*`、fig13，追加 `key_numbers` | <5 s | 否 |

| 23 | `& $base -I src\s18_posthoc3.py --jobs p8` | `p8_*` | <5 s | 否 |
| 24 | `& $cumcm -I src\s19_cut_positions.py` | `p9_cut_positions` | 约 1.5 min | 否 |
| 25 | `& $base -I src\s18_posthoc3.py --jobs "p9_lr,p9_assemble,p10"` | `p9_*`、`p10_*` | 约 2 min | 否 |
| 26 | `& $base -I src\s18_posthoc3.py --jobs p11` | `p11_grid_edge` | 约 40 s | 否 |
| 27 | `& $tap -I src\s20_textcnn_converge.py --folds 0,1,2`，再 `--folds 3,4`，最后 `--assemble` | `outputs/p12_parts/`、`p12_*`、fig15 | 约 6.5 min | 否 |
| 28 | `& $base -I src\s18_posthoc3.py --jobs "p13,figs,keynumbers"` | `p13_*`、fig13、fig14、fig16–fig18，追加 `key_numbers` | 约 1.5 min | 否 |
| 29 | `& $base -I src\s21_figure_qc.py` | 重绘 fig01、fig03–fig12（只读结果表） | <30 s | 否 |
| 30 | `& $base -I _eval_scripts\freeze_results.py "$PWD"`（加 `verify` 只核对） | `outputs/logs/results_freeze.txt` | <5 s | 否 |

依赖：19 必须在 20 之前（s15 读 s16 生成的掩码缓存）；22 需要 19–21 的结果；24 必须在 25 之前；28 的 `figs` 需要 22–27 的结果。

## 3b. 最终模型与交付（F0–F5；输出在 `outputs/final/` 与 `deliver/`）

预注册计划：`outputs/final/final_plan.md`（SHA256 见 `outputs/logs/final_plan.sha256`，写于任何训练之前）。

| 顺序 | 命令 | 输出 | 耗时 | 读测试集 |
|---|---|---|---|---|
| 31 | `& $cumcm -I src\s22_f1_candidates.py --job c2` | `outputs/final/f1_parts/c2_*` | 约 30 s | 否 |
| 32 | `& $cumcm -I src\s22_f1_candidates.py --job c3 --fold 0`，折 0–4 共 5 条命令 | `f1_parts/c3_f*` | 每条约 5.5 min | 否 |
| 33 | `& $cumcm -I src\s22_f1_candidates.py --job decide` | `f1_candidates_folds`、`f1_candidates_summary`、`f1_decision`、`f1_ensemble_weights` | <5 s | 否 |
| 34 | `& $base -I src\s23_f2_train.py --job lr_base`，再 `& $cumcm -I src\s23_f2_train.py --job lr` | `models/lr_final.joblib`、`f2_lr_checks` | 约 1 min | 否 |
| 35 | `& $cumcm -I src\s23_f2_train.py --job std --seed 42`；同样 `--job robust`，种子 42 / 43 / 44 共 6 条命令 | `outputs/final/models/{std,robust}_s{seed}/` | 每条约 3 min | 否 |
| 36 | `& $cumcm -I src\s24_final_confirm.py`（**只运行一次**；结果文件已存在时拒绝运行） | `f3_confirm`、`f3_predictions`、`f3_checks` | 约 1 min | **是**（标签 `final_confirm`） |
| 37 | `& $cumcm -I deliver\build_examples.py` | `deliver/examples.json`、`f4_examples` | 约 15 s | 否 |
| 38 | `& $cumcm -I deliver\tests\test_deliver.py` | `deliver/tests/test_report.csv`、`f4_test_report` | 约 1 min | 否 |
| 39 | `& $base -I src\s25_f_key_numbers.py` | `f_key_numbers` | <5 s | 否 |

`test_access.log` 在 P15 之后应为 13 条。

## 3c. 识别模型优化（优化阶段；表格在 `outputs/opt/`，模型在 `outputs/opt/models/`，图 fig19–fig22）

预注册计划：`outputs/opt/opt_plan.md`（SHA256 见 `outputs/logs/opt_plan.sha256`，写于任何优化阶段训练之前）。中间结果与文本缓存在 `outputs/o_parts/`。

| 顺序 | 命令 | 输出 | 耗时 | 读测试集 |
|---|---|---|---|---|
| 40 | `& $cumcm -I src\s26_opt.py --job cache`（再 `--job selfcheck`，可选） | `o_parts/cache_*.csv`、`o1_checks`（`o_selfcheck`） | 约 1 min | 否 |
| 41 | `& $cumcm -I src\s26_opt.py --job cv --model P3 --fold 0`；`--model P3 / P5 / P6` × 折 0–4 共 15 条命令 | `o_parts/distil_*` | 每条约 2.7 min | 否 |
| 42 | `& $cumcm -I src\s26_opt.py --job o1` | `o1_folds`、`o1_summary`、`o1_oof`、`o1_decision`、fig19 | <30 s | 否 |
| 43 | 下载并校验 `bert-base-uncased`（revision `86b5e093…`，见 `opt_plan.md` 第 2 节），然后 `& $cumcm -I src\s26_opt.py --job cv --model <O1 选中方案的模型> --fold 0 --backbone bertbase`，折 0–4 共 5 条命令 | `o_parts/bertbase_*`、`o_parts/o2_batch.json` | 每条约 5–6 min | 否 |
| 44 | `& $cumcm -I src\s26b_opt_post.py --job o2` | `o2_folds`、`o2_summary`、`o2_decision`、`o2_oof` | 约 1 min | 否 |
| 45 | `& $cumcm -I src\s26b_opt_post.py --job o3`，再 `--job o4` | `o3_calibration`、`o3_abstention`、fig20、fig21；`o4_errors_by_group`、`o4_top_errors`、fig22 | 约 1 min | 否 |
| 46 | `& $cumcm -I src\s26b_opt_post.py --job final --seed 42`，种子 42 / 43 / 44 共 3 条命令 | `outputs/opt/models/detector_s{seed}/` | 每条约 3 min（DistilBERT） | 否 |
| 47 | `& $cumcm -I src\s27_opt_confirm.py`（**只运行一次**；结果文件已存在时拒绝运行；之前用开发集第 0 折彩排） | `o_confirm`、`o_predictions`、`o_checks` | 约 2 min | **是**（标签 `opt_confirm`） |
| 48 | `& $cumcm -I deliver\tests\test_deliver.py` | `deliver/tests/test_report.csv`、`o_test_report` | 约 2 min | 否 |
| 49 | `& $base -I _eval_scripts\freeze_results.py "$PWD" v3`（`verify-v1-data`、`verify-v2-data` 只核对） | `outputs/logs/snapshot_v3.txt` | <30 s | 否 |

`test_access.log` 在 s27 之后应为 14 条。v1 / v2 为里程碑快照，优化继续进行。

## 3d. 跨来源评估与收尾（外部评估阶段；表格在 `outputs/ext/`，图 fig23–fig24；不训练、不读测试集）

预注册计划：`outputs/ext/ext_plan.md`（SHA256 见 `outputs/logs/ext_plan.sha256`，写于第一次运行模型预测之前）。外部数据放在 `external/`（不进快照、不进交付包、不再分发）。

| 顺序 | 命令 | 输出 | 耗时 | 读测试集 |
|---|---|---|---|---|
| 50 | 把 ISOT 的 `True.csv`、`Fake.csv` 放到 `external/isot/`（来源与 SHA256 见 `x1_provenance`；用户提供的原件在 `external/isot_user_original/`，官方压缩包在 `external/isot_official/`），然后 `& $cumcm -I src\s28_ext.py --job prep` | `x1_provenance_local`、`x1_dedup`、`x1_strata`、`x1_sample`、`x1_cues`；`outputs/x_parts/sample_text.csv` | 约 20 s | 否 |
| 51 | `& $cumcm -I src\s28_ext.py --job predict`（核对 `ext_plan.md` 的哈希后才运行） | `outputs/x_parts/x1_predictions.csv` | 约 5 min | 否 |
| 52 | `& $cumcm -I src\s28_ext.py --job assemble` | `x1_results`、`x1_calibration`、`x1_mcnemar`、`x1_by_group`、`x1_interpretation`、fig23、fig24 | <1 min | 否 |
| 52b | `& $cumcm -I src\s28_ext.py --job seeds`（P23 补充：STD、ROBUST 种子 43 / 44） | `x1b_seed_results`、`x1b_seed_mcnemar`、fig25；`outputs/x_parts/x1b_predictions.csv` | 约 3 min | 否 |
| 53 | `& $cumcm -I src\s29_x2_review.py --job collect`；逐条阅读 `outputs/x_parts/x2_reading.txt` 后写 `x2_labels.csv`；再 `--job finalize` | `x2_error_review`、`x2_summary` | 阅读约 30 条 | 否 |
| 54 | `& $base -I _eval_scripts\freeze_results.py "$PWD" v4`（`verify-v3-data` 只核对）；种子补充阶段之后用 `v5`（`verify-v4-data` 只核对） | `outputs/logs/snapshot_v4.txt`、`snapshot_v5.txt` | <30 s | 否 |

## 3e. 任务点 1 规划的补全（规划补全阶段；表格在 `outputs/plan_fill/`，图 fig29–fig31；不读测试集）

预注册计划：`outputs/plan_fill/z_plan.md`（SHA256 见 `outputs/logs/z_plan.sha256`，写于任何规划补全阶段训练之前；脚本运行前都会核对）。`shap` 与 `xgboost` 只装在 CUMCM（安装时加了 CUMCM 现有包的约束，只新增包）。P28 需要 VADER 词典：从 `https://raw.githubusercontent.com/cjhutto/vaderSentiment/master/vaderSentiment/vader_lexicon.txt`（MIT）下载到 `external/vader/vader_lexicon.txt`。

| 顺序 | 命令 | 输出 | 耗时 | 读测试集 |
|---|---|---|---|---|
| 55 | `& $base -I src\s30_plan_fill.py --job z0` | `z0_facts`（读 `news.csv`，只读） | <10 s | 否 |
| 56 | `& $base -I src\s30_plan_fill.py --job z6` | `z6_neardup_pairs`、`z6_summary`、`z6_cv_compare`、`z6_cv_folds`、`z6_test_subsets` | 约 1 min | 否（只读已有测试预测文件，正文只用于算相似度） |
| 57 | `& $base -I src\s30_plan_fill.py --job z3prep` | `z3_clusters`、`z3_assign` | <30 s | 否 |
| 58 | GPU 队列：`powershell -File outputs\plan_fill\run_gpu_queue.ps1 $cumcm`（依次为 `s31_plan_fill_bert.py` 的 `z1train`、`z1ig`（std / detector）、`z3cv`（std / detector × 折 0–4）、`z1shap`） | `outputs/plan_fill/models/`、`z1_parts/`、`z3_parts/`、`z1_shap_ig` | 约 45 min | 否 |
| 59 | `& $cumcm -I src\s31_plan_fill_bert.py --job z1lr`，再 `--job z1test`、`--job z1examples` | `z1_attr_share`、`z1_attr_test`、`z1_examples`、fig29、fig30 | 约 3 min | 否 |
| 60 | `& $base -I src\s30_plan_fill.py --job z3lr`，GPU 队列完成后 `--job z3sum` | `z3_folds`、`z3_summary`、fig31 | 约 2 min | 否 |
| 61 | `& $cumcm -I src\s30_plan_fill.py --job z2` | `z2_folds`、`z2_summary` | 约 1 min | 否 |
| 62 | `& $base -I src\s30_plan_fill.py --job z5`，再 `--job z4` | `z5_summary`、`z5_decisions`、`z4_5x2cv` | 约 2 min | 否 |
| 63 | `& $base -I _eval_scripts\freeze_results.py "$PWD" v7` | `outputs/logs/snapshot_v7.txt` | <30 s | 否 |

`z1_examples.csv` 与 fig30 含新闻原文 token，不进代码仓库（见 `.gitignore`）。

## 3f. 报告构建

需要 pandoc（3.8 以上）与 Microsoft Word（用于样式后处理与导出 PDF），课程模板 `实验报告模板.docx` 放在仓库的上一级目录（或用环境变量 `REPORT_DOC_DIR` 指定文稿目录）：

```powershell
$env:FAKE_NEWS_BASE_PY = $base; powershell -File report_build\build_all.ps1
```

加 `-NoCode` 时不生成第 7 章（代码全文），正文中指向第 7 章的引用改为指向代码仓库。生成的 `报告正文.md`、`报告初稿.docx` 写到文稿目录，PDF 与逐页 PNG 写到 `report_build/`。

## 3g. P22（原 X2）高置信错误的人工抽查（Tianle Lee 填表 → 交给 yx Lee → 导入）

报告第 3.8 节与附录 F 的 30 篇高置信错误类别目前是模型辅助标注（证据等级 D）。人工抽查流程：

| 步骤 | 谁 | 做什么 |
|---|---|---|
| 1 | yx Lee | `& $base -I report_build\make_x2_sheet.py` 生成文稿目录下的 `X2_抽查表.xlsx`（已存在时拒绝覆盖，确需重建加 `--force`）。该文件含新闻正文片段，不进仓库 |
| 2 | Tianle Lee | 先读工作表"说明"（类别定义、填写方法、示例），再在工作表"抽查"中填写黄色的四列：抽查类别（A/B/C/D）、是否同意（是/否）、备注、A 类证据（原报道链接或出处，判为转载时填写）；约 60 分钟。不要改其他列、不要增删行或排序 |
| 3 | Tianle Lee → yx Lee | 保存（文件名不变）后交给 yx Lee，放回文稿目录 |
| 4 | yx Lee | 先检查：`& $base -I report_build\import_x2_review.py --check-only`。未通过时会逐行列出未填或矛盾之处（如选了"是"但两种类别不同），退回修改 |
| 5 | yx Lee | 导入：`& $base -I report_build\import_x2_review.py`。脚本写 `outputs/ext/x2_human_review.csv`、`x2_human_summary.csv`（一致率与 Cohen's κ），在 `RESULTS.md` 第 12.5 节末尾写入人工抽查结果，运行数字核对，并调用 `report_build\build_all.ps1` 重新生成报告：附录 F 的"人工抽查"列填入人工类别（与模型不同时标 *），第 3.8 节、表 13、第 4.2 节与附表 A1 第 33 条改用人工类别统计，证据等级由 D 改为 C |
| 6 | yx Lee | 逐页检查新的 PDF；如需重新导入（例如抽查人改了几行），直接再运行第 5 步，结果会被覆盖 |

导入需要 pandoc 与 Word（同第 3f 节）；只想写结果、不重建报告时加 `--no-build`。

## 3h. 独立审计后的回应分析（P30–P34；表格在 `outputs/audit/`；不读测试集）

登记计划：`outputs/audit/audit_plan.md`（SHA256 见 `outputs/logs/audit_plan.sha256`，写于任何 P30–P34 计算之前；`s32_audit.py` 每个任务运行前核对）。中间结果写 `outputs/audit_parts/`（不进仓库）。

| 步骤 | 命令 | 输出 | 耗时 |
|---|---|---|---|
| 70 | `& $base -I src\s32_audit.py --job p30` | `p30_rules_dev`、`p30_summary` | <1 min |
| 71 | `& $base -I src\s32_audit.py --job p31prep` | 每折 MQ_k 缓存、`p31_checks`（闸门 1） | 约 1 min |
| 72 | `& $cumcm -I src\s32_audit.py --job p31cv --model STD --fold k`（k = 0–4），再 `--model MIX` | `audit_parts/p31_*_oof.csv` | 每折约 2.5 min，共约 25 min |
| 73 | `& $base -I src\s32_audit.py --job p31lr`，再 `--job p31sum` | `p31_folds`、`p31_summary`、`p31_checks`（闸门 2） | 约 7 min |
| 74 | `& $base -I src\s32_audit.py --job p32` | `p32_5x2cv`、`p32_knn_agreement` | 约 1 min |
| 75 | `& $base -I src\s32_audit.py --job p34`，再 `--job p33` | `ext/x1_doc_predictions.csv.gz`、`p34_signed_*`、`p33_*` | 约 2 min |
| 76 | `& $base -I src\s32_audit.py --job numbers` | `audit_key_numbers` | <10 s |
| 77 | `& $base -I _eval_scripts\freeze_results.py "$PWD" v9` | `outputs/logs/snapshot_v9.txt` | <10 s |

## 6. 使用交付模型（CUMCM 环境，在 `fake_news` 目录下）

单条预测（输出一行 JSON：标签、P(FAKE)、模式、模型版本）：

```powershell
& $cumcm -I deliver\predict.py --title "Some headline" --text "Some body text."
```

批量预测（CSV 需含 `title`、`text` 列；输出在原列后追加 `label`、`p_fake`、`mode`、`model_version`、`device`；输入已有 `label` 列（例如真值）时，预测列改名为 `pred_label`，原 `label` 列保持不变）：

```powershell
& $cumcm -I deliver\predict.py --mode robust --csv input.csv --out output.csv
```

- `--mode detector`（默认，优化阶段识别模型：输出 FAKE / REAL / UNCERTAIN 与校准后的 P(FAKE)）/ `std`（v2 交付模型，对照用，对引号风格敏感）/ `robust`（v2 稳健模型）/ `lr`（FINAL_LR）；`--device auto|cpu|cuda`。
- PowerShell 5.1 会把命令行里的弯引号（“ ”）当作字符串分隔符；含弯引号的文本请用 `--csv` 传入。
- 模型说明、性能与局限见 `deliver/model_card.md`。

本地演示页面（只监听 127.0.0.1，不引用外部资源）。`deliver/examples.json` 含开发集正文，不在仓库中，需先生成（同时会重写 `outputs/final/f4_examples.csv`，内容由开发集与 std 模型确定）；缺少该文件时 `demo_server.py` 会提示生成命令并退出（`--help` 不受影响）：

```powershell
& $cumcm -I deliver\build_examples.py
& $cumcm -I deliver\demo_server.py --port 8765
```

然后浏览器打开 `http://127.0.0.1:8765/`。页面以 DETECTOR 的结果为主（FAKE / REAL / UNCERTAIN 与校准后的 P(FAKE)），同时显示 STD 作为对照（另附 ROBUST、LR 参考）、LR 贡献最大的 10 个字符 n-gram，可展开查看 DETECTOR 预处理后的文本；下拉框内置 4 个开发集示例，其中"Quote-style demo A / B"是同一篇 FAKE 文章的原文与"只把弯引号换成直引号"的版本：STD 的判断翻转，DETECTOR 不变。

## 4. 核对脚本（`_eval_scripts/`）

| 命令 | 作用 |
|---|---|
| `& $base -I _eval_scripts\fulltext_hash.py "$PWD\src" compare outputs\p_parts\fulltext_hash_before.csv` | 核对 `common.full_text(V0..V4)` 在开发集上的输出与修改 `common.py` 之前逐样本相同；9 个变体用 `... compare outputs\p_parts\fulltext_hash_before_r4.csv "V0,V1,V2,V3,V4,Q,M,MQ,S"` |
| `& $base -I _eval_scripts\check_results_numbers.py "$PWD"` | 核对 `RESULTS.md` 中每个小数都能在 `outputs/` 下的结果表中找到 |
| `& $base -I _eval_scripts\check_old_codes.py` | 列出文档中仍以旧代号出现的实验编号（新旧对照见 `实验编号对照.md`） |
| `& $base -I _eval_scripts\check_ext_doc_preds.py` | 只用公开的外部逐篇预测 `outputs/ext/x1_doc_predictions.csv.gz` 复算 P21、P23 的全部外部结果表并逐项比对 |
| `$env:FAKE_NEWS_TEST_OUT = "<临时目录>"; & $cumcm -I deliver\tests\test_deliver.py` | 交付包回归测试，报告写到临时目录，仓库内的存档报告不变 |

## 5. 测试集访问记录

`outputs/logs/test_access.log` 应为 14 条：s09 1、s10 1、s11（final）1、s12（run）9、s24（`final_confirm`）1、s27（`opt_confirm`）1。事后分析脚本（s13–s23、s25、s26、s26b、核对脚本）都不调用 `load_test()`。

## 7. 课程结束后可以清理的文件（课堂演示结束前全部保留）

大小为外部评估阶段结束时的测量值。删除前请确认不再需要复现对应步骤。

| 路径 | 大小 | 内容 | 删除后的影响 |
|---|---|---|---|
| `outputs/final/models/std_s43/`、`std_s44/` | 各约 128 MB | v2 STD 的种子 43、44 权重 | P15 / 优化阶段的 3 种子均值无法复算；交付与演示不受影响（使用种子 42） |
| `outputs/final/models/robust_s43/`、`robust_s44/` | 各约 128 MB | v2 ROBUST 的种子 43、44 权重 | 同上 |
| `outputs/opt/models/detector_s43/`、`detector_s44/` | 各约 128 MB | detector 的种子 43、44 权重 | 优化阶段与 P21 的 3 种子均值无法复算；交付与演示不受影响 |
| `outputs/o_parts/` | 约 283 MB | 优化阶段的文本缓存与各折中间结果 | `s26_opt.py --job o1`、`s26b_opt_post.py --job o2/o3/o4` 需先重跑 `--job cache` 与各折训练（约 70 min）；`outputs/opt/` 的结果表不受影响 |
| `outputs/p_parts/` | 约 113 MB | 第 8 节事后分析的掩码缓存与哈希基线 | 第 8 节脚本需要重建缓存；**其中 `fulltext_hash_before_r4.csv` 是 9 个变体哈希核对的基线，建议保留** |
| `outputs/x_parts/` | 约 25 MB | 外部评估阶段的外部样本正文、逐条预测、P22 阅读材料与标注 | `s28_ext.py --job assemble` 需先重跑 `prep` 与 `predict`；**`x2_labels.csv` 是 P22 的人工可复核标注，删除后无法复现 `x2_` 表，建议保留** |
| `external/` | 约 265 MB | ISOT 外部数据（`isot/` 评估用副本、`isot_user_original/` 用户提供的原件、`isot_official/` 官方压缩包） | P21 无法复现；按许可本就不应再分发，课程结束后建议删除 |
| `%USERPROFILE%\.cache\huggingface\hub\models--bert-base-uncased` | 约 421 MB | bert-base 预训练权重（只用于 P17） | P17 无法重跑；交付与演示不受影响 |
| `%USERPROFILE%\.cache\huggingface\hub\models--distilbert-base-uncased` | 约 476 MB | DistilBERT 预训练权重（只在训练时需要） | 所有 BERT 训练脚本无法离线重跑；交付与演示不受影响（模型目录内已保存 tokenizer 与权重） |

不要删除：`outputs/tables/`、`outputs/final/`（种子 42 模型与表）、`outputs/opt/`（种子 42 模型与表）、`outputs/ext/`、`outputs/figures/`、`outputs/logs/`、`deliver/`、`src/`、`data/`。