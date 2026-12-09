# 审计回应分析计划（P30–P34）

> 写于 2026-12-09，在 P30–P34 的任何计算之前。SHA-256 记在 `outputs/logs/audit_plan.sha256`，脚本 `src/s32_audit.py` 每个任务运行前核对。
> 性质：**审计回应**。设计是在看过独立审计报告之后定的，审计已经给出部分数字（例如开发集重筛 24 条规则、跨语料近重复 1 对），所以这些分析不算预注册，属于"执行前登记的事后分析"。
> 约束：不调用 `load_test()`，不读测试集的正文、标签或已存测试预测；`test_access.log` 保持 14；不改交付模型、T / δ、`splits.csv`、已有结果表；`common.py`、`config.py` 不改（P31 只在进程内替换规则列表）。输出写 `outputs/audit/`（前缀 `p30_`–`p34_`），中间结果写 `outputs/audit_parts/`（不进仓库）。

## P30 开发集规则重筛（base）

- 规则：与 `_eval_scripts/design_facts_news_v2.py` [1b] 相同。对每篇正文按 `\n` 切行、去首尾空白、去空行，按文档计数；某行在一类中的文档频率 ≥ 0.005，且另一类不超过它的 1/5，即入选。
- (a) 全开发集 4,846 篇；(b) 每个 CV 折 k 只用其余 4 折的标签（供 P31）。
- 与 `config.py` 的 23 条整行（`LINES_V1` 6 条 + `LINES_V2` 17 条）逐条比较：共同、退出（在 config 中、重筛未入选）、进入（重筛入选、不在 config 中）。不重算全样本 6,058 篇的计数。
- 判读：描述性。审计报告 (a) 的结果为 24 条、交集 21 条，若与本次不同，如实记录差异与原因。

## P31 规则来源对开发集 CV 的影响（CUMCM，GPU）

- 问题：O1 的 M / MQ 规则由全部 6,058 篇的标签选出，因此 CV 验证折的标签参与了规则发现（与测试集的情形相同）。若每折只用训练折标签选规则，MQ 上的 CV 结论会变多少？
- 文本：每折用 P30(b) 的规则，替换 `config.LINES_V1` / `LINES_V2` 对应的整行规则（沿用 config 中保留规则的 V1 / V2 归属与顺序，新进入的规则归入 V2 并按开发频率降序追加），其余掩码（媒体名、电头、URL、时间词等）不变；M / MQ 由 `common.masked_df` 构造。记为 MQ_k。
- **自检闸门 1**：用 config 原规则重建列表，构造的 MQ 必须与 `o_parts/cache_MQ__none.csv` 逐篇完全一致，否则停止。
- 模型与配置：与 O1 相同的划分（`splits.csv` 的 cv_fold）、`opt_lib.train_general`、DistilBERT、头 128 + 尾 382、batch 16、种子 42、MIX 的逐 epoch 随机选择 `opt_lib.mix_choice`。
  - STD：在 V0 上训练（O1 中的 STD 复用 P4 的 T3cv 折外预测，未保存折模型，因此重训 5 折）。验证折上预测 V0、MQ_orig、MQ_k。
  - MIX：训练时每个 epoch 随机取 Q(V0) 或 **MQ_k**（训练折部分）。验证折上（推理预处理 Q）预测 V0、MQ_orig、MQ_k。
- **复现闸门 2**：重训 STD 在 V0 上的折外标签与 `p4_bert_oof`（T3cv，V0）一致率 ≥ 0.99，且合并准确率之差的绝对值 ≤ 0.003；不满足则停止判读并报告。
- 主要量（逐折，报告均值、折间 SD、校正 SE = sqrt((1/5 + 0.25)·s²)）：
  1. ΔSTD = acc(STD, MQ_k) − acc(STD, MQ_orig)，同一模型，只换评估规则；
  2. ΔMIX_eval = acc(MIX_k, MQ_k) − acc(MIX_k, MQ_orig)，同一模型；
  3. ΔMIX_total = acc(MIX_k, MQ_k) − acc(MIX_O1, MQ_orig)，MIX_O1 取 `o_parts` 中 O1 的折外预测（含 GPU 非确定性）；
  4. 差距 G_k = acc(MIX_k, MQ_k) − acc(STD, MQ_k)，与 O1 的差距 0.9554 − 0.8889 = 0.0665 比较；
  5. LR（base，FINAL_LR 配置）：原文训练，在 MQ_k 与 MQ_orig 上的准确率之差；在 MQ_k 上训练并验证、与在 MQ_orig 上训练并验证之差。
- 判读规则：|均值| < max(0.002, 2·校正 SE) 写"未检出差异"（不写"无影响"）；否则写方向与大小。结论只适用于开发集 CV 的类比，只有一个种子；不给出测试集上的修正值，也不能恢复内部测试的独立确认。

## P32 5×2cv 配置对齐（base）

- 与 P29（原 Z4）相同的 5 次重复 × 2 折（StratifiedGroupKFold，random_state 42–46）、REF_TFIDF 特征。
- 新增：RandomForest 300 棵（与 E3 相同）、kNN（k = 5）余弦距离（与 E3 相同）。同时重算 P29 的 E3:LR、默认 RF、欧氏 kNN，确认与 `z4_5x2cv` 一致。
- 比较：LR 对 RF300、LR 对 kNN-cos 的 5×2cv t 与联合 F；欧氏与余弦 kNN 的逐篇预测一致率。
- 预期（写在运行前）：REF_TFIDF 默认 L2 归一化，非零向量下 ‖a−b‖² = 2 − 2cos(a, b)，近邻排序相同；uniform 权重下欧氏与余弦 kNN 的预测除并列外一致。若不一致，记录原因。
- 判读：结论是否改变以 0.05 为界，t 与 F 分别报告。

## P33 跨语料近重复（base）

- 课程**开发集** 4,846 篇 × ISOT 抽样 6,000 篇（`outputs/x_parts/sample_text.csv`），正文 V0；REF_TFIDF 在两者合并的正文上拟合（无监督，只用于相似度），余弦 ≥ 0.90 的跨语料对全部列出。
- 只查开发集：外部评估的模型只在开发集上训练，开发集重叠即训练污染；测试集与外部评估无关，也不读取。
- 若有重叠，用已存外部逐篇预测计算剔除这些 `ext_id` 后各模型 × 种子 × 输入的准确率及变化。
- 判读：描述性；单篇对 6,000 篇准确率的影响上限为 1/5,999。

## P34 外部逐篇预测发布与有向校准（base）

- 导出：`outputs/x_parts/x1_predictions.csv` 与 `x1b_predictions.csv` 合并为 `outputs/ext/x1_doc_predictions.csv.gz`，列为 ext_id、model、seed（统一为字符串，LR 记 "-"）、input、y_true、p_raw、p_fake、y_pred、abstain（不含正文）。
- 复算：`_eval_scripts/check_ext_doc_preds.py` 只从该文件重算 `x1_results`、`x1_mcnemar`、`x1_calibration` 中的准确率、计数、ECE、覆盖率与接纳准确率，以及 `x1b_seed_results`、`x1b_seed_mcnemar`；逐项与存档一致（绝对差 < 1e-9，计数相等）即通过。
- 有向校准（每个 model × seed × input）：平均置信度 − 准确率（置信度 = max(p, 1 − p)，全部样本；DETECTOR 另算接纳样本）；平均 P(FAKE) − FAKE 比例；15 箱逐箱有向差 conf − acc（附箱内样本数）。正值表示过度自信。
- 判读：有向差 > 0 且所有 15 箱中样本数 ≥ 30 的箱大多为正，写"系统性偏自信"；否则如实描述。
