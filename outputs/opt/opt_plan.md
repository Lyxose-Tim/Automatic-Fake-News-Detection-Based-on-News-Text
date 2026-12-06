# O 阶段预注册计划：识别模型优化（O1–O4 + 最终评估）

写于任何 O 阶段训练之前。写完后计算 SHA256 记入 `outputs/logs/opt_plan.sha256`，之后不修改。执行中如有与本计划不同之处，只记在 RESULTS.md 的 D16。

## 0. 共同约定

- 数据：开发集 4846 条，5 折分组 CV 的折号取自 `splits.csv`（`cv_fold`）。O1–O4 的所有脚本都不调用 `load_test()`。
- 模型与训练：CUMCM 环境；DistilBERT（`distilbert-base-uncased`）；拼接方式与分词同 `s15.encode_any`，截断取头 128 + 尾 382 token；超参数同 E10（AdamW，lr 2e-5，weight decay 0.01，3 个 epoch，10% warmup，有效 batch 16，fp16 autocast + GradScaler，梯度裁剪 1.0）；CV 种子 42。批次顺序由 `torch.Generator(seed)` 决定，与 `s12.train` 相同。
- 输入形式（压力测试）：每条验证样本以 4 种形式输入，`V0`（原文）、`Q`（只统一引号）、`M`（V1–V3 掩码，不统一引号，不留空格伪影）、`MQ`（M 再统一引号），由 `common.masked_df(df, 形式)` 生成。
- 推理预处理：作用在输入字符串上、分词之前，`common.masked_df(输入, 预处理)`，预处理为"无"、`Q` 或 `V4`。
- 胜出条件：5 折配对差 d_k = acc(B) − acc(A)，d̄ = 均值，校正 SE = sqrt((1/5 + 0.25) · s_d²)（Nadeau–Bengio，n_val/n_train 取 0.25）。B 胜出 A 当且仅当 d̄ ≥ 0.002 且 d̄ > 2 · 校正 SE。
- 汇总统计：每个方案 × 输入形式报告 5 折 accuracy 的均值、SD、SE = SD/√5、校正 SE = sqrt((1/5 + 0.25) · SD²)，以及 macro-F1、ROC-AUC 的均值。
- logit：新训练的模型保存 z = logit(FAKE) − logit(REAL)，P(FAKE) = sigmoid(z)，判为 FAKE 当 P(FAKE) > 0.5。

## 1. O1 抗捷径训练

| 代号 | 训练文本 | 推理预处理 | 模型来源 |
|---|---|---|---|
| P1 STD | V0 | 无 | 复用 P4 的 T3cv 折外预测（`p4_bert_oof`） |
| P2 STD-Q | V0 | Q | 复用 T3cv |
| P3 ROB-mask | V4 | V4 | 新训练 |
| P4 ROB-Q | V4 | Q | 用 P3 的模型 |
| P5 QN | Q(V0) | Q | 新训练 |
| P6 MIX | 每个 epoch e、每条训练样本 i，以 0.5 的概率取 Q(V0) 或 MQ | Q | 新训练 |
| P7 MIX-mask | 同 P6 | V4 | 用 P6 的模型 |

- P6 的随机数：`u = np.random.default_rng([seed, e]).random(n_train)`，u < 0.5 取 Q(V0)，否则取 MQ；与批次顺序的随机数相互独立，因此批次顺序与其他方案相同。
- 复用 T3cv 的映射：P1 的 4 种输入直接对应 T3cv 在 V0 / Q / M / MQ 上的预测。P2 的输入经过 Q 预处理后为 Q(V0)、Q(Q)、Q(M)、Q(MQ)；先逐条核对 Q(Q) = Q、Q(M) = MQ、Q(MQ) = MQ（字符串完全相同），并核对 `p_parts` 的掩码缓存与 `common.masked_df` 的输出逐条相同，然后复用 T3cv 在 Q、Q、MQ、MQ 上的预测。任何一项核对不通过，就重新训练 T3cv（同配置、seed 42）并记入 D16。
- P3 与 P4 的 T4cv 配置相同。由于 P4 没有保存各折模型，P3 重新训练；P3 在 V4 预处理后的 V0 输入（即 V4 文本）上的预测与 T4cv 折外预测的一致率作为复现核对报告，不设阈值。
- 每个方案报告：4 种输入上的 accuracy（均值 ± SD、SE、校正 SE）；V0 与 Q 输入之间的标签翻转率（全部 4846 条折外预测合并计算）；4 种输入中最低的平均 accuracy。保存全部折外预测（含 z）。

**选择规则：**
1. 硬约束：V0 ↔ Q 标签翻转率 ≤ 1%，不满足的方案淘汰。
2. 主指标：MQ 输入上的平均 accuracy。主指标最高的方案为 best；凡是 best 对它不满足胜出条件的方案（含 best 自己），构成候选集 S。
3. 在 S 中取 V0 输入平均 accuracy 最高的方案 c（并列时取更简单的）。按简单程度从最简单的开始，依次检查 S 中比 c 简单的方案 s：第一个满足"c 在 V0 上对 s 不满足胜出条件"的 s 被选中；如果都不满足，选 c。简单程度：P1 < P2 < P5 < P3 < P4 < P6 < P7（P1 只有通过硬约束时才参与）。

产出：`outputs/opt/o1_folds.csv`、`o1_summary.csv`、`o1_oof.csv`、`o1_decision.csv`；`outputs/figures/fig19_o1_stress_test.png`（各方案在 4 种输入上的 accuracy，分组柱状图，误差棒为 5 折 SD）。

## 2. O2 骨干网络对比（O1 选出方案后进行）

- 下载 `bert-base-uncased`，revision `86b5e0934494bd15c9632b12f734a8a67f723594`。`model.safetensors` 按 HF 官方 LFS SHA256 `68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3` 校验；`config.json`、`vocab.txt`、`tokenizer.json`、`tokenizer_config.json` 按 HF API 给出的 git blob SHA1 校验。校验不通过即停止。
- 分词一致性：bert-base 的 `vocab.txt` 必须与 DistilBERT 的逐字节相同，且 50 条开发集样本按本方案编码后的 token id 完全相同；否则停止 O2 并记录。
- 用 O1 选出的方案（若选中 P4 / P7，则训练 P3 / P6 的模型，用选中方案的推理预处理），把骨干换成 bert-base，跑同样的 5 折 CV（seed 42，其余超参数相同）。先试 batch 16；第 0 折出现 CUDA 显存不足时，全部 5 折改为 batch 8 × 梯度累积 2（有效 batch 仍为 16）并记录；仍然不足则跳过 O2、保留 DistilBERT，记入 D16。
- 采纳规则：bert-base 在 MQ 输入上对 DistilBERT 满足胜出条件，并且 DistilBERT 在 V0 输入上对 bert-base 不满足胜出条件，才改用 bert-base；否则保留 DistilBERT。
- 同时报告两种骨干的 V0 ↔ Q 翻转率、单条推理耗时（CPU / GPU，5 次中位数，与 F4 相同的样本）和 fp16 权重文件大小。

产出：`o2_folds.csv`、`o2_summary.csv`、`o2_decision.csv`。

## 3. O3 校准与拒判（最终方案的折外预测，只计算，不训练）

- 对象：最终方案（O1 + O2 的决定）在 V0 输入上的折外 z（已经过该方案的推理预处理）。同时用同一个温度报告 MQ 输入上的校准结果，作为补充。
- Temperature scaling：P(FAKE) = sigmoid(z / T)，T 在 [0.05, 20] 内按 NLL 最小拟合（有界一维优化）。交叉拟合：评估第 k 折时，T 用其余 4 折的折外 z 拟合；交付的 T 用全部 5 折折外 z 拟合。
- 校准指标：ECE（置信度 = max(p, 1 − p)，[0, 1] 等宽 15 个分箱，Σ n_b/N · |acc_b − conf_b|）与 Brier 分数（mean (p − y)²），报告校准前后。
- 拒判：校准后 P(FAKE) ∈ [0.5 − δ, 0.5 + δ] 时输出 UNCERTAIN。δ 网格 0, 0.005, …, 0.495。目标：不拒判部分的 accuracy ≥ 0.99，取达到目标的最小 δ。交叉拟合：第 k 折的 δ 在其余 4 折上（用其余 4 折拟合的 T）选出，再用于第 k 折；报告 5 折合并的覆盖率与不拒判部分的 accuracy。交付的 δ 用全部折外预测与交付的 T 选出。不拒判已达到 0.99 时 δ = 0 并记录；网格内达不到目标时，取覆盖率 ≥ 0.80 的 δ 中不拒判 accuracy 最高的一个，并记录。
- 覆盖率–准确率曲线：交付 T 下，δ 网格上每个点的（覆盖率，不拒判 accuracy）。

产出：`o3_calibration.csv`、`o3_abstention.csv`；`fig20_reliability.png`（校准前后的可靠性图）、`fig21_risk_coverage.png`。

## 4. O4 错误分析（最终方案的折外预测，只计算）

- 对象：V0 输入上的错分样本（判定阈值 0.5；温度 T > 0 不改变标签）。
- 分组维度：篇幅（`n_tok`，分桶 [0, 100)、[100, 300)、[300, 1000)、[1000, ∞)，与 E6 相同）；真实类别；是否命中任一 V1–V3 掩码规则（标题或正文的 `common.mask_tracked` 有任何替换字符）；是否含弯引号（标题或正文含 `config.QUOTE_MAP` 的任一键）。每组报告样本数、错误数、错误率、占全部错误的比例。
- 置信度最高的 20 条错误：按校准后置信度 max(p, 1 − p) 降序；列出 row_id、真实标签、P(FAKE)、标题、正文前 200 字符（只取开发集）。

产出：`o4_errors_by_group.csv`、`o4_top_errors.csv`；`fig22_error_breakdown.png`。

## 5. 最终训练与评估

- 最终方案（O1 + O2 的决定）在整个开发集上训练，种子 42 / 43 / 44，保存到 `outputs/opt/models/detector_s{seed}/`（fp16 safetensors + tokenizer + `meta.json`，记录方案、骨干、T、δ、本计划的 SHA256）。T 与 δ 用 O3 的交付值，3 个种子共用。交付用种子 42。
- `src/s27_opt_confirm.py` 是本阶段唯一读测试集的脚本：结果文件 `outputs/opt/o_confirm.csv` 已存在时拒绝运行；只调用一次 `load_test(tag="opt_confirm")`（运行后 `test_access.log` 为 14 条）。正式运行前用开发集第 0 折代替测试集彩排一次（输出写到临时目录，不写日志）。
- 评估清单：

| 模型 | 测试输入 |
|---|---|
| 最终方案（detector）× 3 个种子 | V0、Q、M、MQ（经过方案自己的推理预处理） |
| v2 的 STD × 3 个种子 | Q、M |
| v2 的 ROBUST × 3 个种子 | Q、M（ROBUST 的推理预处理为 V4） |

- 报告：accuracy、macro-F1、ROC-AUC、bootstrap 95% CI（1000 次，seed 42）、3 个种子的均值 ± SD、V0 ↔ Q 翻转率（STD、ROBUST 的 V0 预测取 F3 的 `f3_predictions`）。detector 另外报告测试集上校准后的 ECE 与 Brier、拒判覆盖率和不拒判部分的 accuracy（交付的 T 与 δ）。
- McNemar（种子 42）：detector（V0 输入）对 FINAL_LR（`final_test_predictions`）、对 v2 STD 种子 42（V0，`f3_predictions`）；补充：detector（M 输入）对 v2 STD、v2 ROBUST 种子 42（M 输入）。
- 测试集结果不改变 O1–O3 的任何选择，也不改变交付的 T 与 δ。

产出：`outputs/opt/o_confirm.csv`、`o_predictions.csv`（以及核对表 `o_checks.csv`）。

## 6. 交付更新

`deliver/predict.py` 新增 `--mode detector`（设为默认）：最终方案 + 温度校准 + 拒判，输出 FAKE / REAL / UNCERTAIN 与校准后的 P(FAKE)；std、robust、lr 保留。演示页面以 detector 为主，同时显示 STD 作为对照，保留引号示例 A / B。测试新增 detector 模式与引号不变性（20 条开发集样本换引号后 detector 标签必须一致）。
