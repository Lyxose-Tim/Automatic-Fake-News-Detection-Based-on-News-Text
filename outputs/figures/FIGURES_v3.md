# 图表清单 v3（fig01–fig28 完整索引）

本文件是 X 阶段结束时的完整图表索引。fig01–fig18 的条目逐字复制自 `FIGURES.md`（v1 快照，不改动）；fig19–fig22 来自 O 阶段（`src/s26_opt.py`、`src/s26b_opt_post.py`），fig23–fig25 来自 X / Y 阶段（`src/s28_ext.py`），都只从结果表绘制，不读测试文本。

统一约定：英文标签；误差棒一律为 ±1 SD（5 折 CV 或 3 个种子，图中注明）；模型配色固定为 TF-IDF + LR（FINAL）蓝、LR_matched 紫、DistilBERT T1 红、DistilBERT T3 橙、TextCNN 绿，其他模型灰；类别配色为 FAKE 红、REAL 蓝；V4（去捷径文本）一律用斜线填充。fig19、fig23 的四种输入形式配色固定为 V0 深蓝、Q 浅蓝、M 浅橙、MQ 红。

**D25 配色更新：** 报告用图已改为明亮配色——蓝 #0072BD（原 #4f81bd）、朱红 #D95319（原红 #c0504d）、绿 #77AC30、金黄 #EDB120（原浅橙 #f4b183）、青 #4DBEEE（原浅蓝 #9dc3e6）、紫 #7E2F8E；上文的"红 / 橙 / 浅蓝"分别对应朱红 / 金黄 / 青，含义不变。fig03–fig05 中原来的灰色（非选中项、训练折曲线）改为青或朱红，fig29、fig31 中的灰色改为紫或蓝。换色最初由 `recolor_figs.py` 完成（D25），现由 `redraw_zh_figs.py` 重画（D26）；fig26–fig28 改为 draw.io 绘制，源文件在 `report_build/drawio/`。

**D26 中文版：** 报告用图的文字已改为中文，图内的解释性总标题与注释已去掉（由报告图题说明），本索引中的英文描述对应原英文版；重画脚本为 `_eval_scripts/redraw_zh_figs.py`（取代 `recolor_figs.py`）。fig04 改为一行五个子图，fig29、fig31 的子图标题只保留 (a) / (b) 与检验结果。fig26–fig28 的 draw.io 源文件同步改为中文，fig27 去掉了备注框。

| 文件 | 中文图注（可直接用于报告） | 数据来源表 | 建议位置 |
|---|---|---|---|| fig01_label_counts.png | 图：清洗前后两类样本数量。删除 36 条空正文（全部为 FAKE）和 241 条重复正文后，剩余 6058 条，两类基本均衡。 | `eda_label_counts` | 附录 |
| fig02_length_hist.png | 图：清洗后两类正文长度分布（对数横轴）。FAKE 正文整体更短，且有一批不足 100 词的短文本。 | `eda_length_by_label`（原始数据：`data/news_clean.csv`） | 附录 |
| fig03_model_comparison.png | 图：六种分类器在 REF 词级 TF-IDF 特征上的 5 折分组 CV 准确率（各取最优超参数，误差棒为 ±1 SD）。三种线性模型在 0.936–0.940 之间，差异小于折间波动。 | `e3_best` | 正文 |
| fig04_feature_ablation.png | 图：特征消融（LR，C=100）。蓝色为按配对比较"简单优先"规则选中的取值，误差棒为 ±1 SD。 | `e4_summary`、`f_best.json` | 正文 |
| fig05_validation_curve.png | 图：正则化路径。左：L2 逻辑回归训练与验证准确率随 C 的变化，虚线为选定的 C=10；右：L1 逻辑回归验证准确率与非零系数个数。误差棒为 ±1 SD。 | `e5_path_summary` | 正文 |
| fig06_learning_curve.png | 图：最终配置的学习曲线（误差棒为 ±1 SD）。训练数据增加到 100% 时验证准确率仍在上升。 | `e5_learning_curve` | 附录 |
| fig07_shortcut_ablation.png | 图：捷径消融（最终配置，5 折 CV，误差棒为 ±1 SD）。实心为同变体训练与验证，斜线为原文训练、去捷径文本验证，浅色为只保留正文前 N 词。 | `e6_summary` | 正文 |
| fig08_confusion_roc.png | 图：测试集结果。左：最终模型的混淆矩阵（n = 1212）；右：主要候选模型的 ROC 曲线及 AUC。 | `final_test`、`final_test_predictions` | 正文 |
| fig09_top_coefficients.png | 图：最终模型权重最大的 30 个 FAKE 方向和 30 个 REAL 方向字符 n-gram（␣ 表示空格）。FAKE 方向以年份、月份和标点前空格为主，REAL 方向以直引号紧跟标点为主。 | `e8_top_coefs` | 正文 |
| fig10_accuracy_by_length.png | 图：按正文长度分桶的折外准确率。不足 100 词的短文本准确率明显偏低（0.860）。 | `e6_length_buckets` | 附录 |
| fig11_textcnn_curve.png | 图：TextCNN 在 8 个 epoch 预算内的 5 折 CV 曲线（细线为各折，误差棒为 ±1 SD，灰线为训练损失）。曲线在上限处仍在上升，训练 60 个 epoch 的结果见 fig15。 | `e9_cv_epochs`、`e9_summary` | 附录 |
| fig12_bert_vs_lr.png | 图：测试集准确率对比（n = 1212）。DistilBERT 的误差棒为 3 个种子的 ±1 SD；斜线为原文训练、去捷径文本测试，交叉线为去捷径文本训练与测试。 | `final_test`、`final_test_textcnn`、`e10_summary` | 正文 |
| fig13_transfer_decomposition.png | 图：原文训练模型在去捷径文本上准确率下降的 Shapley 分解（5 折 CV，事后分析）。内容线索与引号风格各占一部分，掩码制造的空格伪影对 LR 略有帮助、对 BERT 为 0。误差棒为 ±1 SD。 | `p8_shapley_summary`、`p9_shapley` | 正文 |
| fig13_additive_old.png | （已被 fig13 取代，不使用）第二轮事后分析中的单步加法分解。 | `p3_decomp_summary`、`p4_bert_decomp` | 不使用 |
| fig14_p1_interaction_heatmap.png | 图：字符 n-gram 词表大小与正则化参数 C 的交互（5 折 CV 准确率，事后分析）。只在 C=100 时扩大词表才有提升，逐因素选择得到的 F_best（左上）不是组合最优。 | `p1_interaction_summary` | 正文 |
| fig15_textcnn_60_epochs.png | 图：TextCNN 训练到 60 个 epoch 的 5 折 CV 曲线（阴影为 ±1 SD，事后分析）。约第 32 个 epoch 走平，最优 E* = 38，与 LR（虚线）无显著差异。 | `p12_summary`、`p12_textcnn_epochs` | 正文 |
| fig16_bert_truncation_cv.png | 图：DistilBERT 截断方式的 5 折 CV 对照（事后分析，误差棒为 ±1 SD）。无论是否去掉捷径（斜线为 V4），头 128 + 尾 382 都高于只取开头 510。 | `p4_bert_cv_summary`、`e6_summary` | 正文 |
| fig17_feature_classes.png | 图：最终模型前 100 个特征按"内容线索 / 引号 / 空格 / 其他"的归类（事后分析）。内容线索主要指向 FAKE，引号类主要指向 REAL。 | `p13_class_counts`、`p13_feature_classes` | 正文 |
| fig18_reliance_vs_necessity.png | 图："用了线索"与"离不开线索"对比（5 折 CV，事后分析，误差棒为 ±1 SD）。实心为原文训练、去捷径文本验证的下降，斜线为在去捷径文本上重新训练后的下降。 | `p10_reliance_vs_necessity` | 正文 |
| fig19_o1_stress_test.png | 图：P16（原 O1）抗捷径训练的压力测试（开发集 5 折 CV，误差棒为 ±1 SD）。每个方案在原文 V0、只统一引号 Q、去捷径 M、去捷径并统一引号 MQ 四种输入上的准确率。STD 换引号或去捷径后明显下降；混合训练 MIX 在原文上与 STD 相当，在 MQ 上与只用去捷径文本训练的方案相当，被预注册规则选中。 | `o1_summary`、`o1_decision`（`outputs/opt/`） | 正文 |
| fig20_reliability.png | 图：detector（MIX 方案）折外预测的可靠性图（V0 输入，15 个置信度分箱，点旁数字为样本数）。左：校准前，ECE 0.0178；右：交叉拟合温度缩放后，ECE 0.0060。 | `o3_calibration` | 正文 |
| fig21_risk_coverage.png | 图：覆盖率–准确率曲线（交付温度 T = 1.445）。横轴为不拒判样本的比例，纵轴为不拒判部分的准确率；红点为交付的 δ = 0.465（覆盖率 0.943，准确率 0.9910），虚线为目标 0.99。 | `o3_abstention` | 正文 |
| fig22_error_breakdown.png | 图：detector 折外错误按篇幅、真实类别、是否命中掩码规则、是否含弯引号分组的错误率（V0 输入；柱上数字为错误数 / 样本数，虚线为整体错误率 0.0250）。不足 100 词的短文与未命中任何掩码规则的文档错误率最高。 | `o4_errors_by_group` | 附录 |
| fig23_external_stress.png | 图：跨来源评估（ISOT 外部数据，每类 3000 条，只评估、不训练）。四个模型在四种输入形式上的准确率；detector 为 3 个种子均值（误差棒为 ±1 SD），其余为种子 42。ISOT 的 REAL 中 99% 含 "(Reuters)"，V0 成绩可能受来源捷径影响，结论以 MQ 为准：种子 42 的预注册比较中 detector 显著优于 STD；种子层面二者有重叠（见 fig25）。 | `x1_results`、`x1_mcnemar`、`x1_cues`（`outputs/ext/`） | 正文 |
| fig24_external_by_group.png | 图：外部数据 MQ 输入上按年份（左）和 ISOT subject（右，subject 与类别一一对应，标注了所属类别）分组的准确率（种子 42）。四个模型都在路透社国际新闻（worldnews，REAL）上最弱，FINAL_LR 只判对 0.3361。 | `x1_by_group` | 正文或附录 |
| fig25_external_seeds.png | 图：外部数据上的种子层面补充（补充分析，事后、描述性）。四种输入形式下，DETECTOR、STD、ROBUST 各 3 个种子（42 / 43 / 44）的准确率（点）与均值（黑横线），虚线为 FINAL_LR。MQ 上 detector 均值 0.8934、STD 0.8899，二者有重叠；STD 种子 42 是偏低的离群值。 | `x1b_seed_results`、`x1b_seed_mcnemar` | 正文（紧跟 fig23） |
| fig26_research_framework.png | 图：研究框架。三个阶段（防泄漏基线、审计、抗捷径识别模型）共七个步骤，箭头旁为触发下一步的关键发现（报告图 1；draw.io，源文件 `report_build/drawio/`）。 | 示意图（数字取自 RESULTS） | 正文 |
| fig27_data_evaluation_flow.png | 图：数据处理与评估流程。清洗、分组、开发集 / 测试集划分；所有选择只用开发集 CV，测试集只在预注册清单下使用（报告图 2；draw.io）。 | 示意图 | 正文 |
| fig28_detector_pipeline.png | 图：detector 的训练（逐样本混合原文与去捷径文本）与推理（统一引号、头尾截断、温度校准、拒判）流程，虚线为交付的种子 42 权重（报告图 3；draw.io）。 | 示意图 | 正文 |
| fig29_attr_share.png | 图：逐词归因中捷径 token 的占比（补充分析，P25；开发集第 0 折 972 篇，原文输入）。(a) 每篇文档的占比：LR 基线为线性 SHAP（特征级，参考），STD 与 detector 为积分梯度；(b) STD 与 detector 的逐篇配对，对角线下方为 detector 更低。配对 Wilcoxon p = 0.21，不满足"detector 更少依赖捷径"的预设条件。 | `z1_attr_share`、`z1_attr_test`（`outputs/plan_fill/`） | 附录 |
| fig30_attr_heatmaps.png | 图：交付 detector 在 6 个开发集示例上的积分梯度热力图（红色指向 FAKE，蓝色指向 REAL，黑框为捷径 token；每例显示归因最大处附近的 60 个 token）。引号示例 A / B 的归因完全相同。示例为训练数据，只用于展示模型行为。含新闻原文片段，不进代码仓库。 | `z1_examples` | 附录 |
| fig31_topic_split.png | 图：按主题聚类划分的 CV（补充分析，P26）。(a) 各模型在原分组 CV 与主题划分下的准确率；(b) 每个主题簇作为验证集时的准确率（F 为该簇的 FAKE 占比）。 | `z3_folds`、`z3_summary`、`z3_clusters` | 附录 |
