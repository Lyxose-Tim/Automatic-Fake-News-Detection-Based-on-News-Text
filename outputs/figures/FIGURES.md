# 图表清单（结果冻结版）

统一约定：英文标签；误差棒一律为 ±1 SD（5 折 CV 或 3 个种子，图中注明）；模型配色固定为 TF-IDF + LR（FINAL）蓝、LR_matched 紫、DistilBERT T1 红、DistilBERT T3 橙、TextCNN 绿，其他模型灰；类别配色为 FAKE 红、REAL 蓝；V4（去捷径文本）一律用斜线填充。fig01、fig03–fig12 已在质检后由 `src/s21_figure_qc.py` 从结果表重绘（不读测试文本、不改任何表）；fig13、fig14、fig16–fig18 由 `src/s18_posthoc3.py` 生成，fig15 由 `src/s20_textcnn_converge.py` 生成。

| 文件 | 中文图注（可直接用于报告） | 数据来源表 | 建议位置 |
|---|---|---|---|
| fig01_label_counts.png | 图：清洗前后两类样本数量。删除 36 条空正文（全部为 FAKE）和 241 条重复正文后，剩余 6058 条，两类基本均衡。 | `eda_label_counts` | 附录 |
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
