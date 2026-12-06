# 最终模型与交付：预注册计划（F0）

写于任何 F1 / F2 训练开始之前。本文件的 SHA256 记在 `outputs/logs/final_plan.sha256`，此后不再修改；确需偏离时写入 `RESULTS.md` 偏离记录 D15。

**声明：交付模型由 F1（只用开发集 5 折分组 CV）决定；F3 的测试集结果不改变交付。**

定位：FINAL_LR 是预注册的经典主线模型（测试 0.942），用于分析与解释；交付模型由本计划的 F1 选出。交付 BERT 类模型的想法是在看过 E10 测试结果之后提出的，但 F1 的选择只依据开发集 CV（P4：T3cv 0.975 > T1cv 0.970 > LR 0.940；去捷径后 T4cv 0.957 > LR 0.923）。

## 共同约定

- 数据：`data/splits.csv` 的开发集 4846 条、`cv_fold` 0–4（与全部前序实验相同）；种子 42。
- DistilBERT 超参数同 E10：`distilbert-base-uncased`、AdamW lr 2e-5、weight_decay 0.01、前 10% 步数线性 warmup 后线性衰减、3 个 epoch、batch 16、fp16 autocast + GradScaler、梯度裁剪 1.0；训练函数直接复用 `s12_bert.train`。
- SE = s_d/√5；校正 SE = sqrt((1/5 + r)·s_d²)，r = 各折 n_val/n_train 的均值（0.25）。
- 新结果写在 `outputs/final/`（表格前缀 `f_`），不写 `outputs/tables/`，不改 v1 冻结文件。
- 只有 F3 的 `src/s24_final_confirm.py` 可以调用 `load_test()`，只运行一次（日志标签 `final_confirm`）。

## F1 候选模型（CUMCM，只用开发集 5 折分组 CV）

| 候选 | 定义 | 简单程度 |
|---|---|---|
| C1 | T3：V0 文本 `title + ". " + text`，头 128 + 尾 382 token。直接复用 P4 中 T3cv 的逐折结果（`p4_bert_cv_folds`，eval_text = V0）与折外预测（`p4_bert_oof`） | 1 |
| C2 | p = w·p_BERT + (1 − w)·p_LR。p_BERT = C1 的折外 P(FAKE)（`p4_bert_oof` 的 y_score，已是 softmax 概率）；p_LR = sigmoid(FINAL_LR 决策值)，取自 `e6_oof_v0`。先核对：(a) `e6_oof_v0` 对应 FINAL 配置（第 0 折重训的决策值与之相同，最大差 < 1e-6）；(b) sigmoid(决策值) 与 `predict_proba` 一致（最大差 < 1e-9）。w ∈ {0, 0.05, …, 1}。交叉拟合：评估第 k 折时，w 用其余 4 折的折外预测按 log loss 最小选出（并列取较小的 w）；交付用的 w 用全部 5 折折外预测按同一规则选出。阈值 0.5 | 2 |
| C3 | 全文分块 BERT：`common.full_text(V0, sep=". ")` 分词后（不加特殊符号）按顺序切成不重叠的 510 token 块，每篇最多 4 块（第 1 块为 token 0–509，依此类推），每块加 `[CLS]`/`[SEP]`。训练：每块作为一个样本，标签为所属文档标签，用 `s12_bert.train` 训练 3 个 epoch（有效 batch 16 个块）；预测：一篇文档所有块的 logit 取均值后 softmax，阈值 0.5 | 3 |

**选择规则：** 以 C1 为当前选择；C2、C3 分别与 C1 做逐折 accuracy 配对比较（d = 候选 − C1），只有满足 d̄ ≥ 0.002 且 d̄ > 2·校正 SE 才算胜出；两者都胜出时选 CV 均值更高的；都不胜出则选 C1。

产出：`f1_candidates_folds.csv`、`f1_candidates_summary.csv`、`f1_decision.csv`、`f1_ensemble_weights.csv`。

## F2 训练交付模型（整个开发集，不读测试集）

| 模型 | 配方 | 种子 | 保存 |
|---|---|---|---|
| STD | F1 选出的候选（若为 C2：BERT 部分按 C1 训练，LR 部分用下面的 LR，w 用最终值） | 42 / 43 / 44 | `outputs/final/models/std_s{seed}/`，fp16 safetensors + tokenizer |
| ROBUST | T4：V4 文本，头 128 + 尾 382 token，超参数同 E10 | 42 / 43 / 44 | `outputs/final/models/robust_s{seed}/` |
| LR | FINAL_LR 配方（F_best 向量化器 + L2 LR，C = 10），在 CUMCM 环境训练，joblib 保存 | — | `outputs/final/models/lr_final.joblib` |

LR 核对：与 base 环境训练的同配方模型在开发集上的决策值最大差 < 1e-6；`e8_top_coefs` 的 60 个特征与系数一致（差 < 1e-6）。
交付使用种子 42；种子 43、44 只用于 F3 估计方差，F3 完成后可删除（删除记录写入 D15）。

## F3 确认评估（唯一一次读测试集）

`src/s24_final_confirm.py` 一次运行，结果文件已存在时拒绝运行；正式运行前用开发集第 0 折代替测试集彩排（输出写临时目录、不读测试集）。

| 模型 | 测试文本 | 用途 |
|---|---|---|
| STD × 3 种子 | V0 | 交付模型的主要性能 |
| STD × 3 种子 | V4 | 交付模型对捷径的依赖 |
| ROBUST × 3 种子 | V4 | 稳健模型的主要性能 |
| ROBUST × 3 种子 | V0 | 稳健模型在原文上的表现 |
| LR（CUMCM 版） | V0 | 复现核对：预测必须与 `final_test_predictions` 中 FINAL_LR 完全一致 |

报告：accuracy、macro-F1、ROC-AUC、每次运行的 bootstrap 95% CI（1000 次，seed 42）、3 个种子的均值 ± 标准差；种子 42 与 FINAL_LR 的精确 McNemar 检验。若 STD 为 C1：另报告 STD 种子 42 与 E10 中 T3 种子 42 的测试预测一致率（复现核对，不设通过门槛，如实报告）。

产出：`f3_confirm.csv`、`f3_predictions.csv`。
