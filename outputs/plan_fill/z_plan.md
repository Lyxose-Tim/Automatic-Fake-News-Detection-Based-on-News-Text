# 任务点 1 规划的补全（Z 阶段）预注册计划

写于任何 Z 阶段训练与评估之前；SHA256 记入 `outputs/logs/z_plan.sha256`，此后不修改。偏离记为 D19。

## 0. 总规则

- 不调用 `load_test()`，`outputs/logs/test_access.log` 保持 14 条。Z6 只读取已有的测试预测文件（`final_test_predictions`、`f3_predictions`、`o_predictions`），以及 `data/news_clean.csv` 中的正文（只用于计算文本相似度，不做预测）。
- 不修改已交付的模型、温度 T 与拒判区间 δ；不修改已有划分（`data/splits.csv`）与已有结果表。
- `common.py` 只新增；9 个变体（V0–V4、Q、M、MQ、S）在开发集上的逐样本哈希必须不变（`_eval_scripts/fulltext_hash.py` 对照 `outputs/p_parts/fulltext_hash_before_r4.csv`）。
- 新表前缀 `z`，放在 `outputs/plan_fill/`；新图从 fig29 编号；BERT 类模型的中间权重放 `outputs/plan_fill/models/`（不进仓库）。
- 随机种子一律 42。BERT 训练沿用已有配方（DistilBERT，头 128 + 尾 382，lr 2e-5，3 个 epoch，batch 16，fp16）：STD = T3 配方（V0 训练与推理）；detector = P6 配方（每个 epoch 每篇以 p = 0.5 取 Q(V0) 或 MQ，随机数 `default_rng([42, epoch])`；推理前统一引号）。
- 配对比较的胜出条件沿用 A3：d̄ ≥ 0.002 且 d̄ > 2·SE；同时报告原 SE（s_d/√5）与 Nadeau–Bengio 校正 SE（√((1/5 + 0.25)·s_d²)）下的判定。
- 运行环境：Z6、Z3 的 LR 部分、Z5、Z4 用 base；Z1、Z3 的 BERT 部分、Z2（XGBoost 只装在 CUMCM）用 CUMCM。

## 1. Z6 近重复泄漏审计

- 文本：清洗后 6058 条的正文 `text`（与任务点 1"正文近重复"的口径一致）。
- 向量化：REF 参数 `TfidfVectorizer(lowercase=True, ngram_range=(1,1), min_df=2, max_df=0.9, sublinear_tf=True)`，在 6058 条正文上拟合（无监督，只为找近邻）。
- 近重复对：余弦相似度 ≥ 0.9 的全部无序对 (i < j)。另报告"最近邻相似度 ≥ 0.9 的文档数"，与任务点 1 的 246 对照。
- 统计：总对数；已在同一 `group_id` 的对数；两端都在开发集且落在不同 CV 折的对数；两端都在开发集、同折但不同组的对数；开发集—测试集的对数；测试集内部的对数；每类中标签一致的比例。
- (a) CV 影响：只用两端都在开发集的近重复对，与原 `group_id` 一起用并查集合并为新分组；按原算法 `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` 在开发集上重新生成 5 折；在新折与原折上分别重跑 FINAL_LR（`f_best.json` 特征 + LR，C = 10，L2）与 B2（REF + LR，C = 1）。变化 Δ = 新折均值 − 原折均值。原折结果须与已存表（`e6_summary` 的 same:V0、`e1_summary` 的 B2）一致。
- (b) 测试影响：测试样本分为"在开发集中有近重复"（与至少一条开发样本的余弦 ≥ 0.9）与"没有"两组；分别计算 FINAL_LR（`final_test_predictions`）、STD（`f3_predictions`，V0，3 个种子均值）、detector（`o_predictions`，V0，3 个种子均值，不拒判的 y_pred）的准确率。
- 预设解读：开发—测试近重复对数 ≤ 测试集的 1%（≤ 12 对），且 (a) 中 FINAL_LR 与 B2 的 |Δ| 都 ≤ 0.005 时，写"近重复泄漏的影响可以忽略"；否则如实报告影响大小，并写入局限。无论结果如何，都不修改已有的划分与测试结果。
- 产出：`z6_neardup_pairs.csv`（只存 row_id 与相似度）、`z6_summary.csv`、`z6_cv_compare.csv`、`z6_test_subsets.csv`。

## 2. Z1 归因（积分梯度为主，SHAP 为辅）

- 安装：在 CUMCM 中尝试安装 `shap`（先 `--dry-run`，加 CUMCM 现有包的约束；任何已有包会被改动就不装）。
- 积分梯度（IG）：在 word embedding 层手写；基线为全部位置都是 [PAD] 的 embedding（注意力掩码与原输入相同）；50 步中点黎曼和；目标为 z = logit(FAKE) − logit(REAL)。每个 token 的归因 = Σ_dim (x − x₀)·平均梯度。记录完备性误差 |Σ归因 − (z(x) − z(x₀))|。
- 模型：在开发集第 1–4 折（`cv_fold ≠ 0`）上各训练一个 STD 与一个 detector（种子 42），在第 0 折全部样本上计算。输入为原文 V0（detector 先统一引号）。
- 捷径 token：token 的字符区间与任一 V1、V1_HEAD（仅正文）、V2、V3 掩码规则在原字符串上的匹配区间重叠（每条规则独立地在原字符串上匹配），或 token 本身是引号（“ ” ‘ ’ " '）。[CLS]、[SEP] 不计。
- 每篇的捷径归因占比 = Σ_捷径 token |归因| / Σ_全部 token |归因|。
- 判定：detector 与 STD 的逐篇占比做双侧配对 Wilcoxon 符号秩检验（零差值按 `wilcox` 方式剔除）；只有 detector 的占比中位数与均值都更低且 p < 0.05 时，才写"detector 更少依赖捷径"；否则如实写。另报告至少含一个捷径 token 的子集上的结果（描述）。
- LR（参考，不参与判定）：在第 1–4 折训练 FINAL_LR，线性 SHAP φ_j = coef_j·(x_j − 训练均值_j)；只计文中出现的特征；字符 n-gram 特征在文中任一出现位置与捷径字符重叠即记为捷径特征；占比定义同上。
- SHAP（若安装成功）：在第 0 折中按 row_id 顺序取前 10 篇内容 token 数 ≤ 510（不截断）的文档，用 detector（第 1–4 折训练）与 `shap.maskers.Text` + Partition explainer（max_evals = 500）计算 token 归因；与 IG 在同一 token 上的 |归因| 做 Spearman 相关，报告 10 篇的中位数与范围。token 对不齐的文档记录后跳过。
- 定性：用交付的 detector（种子 42）给 6 个开发集示例画 token 热力图：引号示例 A / B（演示页面的同一篇 FAKE 原文与只换引号的版本）、1 条判对的真实 FAKE、1 条判对的真实 REAL、2 条高置信错误（1 条真实 REAL 判 FAKE、1 条真实 FAKE 判 REAL，取 `o4_top_errors` 中各自置信度最高的一条）。图注注明"示例为训练数据，只用于展示模型行为"。
- 产出：`z1_attr_share.csv`、`z1_attr_test.csv`、`z1_examples.csv`（含 token 文本，不进仓库）、`z1_shap_ig.csv`（若有）；fig29（占比对比）、fig30（热力图，含新闻原文，不进仓库）。

## 3. Z3 按主题聚类划分（只在开发集上，只做描述）

- 聚类：REF 参数的 TF-IDF（输入 `title + "\n" + text`）在开发集 4846 条上拟合 → `TruncatedSVD(100, random_state=42)` → L2 归一化（LSA 常规做法）→ `KMeans(n_clusters=10, random_state=42, n_init=10)`。
- 以 `group_id` 为单位分配簇：同组取多数簇（平票取编号小的簇）。
- 分折（贪心，写死）：簇按样本数从大到小排序，依次分配给当前样本数最少的折（平票取编号小的折）。
- 报告每簇的样本数、FAKE 占比、TF-IDF 质心（簇内文档 TF-IDF 均值）权重最高的 10 个词。
- 评估：主题划分的 5 折上评估 FINAL_LR（base）、STD（T3 配方）、detector（P6 配方；输入 V0 与 MQ），与原分组 CV 对照（FINAL_LR 原折重算；STD 用 `p4_bert_oof` 的 T3cv / V0；detector 用 `o1_oof` 的 P6）。指标：accuracy、macro-F1、balanced accuracy；另报告每簇（即作为验证集时）的准确率。
- 解读：只做描述，不做模型选择。重点：换成按主题划分后各模型下降多少；哪些主题最难；与外部数据中国际新闻偏弱的现象是否一致。
- 产出：`z3_clusters.csv`、`z3_folds.csv`、`z3_summary.csv`；fig31。

## 4. Z2 文体特征 + 树模型

- 11 个文体特征（正文、标题均为原文 V0；TOK = `[a-z0-9']+` 作用于小写文本）：
  1. `log1p_body_words` = log(1 + n_tok)；
  2. `title_words` = 标题 TOK 数；
  3. `body_upper_ratio` = 正文大写字母数 / 字母数；
  4. `title_upper_ratio` = 标题大写字母数 / 字母数（无字母时为 0）；
  5. `body_excl_per_1k_words` = 正文 "!" 数 / max(n_tok, 1) × 1000；
  6. `title_has_excl` = 标题含 "!"；
  7. `body_q_per_1k_words` = 正文 "?" 数 / max(n_tok, 1) × 1000；
  8. `has_url` = 正文匹配 `URL_PATTERN`；
  9. `has_dateline` = 正文匹配 `MASK_V1_HEAD[0]`；
  10. `newlines_per_1k_chars` = 正文换行数 / max(字符数, 1) × 1000；
  11. `mean_word_len` = 正文 TOK 的平均长度（无 token 时为 0）。
- 模型：RandomForest(n_estimators = 300, random_state = 42)；XGBoost（若安装成功；否则 HistGradientBoostingClassifier）：max_depth ∈ {3, 6}，learning_rate = 0.1，n_estimators = 300，random_state = 42；对照 B1（6 个特征 + StandardScaler + LR，C = 1）。
- 评估：开发集原 5 折分组 CV（accuracy、macro-F1、ROC-AUC）；另报告去掉 `has_url`、`has_dateline` 后（9 个特征）的成绩。网格的两个深度都报告，不做嵌套选择（取较好者会略偏乐观，如实注明）。
- 划分对照：RF（11 个特征）另在开发集上用普通 `StratifiedKFold(5, shuffle=True, random_state=42)` 评估一次，与任务点 1 的探针（11 个表层统计量 + RF，未去重、普通分层划分，约 88.6%）对照。
- 产出：`z2_folds.csv`、`z2_summary.csv`。

## 5. Z5 情感差值一致性特征

- 词典：VADER `vader_lexicon.txt`（官方仓库 cjhutto/vaderSentiment，MIT 许可），来源 URL、提交号与 SHA256 记入 `z5_summary.csv`；文件放 `external/vader/`。下载失败则跳过本项。
- 打分（简化版）：小写后按 `[a-z']+|[^\sa-z']+` 切分；词典中出现的词取其均值情感分；若前 3 个词内有否定词（VADER 的 NEGATE 列表与以 "n't" 结尾的词），该词分值乘以 −0.74；文档得分为命中词分值的均值，无命中为 0。
- 特征：标题情感、正文情感、二者之差的绝对值（3 个），与 B1c 的 2 个一致性特征合并为 5 个。
- 评估（开发集原 5 折）：(i) B1c（2 个特征 + StandardScaler + LR，C = 1）对 B1c+情感（5 个）；(ii) E4 A 组第 4 个配置（REF `title + "\n" + text` + 2 个一致性特征，LR，C = 100）对加上 3 个情感特征的版本。情感特征的标准化只在训练折拟合。原配置在本脚本中重算，须与 `e1_folds`、`e4_folds` 一致。判定同 A3，同时给出原 SE 与校正 SE 下的结论。
- 产出：`z5_summary.csv`、`z5_decisions.csv`。

## 6. Z4（可选）5×2cv

- 开发集上做 5 次 `StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=s)`，s = 42–46。
- E3：REF 特征（`title + "\n" + text`）上的 6 个分类器（各取 E3 选定的超参数：LR C = 100、MultinomialNB α = 0.1、LinearSVC C = 10、PassiveAggressive C = 0.01、RandomForest max_features = sqrt、kNN k = 5），比较 LR 与其余 5 个。
- E4 A 组（LR，C = 100）：仅 title 对 仅 text；title+text 对 仅 text；title+text+一致性 对 title+text。
- 检验：Dietterich 5×2cv 配对 t（df = 5）与 Alpaydin 联合 F（df = 10, 5），α = 0.05，与原结论对照。
- 产出：`z4_5x2cv.csv`。

## 7. 执行顺序与截断

R → Z0 → Z6 → Z1 → Z3 → Z2 → Z5 →（时间允许）Z4 → 报告更新。额度不够时按此顺序截断，未做的项在 Z0 对照表中标为"不做"并写明原因。
