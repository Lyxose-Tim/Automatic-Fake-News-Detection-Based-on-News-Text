# X 阶段预注册计划：跨来源评估（X1）

写于第一次运行任何模型预测之前。此前只做了数据下载、来源核对、清洗、去重、抽样与线索命中率统计（都不看模型预测）。写完后计算 SHA256 记入 `outputs/logs/ext_plan.sha256`，之后不修改；执行中的不同之处只记在 RESULTS.md 的 D17。

## 1. 数据与来源（`x1_provenance`）

- ISOT Fake News Dataset（University of Victoria ISOT 实验室）。官方页面 `https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/`，直接下载 `News-_dataset.zip`（无需登录或填表；服务器 Last-Modified 2023-03-09，ETag `291c208-5f66c89d1bfa0`；zip SHA256 `1846d4ca…`）。
- 官方压缩包中的 `True.csv`（SHA256 `ba084441…`）与 `Fake.csv`（`bebf8bcf…`）与用户提供的本地副本逐字节相同。行数 REAL 21417、FAKE 23481，列名 title、text、subject、date，与描述一致。
- 许可：官方页面未写许可条款，说明 PDF 有密码保护、无法读取。按用户要求只用于学术评估，数据只放在 `external/`，不进快照、不进交付包、不再分发。
- FakeNewsNet PolitiFact 子集跳过：官方仓库的 CSV 只有 id、news_url、title、tweet_ids，没有正文。
- ISOT 的标签与本项目不同：REAL 几乎全部来自路透社，FAKE 来自被 PolitiFact 等标记的不可靠网站；时间 2015–2018。

## 2. 清洗与去重（`x1_dedup`）

| 步骤 | REAL 删除 | FAKE 删除 | REAL 剩余 | FAKE 剩余 |
|---|---|---|---|---|
| 原始 | — | — | 21417 | 23481 |
| 1 删除空正文（A2 规则） | 1 | 630 | 21416 | 22851 |
| 2 删除同一正文同时出现在两类中的全部副本 | 0 | 0 | 21416 | 22851 |
| 3 按 text_norm 内部去重（保留首次出现） | 227 | 5403 | 21189 | 17448 |
| 4 与本项目数据去重（`news_clean.csv` 6058 条，含测试行；text_norm 前 300 字符或 title_norm 相同即删） | 6 | 8 | 21183 | 17440 |

第 4 步只计算哈希比对，不做预测、不调用 `load_test()`；14 条全部因标题相同删除，没有正文前缀相同的。两类都远多于 300 条，未触发停机条件。

## 3. 抽样（`x1_sample`、`x1_strata`）

年份由 date 列解析（无法解析记为 unknown）。每类最多 3000 条，按年份比例分配（最大余数法），层内 `df.sample(random_state=42)`：

| 类别 | 年份 | 可用 | 抽取 |
|---|---|---|---|
| REAL | 2016 | 4691 | 664 |
| REAL | 2017 | 16492 | 2336 |
| FAKE | 2015 | 1597 | 275 |
| FAKE | 2016 | 9205 | 1583 |
| FAKE | 2017 | 6597 | 1135 |
| FAKE | 2018 | 35 | 6 |
| FAKE | unknown | 6 | 1 |

共 6000 条（每类 3000）。注意：REAL 只有 2016–2017 年；ISOT 的 subject 与类别一一对应（REAL：politicsNews、worldnews；FAKE：News、politics、left-news、Government News、US_News、Middle-east），按 subject 分组的 accuracy 实际是各类的召回率。

## 4. 捷径线索诊断（预测之前已计算，`x1_cues`；与 `eda_cues` 口径相同：标题 + 正文中是否出现）

- 命中率超过 90% 的掩码规则（V0 原文）：`\(Reuters\)` REAL 0.9907 / FAKE 0.0003；`\bReuters\b` REAL 0.9977；星期名 `MASK_V3[2]` REAL 0.935。补充规则"电头 `…(Reuters) -`" REAL 0.9867 / FAKE 0。
- 掩码后（M）仍然存在、且两类差异很大的线索（不属于 V1–V3 规则，M 不会删除）：图片署名（Featured image / Photo by / Getty images）FAKE 0.4873 / REAL 0；撇号丢失（如 "couldn t"，ISOT 的 FAKE 文本常见的字符问题）FAKE 0.6537 / REAL 0.0827。

## 5. 评估清单

- 模型（各自的交付管线，参数不变）：DETECTOR 种子 42 / 43 / 44（推理前统一引号，温度 T = 1.4448，拒判 δ = 0.465，读自模型 `meta.json`）；STD 种子 42（无预处理）；ROBUST 种子 42（V4 预处理）；FINAL_LR（CUMCM 版 `lr_final.joblib`）。
- 输入形式：V0、Q、M、MQ，与 O1 相同，用 `common.masked_df` 作用在外部文本上，再经过各模型自己的推理预处理。
- 指标：accuracy、macro-F1、FAKE 召回率、REAL 召回率、ROC-AUC、bootstrap 95% CI（1000 次，seed 42）；DETECTOR 另报 3 个种子的均值 ± SD、校准前后的 ECE（15 箱）与 Brier、拒判覆盖率与不拒判部分的 accuracy。
- McNemar（精确检验）：同一输入形式下，用 DETECTOR 种子 42、STD 种子 42、ROBUST 种子 42、FINAL_LR 两两比较（每种输入 6 对）。
- 分组：按年份与 subject 报告 accuracy（DETECTOR 用种子 42）。补充分组：在 FAKE 内按"含图片署名与否""撇号丢失与否"报告 accuracy（即 FAKE 召回率），用来查看第 4 节中未被掩码的线索是否影响结果。
- 不训练、不改任何模型与交付参数，不调用 `load_test()`，`test_access.log` 保持 14 条。

## 6. 预设解读规则

1. 外部数据的 accuracy 与本数据集内部的数字不直接比较（标签定义、来源、时间都不同），只比较同一份外部数据上的模型。
2. "detector 跨来源更稳健"成立的条件：在外部数据的 MQ 输入上，DETECTOR（种子 42）对 STD 的 McNemar p < 0.05，并且 DETECTOR 的 accuracy 更高。
3. 若外部数据某一类中某条掩码规则的命中率超过 90%，各模型在外部 V0 上的成绩都标注为"可能受来源捷径影响"，结论以 MQ 输入上的成绩为准。按第 4 节，本数据已触发这一条（`(Reuters)` 在 REAL 中 0.9907）。
4. 补充说明（不改变上面三条）：第 4 节列出的未掩码线索在 MQ 中仍然存在，MQ 上的成绩也可能部分来自这些线索；用第 5 节的补充分组描述其影响，证据等级 C。

## 7. 产出

`outputs/ext/`：`x1_provenance`、`x1_dedup`、`x1_strata`、`x1_sample`（只含 id 与分层信息）、`x1_cues`、`x1_results`、`x1_calibration`、`x1_mcnemar`、`x1_by_group`、`x1_interpretation`；图 `fig23_external_stress.png`、`fig24_external_by_group.png`。逐条预测与外部正文只存在 `outputs/x_parts/`（不进快照）。
