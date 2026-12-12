<h1 align="center">
  HGHDA
</h1>

基于双通道超图卷积网络（Dual-channel Hypergraph Convolutional Network）预测中药（herb）-疾病（disease）关联。
本仓库在论文《Dual-channel hypergraph convolutional network for predicting herb–disease associations》（Briefings in Bioinformatics, 2024）官方代码基础上，将数据源由 TCM-suite 替换为 HERB 2.0 数据库，并引入 **LLM 知识补全的药性/中医病机双属性超图通道、节点级门控、全局层注意力与合法先验 nnPU 训练目标**（端到端设计见下文"模型设计说明"）。

## 📂 目录说明

`HGHDA-main/` 为论文作者发布的原版代码与实验结果（未改动），其中：

- `cold_start/`：冷启动实验结果
- `c_tanimoto_sim/`：使用 Tanimoto 系数计算有效成分相似度后的模型结果
- `randomly_shuffled_graph/`：随机打乱图的实验结果
- `result/`：模型与对比算法的结果

本仓库的主要工作在 `src/` 与 `tools/` 下。

## 🗂️ 数据集与构建方式（重点）

仓库提供两个数据集，均来源于 **HERB 2.0 数据库**（[Gao et al., Nucleic Acids Research, 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11701625/)，http://herb.ac.cn/v2）爬取整理。
完整构建文档见 [DATASET.md](DATASET.md)，各数据集目录下另有中文 README。

### 数据获取方式（怎么爬的）

HERB 2.0 官网是单页应用，页面 URL 本身只返回空 HTML 壳，全部数据由前端调用同一个后端接口渲染。因此数据不是从网页抓的，而是从**数据接口**爬的：

```
POST http://herb.ac.cn/chedi/api/        （镜像：http://47.92.70.12/chedi/api/）
Content-Type: application/json

{"func_name": "detail_api", "key_id": "HERB003444", "label": "Herb", "v": "HERB003444"}
```

- 接口按 `func_name` 分发，共 7 个：`search_api` / `detail_api` / `browse_api` / `paper_api` / `paper_detail_api` / `experiment_api` / `experiment_detail_api`
- `detail_api` 需三个参数：`key_id`（实体 ID）、`label`（类别 Herb/Ingredient/Target/Disease）、`v`（同 ID 再传一次）
- 全量实体清单用 `browse_api` 翻页获取（药/成分/靶点/疾病四类目录），再逐实体调 `detail_api` 拉取关联表
- 坑点：响应 Content-Type 一律是 text/html（成功与否要看 HTTP 状态码，ID 不存在返回 500）；`detail_api` 无服务端分页，单味研究透彻的药响应可达 ~800KB；单次调用 0.2–1.5 秒，需串行礼貌爬取

### 爬取链路（herb → ingredient → protein → disease）

爬虫不是按类别独立全量抓取，而是**沿关联链路逐层遍历**，这解释了文件中逐层收缩的子集结构：

```
① browse_api 取药材目录（经筛选的 568 味，HERB 共 6,892 味）
② 每味药 detail_api → herb_ingredient 表 → H_C（568 药 × 11,669 成分）
③ 对每个成分 detail_api → ingredient_target 表 → C_P（仅 5,092/11,669 个成分有靶点 → 10,933 靶点）
④ 对每个靶点 detail_api → target_disease 表 → P_D（仅 5,475/10,933 个靶点有疾病记录 → 1,329 疾病）
⑤ 按 H-D 疾病口径收拢：P_D 疾病全集与 H_D 疾病集逐条相等（1,329 = 1,329）
```

遗留问题：起点药材目录的筛选口径（568 味）已不可考，可能要求同时有成分记录和一定质量的 H-D 记录。

### 实体-关系网络（两个数据集共用）

四种实体：中药（herb）、成分（ingredient）、基因靶点（target）、疾病（disease），ID 为 HERB 2.0 原生编号（`HERBxxxxxx` / `HBINxxxxxx` / `HBTARxxxxxx` / `HBDISxxxxxx`），每条都可回溯到官网页面。

| 文件 | 关系 | 规模 | HERB 2.0 中的来源（`detail_api` 表） |
|---|---|---|---|
| `H_C.txt` | 中药-成分 | 27,581 条（568 药 × 11,669 成分） | `herb_ingredient`（目录由 TCMSP、TCMID、SymMap、BATMAN-TCM、ETCM 等多库去重整合） |
| `C_P.txt` | 成分-靶点 | 93,969 条（5,092 成分 × 10,933 靶点） | `ingredient_target`（文献策展 A/B/C 级 + 高通量实验 DEG + TTD 等数据库） |
| `P_D.txt` | 靶点-疾病 | 45,551 条（5,475 靶点 × 1,329 疾病） | `target_disease`（curated cross-reference；疾病术语与 DisGeNET/OMIM/HPO/DO 对齐） |

疾病全集由 `P_D.txt` 定义（1,329 个），两个数据集的 H-D 文件覆盖的疾病集合与之完全一致。

### H-D 正样本的两种构建口径

**① `src/dataset-evidence/`（证据增强数据集，原始数据）**——H-D 32,415 条，由两部分构成：

1. **证据关联 9,588 条**：HERB 2.0 中有直接证据（`drug_paper_disease`：临床试验、高通量实验、文献策展）的 herb-disease 记录。这部分**无法**由 H-C→C-P→P-D 路径推出。
2. **推断关联 22,827 条**：取自 HERB 2.0 官方的 `herb_disease` 统计推断表（Fisher 精确检验 + BH 校正，FDR<0.01，成分/靶点作中间层）。这部分恰好都是路径可推断的，但**来源是 HERB 官方推断表**，不是本地算的路径闭包。

**② `src/dataset-path/`（纯路径推断数据集，论文 TCM-suite 同款构建）**——H-D 436,908 条，**全部**由路径复合推出：

```
(h, d) ∈ H-D  ⟺  ∃ c, p : (h,c) ∈ H-C  ∧  (c,p) ∈ C-P  ∧  (p,d) ∈ P-D
```

可用脚本一键重建（复现论文 TCM-suite 数据集的构建方式）：

```bash
python tools/build_path_dataset.py src/dataset-evidence src/dataset-path
```

该脚本计算路径闭包、重新生成负样本池，并复用关系与 embedding 文件。

### 预训练 embedding

模型使用固定的 64 维 embedding，行序与 `H_C.txt` / `C_P.txt` 的实体顺序一一对应：

- **成分** `compound_embedding-64.txt`（11,669 行）：SMILES → RDKit Morgan 指纹（radius 2，1024 bits）→ Tanimoto 相似度矩阵 → 自编码器压缩至 64 维
- **靶点** `protein_low.txt`（10,933 行）：蛋白序列（`all_protein_sequences.txt`）→ 序列相似度（Biopython）→ 自编码器压缩至 64 维

### 负样本

所有已知 H-D 对作为正样本（rating=1）；训练时（`src/util/io.py`）从 `negativehdlist.txt` 中随机采样与正样本等量的负样本（rating=0）。负样本池 = 药×疾病全集剔除正样本后的所有对。

### 切换数据集

配置项 `dataset.setup` 指定数据集目录（默认 `./dataset`），`H_C/C_P/P_D`、embedding 与负样本池均从该目录加载：

```
dataset.setup=-dir ./dataset-path        # 论文式纯路径推断数据集
dataset.setup=-dir ./dataset-evidence    # 证据增强数据集
```

## 🧬 中药属性增强（LLM-guided）

在 HGHDA 之上为药节点引入中医属性（四气五味、归经、部位、功效、主治、毒性），特征经两条互补通路进入模型。整体架构：

![架构图](docs/architecture.png)

### 属性数据获取

`tools/fetch_herb_properties.py` 调 HERB `detail_api` 的 `summary` 表，为 568 味药抓取 Property（四气五味）/ Meridian（归经）/ Use part / Function（功效）/ Indication（主治）/ Toxicity 及名称、跨库编号，存为 `src/dataset-evidence/herb_summary_raw.tsv`（行序 = 模型药索引）。覆盖率：Function/Indication 约 78%，Property 60%，Meridian 52%，Toxicity 5%——110 味药六个字段全空。

### 三种属性特征

| 特征 | 文件 | 构建方式 | 维度 |
|---|---|---|---|
| multi-hot | `herb_attribute_multihot.txt` | `tools/build_herb_attributes.py`：31 性味 + 12 归经 + 2 缺失指示位 | 568×45 |
| 文本 embedding | `herb_text_embedding-64.txt` | `build_herb_text.py` 六字段拼接 → `embed_herb_text.py`：bge-small-en 编码 → SVD-64 → 行归一（110 味空文本药置零） | 568×64 |
| LLM 补全 embedding | `herb_text_embedding_enriched-64.txt` | `llm_enrich_herb_text.py`：DeepSeek 按六字段格式**只补缺失字段**（已有值从 TSV 原样保留，出处物理隔离），539 药补 1409 字段，逐药审计见 `herb_llm_filled.json` | 568×64 |

multi-hot 可解释但粒度粗（568 药仅 306 种向量）；文本向量每药唯一但 110 味无属性药为零向量；LLM 补全后仅剩 1 味空（HERB006364 烟曲霉——非药用真菌，LLM 正确地六字段全部回答 Unknown，未产生幻觉）。文本/LLM 工具需额外安装 `pip install torch sentence-transformers`（主模型不需要）；LLM 调用读取环境变量 `LLM_API_KEY / LLM_BASE_URL / LLM_MODEL`（任意 OpenAI 兼容服务），原始响应缓存在 `herb_llm_cache_fields.json`（可复现、重跑零成本）。

### 两条使用通路（模型构造）

**① 属性注入**（开关 `herb.attribute.setup`）——属性向量经可训练投影，以残差形式加在最终药表示上（5 层卷积之后、与疾病表示点积之前）：

```
h_herb = hc_edge + α · A · W_a        # W_a 可训练投影（参与 L2 正则），α 可训练标量
```

**② 药-药相似度通道**（开关 `herb.sim.setup`）——属性向量 kNN 建图（`tools/build_herb_sim.py`：cosine top-10 → 对称化 → 行归一），每层传播时注入邻居聚合：

```
Eˡ ← Eˡ + α_s · S · Eˡ               # 冷启动测试药逐层向相似训练药"借"表示
```

两开关独立、可叠加；缺省全关时行为与原版 HGHDA 完全一致。对应配置：`HGHDA_cold_attr.conf`（multi-hot 注入）、`HGHDA_cold_text.conf`（文本注入）、`HGHDA_cold_llm.conf`（LLM 补全注入）、`HGHDA_cold_sim.conf`（属性图通道）、`HGHDA_cold_llmsim.conf`（LLM 补全图通道）。

**③ 药属性节点超图通道**（开关 `herb.attrchannel.setup`，本项目核心）——不用相似度：四个类别型字段（四气五味/归经/部位/毒性，取自 LLM 补全文本）经 `tools/build_herb_attr_incidence.py` 解析为 568×207 药↔属性关联矩阵，每个属性取值是可训练节点，每层传播镜像 H-C 通道：

```
new_attr_edge = A_e · attr_emb ;  attr_emb ← 经 A_n 从药更新（残差+L2）
Eˡ ← Eˡ + β · new_attr_edge          # 结构来自"共享属性"，无相似度计算
```

配置：`HGHDA_cold_attrch.conf`。

**④ 疾病侧镜像通道**（开关 `disease.attrchannel.setup`）——与药侧同构的疾病↔标签二部超图。标签源经历三代演进（数据构建见 DATASET.md）：

| 代 | 标签源 | 规模 | 工具 |
|---|---|---|---|
| 西医粗 | HERB 策展 MeSH/HPO 疾病类 | 1329×48 | `fetch_disease_classes.py` + `build_disease_incidence.py` |
| 西医细 | LLM 三级分型（System/Category/Nature） | 1329×681 | `llm_type_diseases.py` + `build_disease_incidence_llm.py` |
| **中医** | **LLM 中医分型（病名/病机/脏腑）** | **1329×1185** | `llm_type_diseases_tcm.py` + `build_disease_incidence_tcm.py` |

三个版本共用 `disease_attr_incidence.txt` 文件名（按代覆盖，原始数据均可重建）。配置：`HGHDA_cold_disch.conf`（单开）、`HGHDA_cold_both.conf`（药+病双通道）。

### 实验设置（所有对照的统一口径）

- **评估**：dataset-evidence 冷启动 5 折交叉验证（按 herb 分组，分折种子 42），指标为 5 折均值
- **负样本**：`-negseed 43` 固定（与姊妹项目逐条对齐；同设置下所有运行的折划分与负样本完全一致，差异仅来自模型与初始化）
- **基线**：HGHDA 原版（无属性通道），n=6 次：**AUROC 0.7263 ± 0.005 / AUPRC 0.6850 ± 0.005**

### 🏆 主结果（最终模型 vs 基线）

| 模型 | AUROC | AUPRC | n | 相对基线 |
|---|---|---|---|---|
| HGHDA 基线（`HGHDA_cold.conf`） | 0.7263 ± 0.005 | 0.6850 | 6 | — |
| + 药属性节点超图通道 | 0.7419 ± 0.004 | 0.7013 | 9 | +0.016（p<0.001） |
| + 双通道 + 门控 + 层注意力（BCE，逐药 Top-K 最优，`HGHDA_cold_layeratt.conf`） | 0.7528 ± 0.007 | 0.7118 ± 0.011 | 5 种子 | +0.027 |
| **+ 合法先验 nnPU（全局 AUPRC 最优，`HGHDA_cold_pu_lb125.conf`）** | **0.7583 ± 0.017** | **0.7358 ± 0.016** | **5 种子** | **+0.032（AUPRC +0.051）** |
| zero-shot LLM v2（最强 LLM 基线） | 0.5746 | 0.5641 | 5000 对 | 最终模型 +0.18 |

最终模型 = 双通道 + 门控 + 层注意力 + 点积解码器（编码器同 `HGHDA_cold_layeratt.conf`），
训练损失可选 BCE 或合法先验 nnPU（`HGHDA_cold_pu_lb125.conf`，P=训练折已知正例，U=全集均匀采样、仅排除训练正例）：

- **合法先验**：`pi = min(1.25 × n_train_pos / (568×1329), 0.20)`，逐折仅由训练正例计算（π≈0.042–0.044）。先验必须 ≥ 已观测正例比例下界（π=0.0056/0.01 属于非法先验，会把所有 logit 压到 logit(π)≈−5）
- **损失与采样**：R_pos / R_pneg / R_uneg 取均值，总风险乘回 `n_pos` 以对齐原 BCE 正则尺度；尾批用 `pu_n_pos` 动态切分；每折固定种子、逐 epoch 重采样 U
- **5 种子配对（vs PU0）**：AUPRC **5/5 种子正提升**，Δ = **+0.0240 ± 0.0169**（t=3.18）；AUROC 3/5 正提升，Δ = **+0.0054 ± 0.0163**（t=0.75，种子间方差较大）；但逐药 Top-3 / Top-5 P 下降（见消融 E2），故逐药推荐建议用 BCE 版

学到的层权重跨种子一致：**L1 被提拔（药 1.19 / 病 1.12，直接一跳聚合
最可靠）、L3-L4 降权（过平滑）、L5 小幅回升**——"浅层传播更可靠"的
假设被模型自证；这也是首个在本任务训练预算下学到真实权重的注意力机制。

**已弃用的双线性解码器**（`decoder.setup=-mode bilinear`，5 种子消融）：
AUROC Δ = −0.003 ± 0.016（t=−0.48，无显著差异；种子间 +0.014~−0.033
高方差摆动，seed 4 崩塌 −0.033），AUPRC Δ = +0.005 ± 0.019——W_score
4096 参数超出 4 epoch 冷启动训练预算的稳定容量，弃用并保留为消融记录。

模型复现（编码器相同，按场景选训练目标）：

```bash
cd src
python main.py ./HGHDA_cold_layeratt.conf    # 逐药推荐 / Top-K 场景（BCE）
python main.py ./HGHDA_cold_pu_lb125.conf    # 全局筛选 / AUPRC 场景（合法先验 nnPU）
# 共享编码器 = HGHDA 基座 + herb.attrchannel.setup（568×207 药性标签）
#                  + disease.attrchannel.setup（1329×1185 中医病名/病机/脏腑标签）
#                  + gate.fusion.setup（节点级凸门融合）
#                  + layer.att.setup（全局层注意力，L1 1.19↑ / L3-4↓）
```

### 消融 A：属性特征形态（注入通路 `herb.attribute.setup`）

| 特征 | AUROC | AUPRC | 结论 |
|---|---|---|---|
| multi-hot（45 维） | 0.7280 | 0.6871 | 粒度粗（568 药仅 306 种向量） |
| 六字段文本（无名字） | 0.729~0.730 | 0.698 | **注入类最佳**，两次运行差 <0.002 |
| LLM 字段补全文本 | 0.7305 | 0.6920 | 覆盖率≠信息量，与纯字段持平 |
| LLM 散文 | 0.7232 | 0.6892 | 字段外信息稀释区分度 |

### 消融 B：属性通道机制（属性怎么用进图）

| 机制 | AUROC | AUPRC | 结论 |
|---|---|---|---|
| kNN 相似度通道（纯属性图） | 0.715~0.717 | 0.677~0.680 | 相似度分布过平 + 110 药孤立，**有害** |
| kNN 相似度通道（含名字图） | 0.7384 | 0.6980 | 有效但引入分类学相似（参考） |
| **药属性节点超图通道（无 kNN）** | **0.7419 ± 0.004** | 0.7013 | **结构来自共享属性标签，最佳** |

### 消融 C：疾病侧三代标签（`disease.attrchannel.setup`，单次运行）

| 病侧标签 | 病单开 AUROC | 与药侧双通道 AUROC | 定性 |
|---|---|---|---|
| 西医粗（MeSH/HPO 48 类） | 0.7139 | — | 有害（大桶平均） |
| 西医细（LLM 三级 681 类） | 0.7246 | 0.7383 | 中性 |
| **中医病机（LLM 病名/病机/脏腑 1185 类）** | **0.7319** | **0.7464** | **转正，双通道最优** |

疾病侧三代单调递增证明：知识通道的有效性取决于标签与任务语义的对齐程度。

### 消融 D：LLM 关联知识（zero-shot 与融合）

| 用法 | AUROC | 结论 |
|---|---|---|
| zero-shot v1（"治不治"窄口径，全量 62,994 对） | 0.5583 | 80.3% 对打 0 分 |
| zero-shot v2（HERB 关联定义宽口径，5000 对配对） | 0.5746 | 口径差 +0.019，瓶颈是记忆覆盖 |
| pair 分数融合进 logits（n=3） | 0.7471 ± 0.003 | 与双通道持平，**零增量**（learned w≈1.03） |

结论：LLM 关联记忆"存在但稀薄且冗余"——**LLM 知识的有效载体是结构化属性（药性/病机通道），不是关联直答**。

### 消融 E：模型演进链排序指标对照（dataset-evidence 冷启动，seed 42 + negseed 43 同协议）

统一从各折保存的逐对预测分数重算，测试集为 5 折汇总（32,415 正例 + 32,415 阴性对）。
拆分为"全局筛选"与"逐药局部推荐"两张表，避免宽表折行误读：

**E1. 整体与全局筛选指标**（所有药-病对混排一个总榜）

| 阶段 | AUROC | AUPRC | 全局 Top-10% P | Best F1 |
|---|---|---|---|---|
| 1. HGHDA 基线 | 0.7259 | 0.6841 | 0.7455 | 0.7107 |
| 2. + 药属性通道 | 0.7319 | 0.6954 | 0.7657 | 0.7181 |
| 3. + 疾病中医通道 | 0.7394 | 0.6990 | 0.7779 | 0.7185 |
| 4. + 双通道 | 0.7497 | 0.7161 | 0.8024 | **0.7265** |
| 5. + 双通道 + 门控 | 0.7519 | 0.7099 | 0.7777 | 0.7215 |
| 6. + 双通道 + 门控 + 层注意力（BCE） | 0.7551 | 0.7137 | 0.7816 | 0.7237 |
| 7. + 合法先验 nnPU（×1.25） | **0.7577** | **0.7339** | **0.8194** | 0.7204 |

**E2. 逐药局部推荐指标**（每味药只在自己的候选疾病内排序，取前 K 个算 Precision）

| 阶段 | 逐药 Top-3 P | 逐药 Top-5 P |
|---|---|---|
| 1. HGHDA 基线 | 0.4840 | 0.4624 |
| 2. + 药属性通道 | 0.5012 | 0.4720 |
| 3. + 疾病中医通道 | 0.5394 | 0.4989 |
| 4. + 双通道 | **0.5412** | 0.5081 |
| 5. + 双通道 + 门控 | 0.5381 | 0.5041 |
| 6. + 双通道 + 门控 + 层注意力（BCE） | **0.5412** | **0.5092** |
| 7. + 合法先验 nnPU（×1.25） | 0.4065 | 0.4059 |

注：冷启动每味测试药仅含自身留出的真关联病及全局 1:1 配比的抽样阴性病（合计约 12 对），
随机排序的逐药 Precision 期望约为 0.50，因此 E2 的绝对值整体偏低，应主要看同协议下的相对变化。

解读：
- **阶段 1→6**：所有排序指标单调或稳定改善，双通道与层注意力同步抬升了逐药局部排序与全局排序。
- **nnPU 的偏科性**：全局 Top-10% P（+0.038）与 AUPRC（+0.020）显著提升，但**逐药 Top-3 / Top-5 P 分别回落 0.135 / 0.103**（5 种子下逐药 Top-3 均为 5/5 下降）。
  说明 nnPU 改善的是跨药材的整体分数分布排序，却削弱了同一味药内部不同疾病间的精细区分。
  此外 nnPU 输出 logit 压缩在 0 附近（sigmoid 均值 ≈0.51），固定 `precision@0.5` 不再适用。
  因此若以逐药 Top-K 推荐为主场景，建议使用第 6 级 BCE 配置（`HGHDA_cold_layeratt.conf`）；若关注全局筛选 AUPRC，可用第 7 级 nnPU 配置（`HGHDA_cold_pu_lb125.conf`）。

### 结论要点

1. **药属性节点超图通道是核心改进**：9 次运行 0.7419±0.004 vs 基线 0.7263±0.005（t≈6.1，p<0.001），配对复跑全胜，Recall 无 kNN 通道的塌陷；
2. **知识必须与任务原生语义对齐**：药性/中医病机有效（+0.016/+0.005），西医 taxonomy（粗/细）、26 节点共享概念、含名字向量均无增量或有害；
3. **颗粒度定律**：标签粒度决定通道价值（26 共享节点 ≈ 0 < 48 粗类 <0 < 207/1185 细标签 >0）；
4. **LLM 的正确定位**：补全属性字段（539 药 1409 字段）与中医分型（1329 病 341 病名）有效；关联直答（0.575）与分数融合（零增量）无效；
5. **结构化增强与辅助任务正式弃用**：证素分解（O1 0.7536 ≈ O1-random 0.7535，结构≈随机）与 D-T 掩码重建（5 个实现版本 0.7498~0.7509，均 −0.005，根因：D-T 仅 ~4.9k 边、监督量撑不起稀释）经对照实验证伪，保留为消融；
6. 当前提供两个等价编码器下的训练目标配置（5 种子）：**BCE 主线**（`HGHDA_cold_layeratt.conf`，AUROC 0.7528±0.007 / AUPRC 0.7118±0.011，逐药 Top-K 最优）与**合法先验 nnPU**（`HGHDA_cold_pu_lb125.conf`，AUROC 0.7583±0.017 / AUPRC 0.7358±0.016，全局 AUPRC 5/5 种子正提升 +0.0240，但逐药 Top-K 下降，见消融 E），代码与数据全部可复现。

## 🏗️ 模型设计说明（端到端架构与训练目标）

当前模型由**一个共享编码器**与**两种可切换的训练目标**组成，全部实现在 `src/HGHDA.py`：

- **共享编码器**（两配置完全一致）：HGHDA 基座 + 双通道属性超图（H-A 药性 / D-T 中医病机）+ 节点级门控融合 + 全局层注意力 + 点积解码器；
- **训练目标二选一**（编码器不动，仅换 H-D 损失与采样器）：
  - **BCE**（`HGHDA_cold_layeratt.conf`）：1:1 负采样交叉熵。**逐药局部推荐 / Top-K 场景首选**（逐药 Top-3 P 0.5412、Top-5 P 0.5092，5 种子方差最小）；
  - **合法先验 nnPU**（`HGHDA_cold_pu_lb125.conf`）：不把未知对当真负例。**全局大规模筛选场景首选**（AUPRC 0.7358 ± 0.016、全局 Top-10% P 0.8194，但逐药 Top-K 下降，见消融 E）。

各模块由 `.conf` 独立开关控制，缺省全关时与原版 HGHDA 完全一致。

### 1. 整体架构数据流

```
成分 X_C (11669×64, 自门控)              靶点 X_P (10933×64, 固定自编码器输入)
      │                                        │
      ▼                                        ▼
 ┌─────────────────── 第 l 层传播（l = 1..5）───────────────────────┐
 │  H-C 主机制:  M_hc = H_e · C^(l-1)     P-D 主机制:  M_pd = P_e · P^(l-1)
 │  H-A 药属性:  M_ha = A_e · Z_A^(l-1)   D-T 病语义:  M_dt = D_e · Z_T^(l-1)
 │  标签节点更新: Z_A ← L2Norm(LeakyReLU(A_n M_ha W_A) + Z_A)（疾病侧同理）
 │  节点级门控:   g_h = σ([M_hc ‖ M_ha] W_g,h^l + b_g,h^l)  ∈ [0,1]^(568×64)
 │               g_d = σ([M_pd ‖ M_dt] W_g,d^l + b_g,d^l)  ∈ [0,1]^(1329×64)
 │  凸组合融合:   F_h^l = g_h ⊙ M_hc + (1-g_h) ⊙ M_ha
 │               F_d^l = g_d ⊙ M_pd + (1-g_d) ⊙ M_dt
 │  归一化:       F_h^l, F_d^l ← L2Norm(·)；C^(l), P^(l) 经反向聚合+残差+L2Norm 更新
 └──────────────────────────────────────────────────────────────────┘
      │                                        │
      ▼                                        ▼
 全局层注意力: α_h = n_layer · softmax(a_h)   α_d = n_layer · softmax(a_d)
 最终节点表示:  E_H = Σ_l α_h[l] · F_h^l      E_D = Σ_l α_d[l] · F_d^l
      │                                        │
      └──────────────┬─────────────────────────┘
                     ▼
        点积解码: z(h,d) = E_H[h] · E_D[d]，ŷ = sigmoid(z(h,d))
                     │
                     ▼
        训练损失: BCE（默认） 或 合法先验 nnPU（pu.setup=on）
```

### 2. 超图传播（双侧同构）

设二部关联矩阵 `H_C ∈ {0,1}^(568×11669)`，定义按关联对方度数归一化的聚合算子：
- `H_e[h,c] = H_C[h,c] / deg(c)`：`H_e · C` 得到每味药对其所有成分表示的**均值聚合**；
- `H_n[c,h] = H_C[h,c] / deg(h)`：`H_n · M_hc` 把药表示回传给成分，供下一层更新。

四个通道均复用这一均值超图卷积，不做任何稠密大矩阵乘法或测试 H-D 边传播：

| 通道 | 关联矩阵 | 节点初始表示 | 说明 |
|---|---|---|---|
| H-C（药←成分） | `H_C`（568×11669） | Morgan 指纹→Tanimoto→自编码器 64 维，前置逐维 sigmoid 自门控 | 主机制证据 |
| P-D（病←靶点） | `P_D`（1329×10933） | 蛋白序列相似度→自编码器 64 维 | 主机制证据 |
| H-A（药←药性标签） | `herb_attr_incidence.txt`（568×207） | 207 个可训练标签节点（Glorot 初始化），逐层残差+L2Norm 更新 | 四气五味/归经/部位/毒性，LLM 补全缺失字段 |
| D-T（病←中医标签） | `disease_attr_incidence.txt`（1329×1185） | 1185 个可训练标签节点，逐层残差+L2Norm 更新 | LLM 受限生成的病名(B)/病机(J)/脏腑(Z) |

### 3. 节点级门控融合（`gate.fusion.setup=on`）

未开门控时为标量加权 `M_hc + β · M_ha`（所有药共享一个 β）。开门控后改为**每味药、每层、每一维独立**的 64 维凸门控：

```
g_h = sigmoid([M_hc ‖ M_ha] · W_g,h^l + b_g,h^l)      # W ∈ R^(128×64)
F_h^l = g_h ⊙ M_hc + (1 - g_h) ⊙ M_ha
```

成分/靶点信息充足的药自动提高 `g_h`（信主机制），分子证据稀疏但药性完整的药则更多依赖属性通道。疾病侧同理（`W_g,d^l ∈ R^(128×64)`）。

### 4. 全局层注意力（`layer.att.setup=on`）

5 层输出不再直接等权求和，而是用药/病各自独立的 5 个可学习 logit 做 softmax 加权（代码中乘 `n_layer` 使初始权重为 1，与等权求和起点一致）：

```
α_h = 5 · softmax(layer_logits_h)    # 初始 α_h = [1,1,1,1,1]
E_H = Σ_{l=1..5} α_h[l] · F_h^l
```

跨种子稳定学到 **L1 提拔（≈1.19 / 1.12）、L3–L4 降权、L5 微升**，说明一跳局部聚合最可靠、深层存在过平滑。

### 5. 训练目标：BCE 与合法先验 nnPU（`pu.setup=on`）

**严格无泄露约定**：
- 冷启动按整味药 5 折切分（`-seed`），测试药的 H-D 关联不参与训练、不参与图传播梯度；
- 训练负样本/测试负样本由 `-negseed 43` 固定（1:1）。nnPU 模式下**忽略训练折内的合成负样本**，只取 `rating > 0` 的已知正例作为 P；
- U 集从 `568 × 1329` 全空间均匀采样（数量为当前批正例数的 `u_ratio` 倍，默认 3），**仅排除训练正例**，不读取测试标签。

**逐折合法先验**（`-pi_mode train_lower_bound`）：

```
pi_lb_fold = n_train_pos / (n_herbs × n_diseases)     # 仅由当前训练折正例计算
π = min(pi_mult × pi_lb_fold, 0.20)                   # 最终配置 pi_mult = 1.25 → π ≈ 0.042–0.044
```

先验不得低于已观测正例比例下界；过小 π（如 0.0056/0.01）会把所有 logit 压到 `logit(π) ≈ -5`。

**nnPU 风险**（`z_p` / `z_u` 按当前批真实正例数 `n_pos` 用 `tf.slice` 动态切分）：

```
R_pos     = mean(softplus(-z_p))
R_pneg    = mean(softplus(z_p))
R_uneg    = mean(softplus(z_u))
R_nnPU    = π · R_pos + max(0, R_uneg - π · R_pneg)
loss      = n_pos · R_nnPU + 0.001 · Σ||W||² + 0.2 · (||E_H||² + ||E_D||²)
```

乘回 `n_pos` 是为了与原版 `reduce_sum(BCE)` 保持相同的任务损失/正则化相对尺度。每折随机数生成器仅初始化一次（`RandomState(42)`），逐 epoch 抽取不同的 U 与正例顺序。

### 6. 模块开关速查

| 配置项 | 作用 | 共享编码器 + nnPU（`HGHDA_cold_pu_lb125.conf`） |
|---|---|---|
| `herb.attrchannel.setup=on` | 开启 H-A 药属性超图通道 | on（两配置相同） |
| `disease.attrchannel.setup=on` | 开启 D-T 疾病中医超图通道 | on（两配置相同） |
| `gate.fusion.setup=on` | 节点级 64 维凸门控替代全局标量 β | on（两配置相同） |
| `layer.att.setup=on` | 五层全局 softmax 层注意力 | on（两配置相同） |
| `pu.setup=on -pi_mode train_lower_bound -pi_mult 1.25 -u_ratio 3` | 合法先验 nnPU 损失与 P/U 采样器 | on；逐药推荐场景去掉此项即为 BCE 版（`HGHDA_cold_layeratt.conf`） |
| `herb.attribute.setup` / `herb.sim.setup` / `ppi.setup` 等 | 已验证无效的注入/kNN/PPI 等消融模块 | off（保留复现） |

## 🚀 安装

创建虚拟环境并安装依赖：

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv/Scripts/activate
pip install -r requirements.txt
```

## 🏃 运行

进入 `src/` 目录，用 `main.py` 加载相应配置：

```bash
cd src
python main.py ./HGHDA_cold.conf       # dataset-evidence，冷启动基线（无属性通道）
python main.py ./HGHDA_cold_layeratt.conf    # 双通道 + 门控 + 层注意力（BCE 主线）
python main.py ./HGHDA_cold_pu_lb125.conf    # 上述编码器 + 合法先验 nnPU（当前最终模型）

# 其他历史对照配置
python main.py ./HGHDA.conf            # dataset-path，标准 5 折交叉验证
python main.py ./HGHDA_std.conf        # dataset-path，标准 5 折（同 HGHDA.conf）
python main.py ./HGHDA_evidence.conf   # dataset-evidence，标准 5 折
python main.py ./HGHDA_cold_attr.conf  # dataset-evidence，冷启动 + multi-hot 属性注入
python main.py ./HGHDA_cold_text.conf  # dataset-evidence，冷启动 + 文本向量注入
python main.py ./HGHDA_cold_llm.conf   # dataset-evidence，冷启动 + LLM 补全向量注入
python main.py ./HGHDA_cold_sim.conf   # dataset-evidence，冷启动 + 属性相似度通道
python main.py ./HGHDA_cold_llmsim.conf # dataset-evidence，冷启动 + LLM 补全图通道
```

注意：本机为 CPU（tensorflow-cpu）环境；不要并行运行两个训练进程。

## 🧪 实验设置与结果

### 实验设置

| 项目 | 设置 |
|---|---|
| 数据集 | `src/dataset-evidence/`（证据增强版：H-D 32,415 条 = 9,588 证据关联 + 22,827 HERB 2.0 官方统计推断） |
| 评估任务 | 冷启动 5 折交叉验证（按 herb 分组；每折测试 108/108/108/108/110 味，训练/测试 herb 严格零重叠） |
| 划分种子 | `-seed` 控制药材折划分（主报告 `-seed 42`，稳健性验证取 42/1/2/3/4） |
| 负样本种子 | `-negseed 43` 固定，测试阴性对逐条一致 |
| 模型 | HGHDA 基座 + 双属性超图通道 + 节点级门控 + 全局层注意力，隐因子 64 维 |
| 训练 | 4 epoch，batch size 2000，学习率 init 0.005 / max 1 |
| 正则化 | regU 0.001，regI 0.001，regB 0.2，regS 0.2 |
| 训练目标 | 原版 BCE（1:1 负采样）或合法先验 nnPU（P=训练正例，U=全集均匀采样，π 逐折由训练正例下界计算） |
| 预训练输入 | 成分/靶点 64 维自编码器 embedding（见"预训练 embedding"一节） |
| 环境 | Python 3.9，TensorFlow-CPU 2.6.2，Windows |
| 运行命令 | `cd src && python main.py ./HGHDA_cold_pu_lb125.conf` |

### 实验结果（dataset-evidence 冷启动，2026-11-26 早期运行归档）

> **历史说明**：以下为早期未固定负采样种子的基线记录（AUROC 在 0.718~0.731 间波动）。
> 当前所有正式对照均已固定 `-negseed 43` 与 `-seed`，请以"主结果"一节为准。

5 折平均：

| 指标 | 值 |
|---|---|
| **AUROC** | **0.7312** |
| **AUPRC** | **0.6905** |
| Precision@0.5 | 0.7088 |
| Recall@0.5 | 0.5159 |
| F1@0.5 | 0.5946 |
| Best F1 | 0.7210 |

各折明细（每折均验证训练/测试 herb 无重叠）：

| 折 | 测试 herb 数 | AUROC | AUPRC | F1@0.5 | Best F1 |
|---|---|---|---|---|---|
| 1 | 108 | 0.6672 | 0.6445 | 0.5135 | 0.6942 |
| 2 | 108 | 0.7628 | 0.7011 | 0.6147 | 0.7102 |
| 3 | 108 | 0.7864 | 0.7154 | 0.6894 | 0.7620 |
| 4 | 108 | 0.7291 | 0.7101 | 0.5628 | 0.7108 |
| 5 | 110 | 0.7103 | 0.6813 | 0.5927 | 0.7278 |

运行时长约 210 秒（CPU）。结果文件：`src/results/HGHDA@<时间戳>-5-fold-cv.txt`，各折 herb/disease embedding 同目录输出。

说明：
- 各折 AUROC 波动（0.667~0.786）来自冷启动 herb 难度差异，属正常现象
- 每折测试集正负样本数略有差异（+489 ~ -762）是全局负采样（非按 herb 分层）所致，不影响排序类指标
- 固定种子保证折划分可复现；负采样与权重初始化仍有随机性，重跑指标会有小幅波动

## 🛠️ 配置说明

模型通过 `src/` 下的 `.conf` 文件配置：

- `datapath`：H_D 数据文件路径
- `dataset.setup`：数据集目录（见上节）
- `ratings.setup`：列映射，默认 `-columns 0 1 2`（herb, disease, rating）
- `evaluation.setup`：交叉验证折数，`-cv 5` 标准 5 折；`-cv 5 -cold` 冷启动 5 折；`-seed` 分折种子；`-negseed` 负采样种子
- `num.factors`：隐因子维度（默认 64）
- `num.max.epoch`：最大训练轮数（默认 4）
- `herb.attrchannel.setup=on -file herb_attr_incidence.txt`：药属性节点超图通道
- `disease.attrchannel.setup=on -file disease_attr_incidence.txt`：疾病中医病机节点超图通道
- `gate.fusion.setup=on`：节点级 64 维门控融合（替代全局标量 β）
- `layer.att.setup=on`：五层全局层注意力
- `pu.setup=on -pi_mode train_lower_bound -pi_mult 1.25 -u_ratio 3`：合法先验 nnPU 训练损失与采样器（不加 `pu.setup` 时退化为原版 BCE）
- `output.setup`：结果输出目录

## 🚄 Benchmarks

1. 对比算法基线代码链接：
   - BiGI：https://github.com/caojiangxia/BiGI
   - SMGCL：https://github.com/Jcmorz/SMGCL
   - MilGNet：https://github.com/gu-yaowen/MilGNet
   - LHGCE：https://github.com/shahinghasemi/LHGCE
   - HGNNLDA：https://github.com/dayunliu/HGNNLDA/tree/main
2. HTInet 为简单复现，使用 herb-component、component-target、target-disease 关联数据实验；SMGCL 使用有效成分相似度（成分→药）与靶点相似度（靶点→疾病）作为输入。
3. 上述算法的参数采用论文推荐默认值，或与 HGHDA 相同/相近的设置。

原始 TCM-suite 数据：https://zenodo.org/records/10432947

## ⚖️ License

本项目代码基于 MIT License 发布。
