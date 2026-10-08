# Search Agent 四数据集预处理规范

**版本：v2.1｜2026-09-21**  
**范围：**仅实现 SQuAD 1.1、HotpotQA `distractor`、ChronoQA、FreshQA 的格式适配、轻量清洗、抽样划分和检索语料导出；**不实现 Agent、GRPO/OPD、embedding、索引或搜索服务**。原始数据只读。遵循“模型任务、私有标签、检索文档分离”。

## 1. 固定配额与数据来源

下表是**项目抽样目标**，非官方全量分布。`single/multi` 是统计桶，不表示搜索调用次数；ChronoQA 仅以单/多**证据文档**作代理标签，不能称为已验证的推理跳数。

| 数据集 | 场景 | Train single/multi | Dev single/multi | Test single/multi | 总计 |
|---|---|---:|---:|---:|---:|
| SQuAD 1.1 | Local | 400 / 0 | 40 / 0 | 110 / 0 | 550 |
| HotpotQA distractor | Local | 0 / 500 | 0 / 60 | 0 / 140 | 700 |
| ChronoQA | 模拟 Web | 440 / 260 | 38 / 22 | 95 / 55 | 910 |
| FreshQA | 模拟 Web | 0 / 0 | 30 / 10 | 60 / 40 | 140 |
| **合计** | | **1,600** | **200** | **500** | **2,300** |

- Local 总计 1,250，Web 总计 1,050；训练中 Local 900、Web 700。
- **来源限制：** SQuAD、HotpotQA 从官方 Train 抽项目 Train，从官方 Validation 分组抽项目 Dev/Test；FreshQA 从原始 DEV 抽项目 Dev，从原始 TEST 抽项目 Test，**Train=0**；ChronoQA 自定义分组划分。不得跨官方 split 借题。
- 先清洗、去重、分组，再固定种子 `42` 分层抽样。HotpotQA 尽量兼顾 `bridge/comparison`、`level`；ChronoQA 兼顾时间题型；FreshQA 在 `num_hops` 配额内兼顾 `fact_type`、`false_premise`。真实可用条数不足时报告 `target/actual/shortfall`，不得复制样本或牺牲隔离凑整数。

## 2. 输入审计：先确认实际文件结构

输入路径通过配置传入，可接受官方 JSON、HF Dataset/Parquet（适用时）和 FreshQA CSV；不要写死名称。首次执行必须输出每份文件的**实际文件名、行数、字段及类型、官方 split、原始文件 SHA256** 到 `reports/manifest.json`。**SHA256 仅用于原始文件版本与完整性；不用于文档 ID、文档去重或 Episode ID。**

下面为已知格式及字段映射；如果下载内容与示例不符，先打印真实列名和 1 条脱敏结构样本，更新对应 adapter；关键字段缺失不能静默跳过。原始文件保持不变，未使用的原始列记录在 manifest 的 `unmapped_columns`，防止重要信息被无意丢弃。

### 2.1 SQuAD 1.1：问题嵌在文章段落中

官方 JSON 路径：`data[] → {title, paragraphs[]} → {context, qas[]} → {id, question, answers:[{text,answer_start}]}`；HF/Parquet 通常已展平为单条 QA：

```json
{"id":"squad_id","title":"Article","context":"Full paragraph...","question":"...","answers":{"text":["answer"],"answer_start":[12]}}
```

| 原始数据 | 转换及校验 |
|---|---|
| `id`, `question` | `episode_id="squad:" + id`；`question` 原样保留；只把问题交给模型。 |
| `answers` | 兼容官方 list-of-objects 和 HF dict-of-lists；**保留全部非空答案**到私有 `gold_answers`，`answer_start` 与文本逐项对应。检查 `context[start:start+len(text)] == text`，失败记异常，不能无声修正偏移。 |
| `title`, `context` | 每个 context 构造一个 Local 检索段落；保存其 `doc_id` 至私有证据标签。不能把 context 拼入 prompt。 |

同一文章/段落内的多个问题应作为划分组，检查 Train/Dev/Test 之间的文章、段落及近重复问句交叉。

### 2.2 HotpotQA distractor：多段落 + 句子级证据

官方 JSON 单条样本使用 `_id`、`context=[[title,[sentence...]],...]`、`supporting_facts=[[title,sent_id],...]`；HF 版本通常是 `id`、`context={title:[...],sentences:[[...],...]}`、`supporting_facts={title:[...],sent_id:[...]}`。额外含 `question,answer,type,level`。

```json
{"id":"hotpot_id","question":"...","answer":"...","type":"bridge","level":"medium","context":{"title":["A","B"],"sentences":[["A0","A1"],["B0"]]},"supporting_facts":{"title":["A","B"],"sent_id":[1,0]}}
```

| 原始数据 | 转换及校验 |
|---|---|
| `id`/`_id`, `question`, `answer` | `episode_id="hotpotqa:" + 原ID`；答案存私有 `gold_answers=[answer]`。`yes/no` 等答案按原值保留。 |
| `context` | 同时解析官方/HF 两种结构；`title[i]` 与 `sentences[i]` 一一对应。**一个段落作为一个 Local 文档**，保存全文 `text` 及 `sentences[]`（原始顺序），便于整段向量化与后续 RAG。包含干扰段落，不建立每题专属检索库。 |
| `supporting_facts` | 按 title 定位该题对应段落，验证 `sent_id` 为有效的从 0 开始的句子索引；聚合到私有 `gold_evidence=[{doc_id,sent_ids}]`，不能交给 Agent。标题不能唯一定位时记异常。 |
| `type`,`level` | 保存在标签 `metadata` 中，用于抽样与评测统计。 |

### 2.3 ChronoQA：时间问题 + 对齐的证据片段/URL

优先 JSON 数组 `chronoqa.json`，CSV 备用；CSV 中列表须安全解析（JSON 或可信字面量解析，禁止 `eval`）。核对以下**实际存在的**字段，不假设文件里一定有原始 ID：

```json
{"question":"...","question_date":"2024-10-30","answer":"...","reference_document_count":"multiple","golden_chunks":["passage A","passage B"],"golden_chunks_urls":["https://.../a","https://.../b"],"temporal_type":"aggregate","temporal_expression_type":"explicit","temporal_scope":"long-term","temporal_granularity":"day","answer_type":"entity"}
```

| 原始数据 | 转换及校验 |
|---|---|
| `question`, `answer` | 原文保留；答案存私有 `gold_answers`。无可信 ID 时 `episode_id="chronoqa:<输入文件标识>:<原始行号>"`；同一次构建须全局唯一。 |
| `question_date` | 解析有效日期 → Episode 的 `reference_date`；日期为空/无效时标记异常，不伪造。**仅此日期用于未来 Prompt：`当前日期：<reference_date>\n\n问题：<question>`**，不是程序实际运行日期。 |
| `reference_document_count` | 明确 `single`→`task_bucket=single`、`multiple`→`multi`；存私有 `hop_label_kind="evidence_count_proxy"` 及原值；不能靠 chunk 数推断未提供的标签。 |
| `golden_chunks`、`golden_chunks_urls` | 检查数组类型、长度及同下标对应；内容和 URL 都只进私有证据。URL 不保证网页仍可访问，chunk 不等于全文。缺失/错位要标记和报告，不得填造。 |
| `temporal_type`, `temporal_expression_type`, `temporal_scope`, `temporal_granularity`, `answer_type` | 保留到私有 `metadata`（`answer_type` 也可放该处），供分层和诊断；不进入 Prompt。 |

### 2.4 FreshQA：CSV + 多参考答案

锁定下载快照，使用 `utf-8-sig` CSV reader，正确处理引号和单元格内换行。实际列名优先；常见列：`question`、`answer_0...answer_N`、`split`、`num_hops`、`fact_type`、`false_premise`（也检查变体 `false_prem`）、`effective_year`、`next_review`、`source`，`id` 可能缺失。

| 原始数据 | 转换及校验 |
|---|---|
| `id`（可选）、`question` | 有 ID 用 `freshqa:<原ID>`；无 ID 用 `freshqa:<快照文件标识>:<原始行号>`；保持问题原文。 |
| 所有 `answer_\d+` 列 | 按数字后缀排序收集**全部非空、非 NaN** 答案，保留语义不同的有效答案；顺序去重存私有 `gold_answers[]`。不得只读 `answer_0`。 |
| `split`, `num_hops` | 显式识别 DEV/TEST 和 `one-hop/multi-hop`；原值写私有元信息；未知值隔离并报告，不自行猜测。 |
| `fact_type`, `false_premise` / `false_prem`, `effective_year`, `next_review` | 事实类别及真假标记原意保留；年份、复核字段不强行转精确日期。**不能用 `effective_year` 编造 `reference_date`。** |
| `source` | 保留原始来源字符串；能提取 URL 时写入私有 `gold_evidence`，但 URL 不是网页正文或标准搜索轨迹。 |

## 3. 统一输出：精简为 3 类 JSONL

```text
data/processed/
  episodes/{train,dev,test}.jsonl       # Agent 可见任务
  labels/{train,dev,test}.jsonl         # 仅 sampler / reward / evaluator 使用
  corpus/local_documents.jsonl         # 统一 Local 文档，供向量化和 RAG
  corpus/web_documents.jsonl           # 固定网页/证据片段模拟语料
  reports/{manifest,counts,quality,leakage}.json
  reports/quarantine.jsonl
  config_resolved.yaml
```

### A. Episode：只保留 4 个字段

```json
{"episode_id":"chronoqa:json:000001","question":"...","mode":"web","reference_date":"2024-10-30"}
```

必需字段：`episode_id, question, mode, reference_date`。`mode=local` 用于 SQuAD/HotpotQA；`mode=web` 用于 FreshQA/ChronoQA；无参考日期写 `null`。**模型实际只接收 `question`、允许的工具和非空的 `reference_date`；`episode_id` 只用于关联，不显示给模型。** 不将原始数据集名称、hop 标签、答案、URL 或全文放入 prompt。`auto` 不在数据层伪造新类别。

### B. Label：保持必要的评测和抽样字段

```json
{"episode_id":"hotpotqa:example","dataset":"hotpotqa","source_split":"validation","task_bucket":"multi","gold_answers":["..."],"gold_evidence":[{"doc_id":"local_000123","sent_ids":[1,3]}],"metadata":{"type":"bridge","level":"medium","hop_label_kind":"dataset_task"}}
```

统一必需字段：`episode_id, dataset, source_split, task_bucket, gold_answers, gold_evidence, metadata`。`gold_evidence` 可为空数组；SQuAD 存 `{doc_id,answer_spans}`，HotpotQA 存 `{doc_id,sent_ids}`，ChronoQA 存 `{doc_id|null,url,text}`，FreshQA 可存 `{url}`。`metadata` **只保留实际有用且非重复的原始字段**：HotpotQA `type/level`；ChronoQA 时间题型、`reference_document_count`、`hop_label_kind`；FreshQA `num_hops/fact_type/false_premise/effective_year/next_review/source_raw`。原始全字段仍可从只读 raw 追溯，无须把整个原始记录复制到 Label。SQuAD 训练答案 span 校验结果可记录到质检报告，不强制扩展每条 Label。

### C. Corpus：面向统一检索器的最小文档结构

本地示例：

```json
{"doc_id":"local_000123","title":"Article A","text":"Sentence 0. Sentence 1.","sentences":["Sentence 0.","Sentence 1."]}
```

Web 示例：

```json
{"doc_id":"web_000456","title":"Article title","text":"Actual captured page text...","url":"https://example.org/article","published_at":null,"content_kind":"full_page"}
```

- Local：`doc_id,title,text` 必需；HotpotQA 的 `sentences[]` 必需以支持句级证据映射，SQuAD 可不写 `sentences`。每个 SQuAD context / HotpotQA 段落各为一个向量化单元；统一 `text` 作为 embedding 输入，`title` 可由检索器自行拼接；**不在预处理阶段产生 embedding**。
- Web：`doc_id,title,text,url,published_at,content_kind`；缺标题/日期可为 `null`，**没有真实正文时不能生成虚构正文**。`content_kind` 区分 `full_page` 与 `gold_excerpt_proxy`。供 `search_web(query)` 后续在一个共享索引中返回 Top-K 文档/摘要；URL 是普通检索结果信息，不是 prompt 中的标准答案 URL。
- **文档 ID 不使用 SHA256。** 对文档做轻量规范化（空白、标题、URL 等），以内存字典用规范化 `(title,text)` 或 `(url,text)` 做**精确去重**；稳定排序后顺序编号 `local_000001` / `web_000001`。同标题不同正文不得误合并；同一文档被多题引用需映射至同一 ID；重跑相同 raw + 配置 + seed 应得到相同 ID。必要时在文档中添加可选 `source_refs` 追溯原始文件/行号，不单独生成冗余 provenance 文件。不同表达的近重复只报告，不强制自动合并。

## 4. 模拟 Web 的边界（简要）

FreshQA 的 `source` 与 ChronoQA 的 `golden_chunks_urls` 是**私有来源线索，不是自动返回给模型的目标 URL**。优先使用本地已提供、合法可用的文章正文/固定网页快照建 `web_documents`。ChronoQA 的 `golden_chunks` 只是标准证据片段；FreshQA 通常只有来源链接，未必有正文：都不能假装为已抓取完整网页。

如无法获取完整网页，允许显式配置 `web_corpus_policy: evidence_passage_simulation`：把**所有候选题的证据片段**汇入同一个全局共享语料（须有干扰文档），标记 `content_kind="gold_excerpt_proxy"`，并单独报告为“证据片段模拟搜索”；**默认不得将仅在私有 Label 中的 gold chunk 直接用于 full-page 实验**。缺正文/缺证据记录 `evidence_status` 及数量；不要因为验证/测试模型答错而删除问题。构造索引时不按 `episode_id`、`dataset` 或 gold URL 查表，所有样本在同一 Web 搜索语料中依 query 检索。此阶段只导出文档，不实现爬虫及搜索工具。

## 5. 清洗、拆分和验收

**执行顺序：**输入字段审计 → 解析与校验 → 空值/重复问题清理 → 依据文章、相同问题、新闻事件/证据 URL 等分组 → 固定种子分层抽样 → 汇总共享语料 → 映射文档 ID → 生成质检报告。

### 5.1 采样前有效性标记

每条解析后的原始记录在进入分组和抽样前，必须先生成内部校验状态：

- `sampling_eligible: true|false`：是否可进入抽样候选池；
- `exclusion_reasons: string[]`：不可采样原因，使用稳定的机器可读枚举值；
- `normalizations: string[]`：已执行但不影响样本语义的可确定修复。

这些字段只用于预处理内部和质检报告，不进入 Episode。`sampling_eligible=false` 的记录写入 `reports/quarantine.jsonl`，并在正式抽样前从候选池排除。配额的 `actual/shortfall` 仅根据有效候选池计算，不得用异常记录补足配额。

**必须排除的硬异常：**

- 通用：缺失问题、无合法答案、关键字段类型错误、无法解析的结构；
- SQuAD：答案文本与 `answer_start` 不配对，或任一 span 越界/与原始 context 不一致；
- HotpotQA：`context` 平行数组错位、supporting title 缺失或不唯一、`sent_id` 越界；
- ChronoQA：`question_date` 无法确定性解析、chunk/URL 非数组或长度错位、空 chunk/URL、`reference_document_count=multiple` 但可用证据片段少于 2；
- FreshQA：未知 `split`/`num_hops`、没有任何合法 `answer_N`、或 `source` 中没有可解析 URL。

**不应作为硬异常的情况：**

- 可无歧义标准化的日期，例如 `2024-6-15` 转为 `2024-06-15`，记录 normalization 后仍可采样；
- SQuAD 多个标注者给出相同答案，依然保留全部非空原始标注；
- HotpotQA 的 context 数量不等于 10，只要平行结构和证据映射合法即可采样。

完全重复记录先做确定性去重，仅保留稳定排序后的第一条，其余记入 quarantine 并标记 `duplicate_record`。问题相同但日期、上下文或证据不同的记录不直接删除，但必须放入同一划分组，避免跨 Train/Dev/Test 泄漏。

**当前原始快照的已知异常基线（正式 CLI 必须重新检测，不使用手工黑名单）：**

- SQuAD：未发现无效 span；
- HotpotQA distractor：Train 22 个、Validation 1 个 supporting fact 的 `sent_id` 越界；
- ChronoQA：67 个未补零日期和 1 个本地化日期可确定性规范化；1 个无法解析日期；14 条 multiple 记录的证据片段少于 2；另有 2 条完全重复的多余记录；
- FreshQA：2 条 `source=N/A`，无可解析 URL。

- 无问题、无合法标准答案、坏结构、完全缺失可用证据线索的记录隔离到 `quarantine.jsonl`，标记原因。仅缺少网页完整正文，但仍有合法 URL 或证据片段的 QA 可保留并标记，不将 URL 伪装成正文。未解析原始列列入 manifest。不要基于模型是否答对来筛选。
- SQuAD 侧重文章/段落隔离；HotpotQA 重点检查重复问题、相同证据组合及 supporting fact 映射，不要求所有高频标题绝对不交叉；ChronoQA 尽量按同一新闻事件/相关 URL 组划分；FreshQA 严守 DEV/TEST。记录无法消除的潜在交叉，不虚报零泄漏。
- 输出 `counts.json`：每数据集 × train/dev/test × single/multi 的 `target/actual/shortfall`，以及 Local/Web 汇总；`quality.json`：答案、span、sentence ID、URL/chunk 对齐、Web 正文/片段/缺失数量；`leakage.json`：跨集合重复 ID/问题及疑似事件、文档重叠。
- 验收：Episode 与 Label 通过 ID **一一匹配**；模型输入字段白名单测试通过；Local 全文和 Hotpot 句子可直接用于 RAG/证据定位；Web 不发生逐题 gold URL 定向返回；各类原始字段无静默丢失；相同输入和配置重跑输出一致。配额不满足时如实输出缺口并保留有效数据。

**Codex 交付：**一个 CLI 预处理脚本、一份可编辑 YAML 配置、最小 README（命令及输入布局）、上述 JSONL 和报告，以及覆盖四种原始格式、字段缺失、配额不足和稳定 ID 的小型测试。

**格式参考：**[SQuAD](https://huggingface.co/datasets/rajpurkar/squad) · [HotpotQA](https://github.com/hotpotqa/hotpot) · [ChronoQA](https://github.com/czy1999/ChronoQA) · [FreshQA](https://github.com/freshllms/freshqa)。以上示例均为结构示意；本地下载文件的实际 schema 优先。
