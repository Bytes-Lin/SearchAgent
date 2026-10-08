# Search Agent 架构与评测说明文档 v1.2

> 本文档用于指导 Codex 实现 Search Agent 的基础系统、搜索流程与评测模块。  
> 本文档**不包含强化学习奖励函数设计**，重点说明 Agent 搜索流程、工具设计与评测方法。

---

## 1. 项目目标

本项目构建一个支持原生 Tool Calling 的 Search Agent，用于处理两类任务：

- **Local Search**：在本地知识库中进行检索，主要对应 SQuAD、HotpotQA。
- **Web Search**：在模拟 Web 搜索环境中进行检索，主要对应 ChronoQA、FreshQA。

Agent 的核心能力包括：

1. 判断应该使用本地搜索还是 Web 搜索；
2. 生成有效的搜索 query；
3. 根据检索结果决定是否继续搜索；
4. 在单步或多步搜索后输出最终答案。

---

## 2. Agent 架构图

下图为当前 Agent 的整体架构示意图：

![Search Agent Architecture](./search_agent_architecture_v1_2.png)

> 说明：图中右侧 Reward 区域已移除；本文档只保留搜索流程与评测内容。图中 Evaluation 区域用于展示主要评测维度。

---

## 3. Agent 的工具设计

当前系统包含 **两个核心检索工具**，并可加入少量**干扰工具**（如天气查询、日期查询等）用于测试模型的工具选择能力。

### 3.1 `search_local(query)`

用于本地检索。

- 面向统一构建的 Local Corpus；
- 底层可采用向量检索 / RAG；
- 返回 Top-K 本地文档结果；
- 主要服务于 SQuAD、HotpotQA。

**返回结果建议统一为：**

```json
{
  "query": "...",
  "results": [
    {
      "doc_id": "local_000001",
      "title": "...",
      "text": "..."
    }
  ]
}
```

### 3.2 `search_web(query)`

用于模拟 Web 搜索。

- 面向统一构建的 Web Corpus；
- 用于多轮检索与证据聚合；
- 返回 Top-K 网页结果；
- 主要服务于 ChronoQA、FreshQA。

**返回结果建议统一为：**

```json
{
  "query": "...",
  "results": [
    {
      "doc_id": "web_000001",
      "title": "...",
      "url": "https://...",
      "text": "..."
    }
  ]
}
```

---

## 4. 搜索流程说明

### 4.1 输入问题

系统接收用户问题（Question），然后交给 Agent。

对于 ChronoQA 这类含时间上下文的数据，问题构造建议使用：

```text
当前日期：<question_date>

问题：<question>
```

用于帮助模型正确解释“今年 / 去年 / 当时”等相对时间表达。

### 4.2 判断搜索模式

Agent 根据任务设置进入两种模式之一：

- **Local 模式**：进入本地搜索；
- **Web 模式**：进入网页搜索。

通常可以按数据来源决定模式：

- SQuAD、HotpotQA → Local
- ChronoQA、FreshQA → Web

### 4.3 Local Search 流程

1. Agent 调用 `search_local(query)`；
2. 本地检索器从 Local Corpus 中返回 Top-K 文档；
3. Agent 判断当前证据是否足够回答问题；
4. 若证据不足且仍需要继续搜索，则改写 query 后继续检索；
5. 若证据充分，则输出最终答案；
6. 若本地证据明显不足，也可切换到 Web Search。

说明：

- SQuAD 主要承担 **single-hop / single-step** 本地检索；
- HotpotQA 主要承担 **multi-hop / multi-step** 本地检索；
- Local Search 的多步能力主要体现在：Agent 是否能根据上一轮结果改写 query 并继续找到后续证据。

### 4.4 Web Search 流程

1. Agent 调用 `search_web(query)`；
2. Web 检索器从 Web Corpus 中返回 Top-K 网页结果；
3. Agent 判断当前结果是否足够回答问题；
4. 若仍缺少信息，则继续进行下一轮搜索；
5. 若信息充分，则输出最终答案。

说明：

- ChronoQA 主要承担 **模拟 Web Search 训练**；
- FreshQA 主要承担 **Web 泛化与时效性测试**；
- Web Search 的关键能力是多轮搜索、结果聚合和复杂问题求解。

### 4.5 最终答案与轨迹记录

当 Agent 认为证据充分或达到搜索预算上限后，输出最终答案。

建议系统记录完整轨迹：

- 用户问题；
- 每一步工具调用；
- 每一步工具返回；
- 最终答案；
- 步数与 token 消耗。

这些信息将用于后续评测与分析。

---

## 5. 评测总体原则

评测时不只看答案是否正确，还要分析 Agent 的搜索行为是否合理。

因此建议将评测拆分为以下几个维度：

1. **Answer Quality（答案质量）**
2. **Tool Use（工具使用）**
3. **Task Step（任务步长 / 搜索步数）**
4. **Token Usage（Token 消耗）**
5. **Evidence Acquisition（证据获取情况，可选补充诊断）**

---

## 6. 评测维度说明

### 6.1 Eval 1：Answer Quality

这是主指标，用于衡量 Agent 是否回答正确。

#### 对 SQuAD / HotpotQA

建议使用：

- Normalized Exact Match（EM）
- Token-level F1

#### 对 FreshQA / ChronoQA

建议使用：

- 多参考答案匹配；
- 必要时可加入语义一致性评测；
- FreshQA 要保留多个可接受答案；
- ChronoQA 需要结合时间上下文判断答案是否正确。

最终输出建议至少包含：

- Overall Accuracy / EM
- F1
- 分数据集结果
- 分单跳 / 多跳结果

---

### 6.2 Eval 2：Tool Use

该指标关注 Agent 是否正确使用搜索工具。

建议统计：

- 是否调用了正确类型的工具（Local / Web）；
- 工具调用次数；
- 是否出现无意义重复调用；
- query 是否为空或明显异常；
- 是否完成了多轮有效检索。

可输出指标包括：

- Tool Validity Rate
- Avg Tool Calls
- Repeated Query Rate
- Query Non-empty Rate

这个维度主要用于分析：模型是否真的学会了“搜索”，而不是只在语言层面生成答案。

---

### 6.3 Eval 3：Task Step

该指标衡量任务完成步长，即完成一个问题平均需要多少搜索步骤。

建议统计：

- 平均搜索轮数；
- 成功样本平均步数；
- 失败样本平均步数；
- 单跳任务平均步数；
- 多跳任务平均步数。

重点不是“越短越好”，而是：

- 单跳任务是否能够较快停止；
- 多跳任务是否愿意继续搜索而不是过早停止。

建议至少输出：

- Avg Search Steps
- Avg Successful Steps
- Avg Failed Steps

---

### 6.4 Eval 4：Token Usage

该指标用于衡量计算开销和推理效率。

建议统计：

- 每题平均生成 token 数；
- 每题平均 observation token 数；
- 总 token 消耗；
- 单跳 / 多跳任务的 token 差异；
- Local / Web 搜索任务的 token 差异。

建议区分：

- **Generated Tokens**：模型自己生成的 token；
- **Observation Tokens**：工具返回内容带来的 token；
- **Total Tokens**：两者总和。

---

### 6.5 Eval 5：Evidence Acquisition（可选）

这是补充评测项，用于分析 Agent 是否真正找到了需要的证据。

#### 对 HotpotQA

HotpotQA 提供 supporting facts，因此可以额外统计：

- Evidence Recall；
- All-Evidence Recall；
- Supporting Fact Coverage。

#### 对 ChronoQA / FreshQA

如果统一 Web Corpus 中保留了 gold evidence 对应的文档 ID，也可以做轻量诊断：

- Gold Evidence Retrieved or Not
- Relevant Document Hit@K

注意：

- 这些指标主要用于分析，不一定作为主 leaderboard 指标；
- 对 FreshQA 这类开放域问题，可用性通常弱于 HotpotQA，因此允许只做辅助记录。

---

## 7. 结果汇总方式

建议最终报告至少按以下维度汇总结果：

### 7.1 按数据集汇总

- SQuAD
- HotpotQA
- ChronoQA
- FreshQA

### 7.2 按任务类型汇总

- Local single-hop
- Local multi-hop
- Web single-hop / single-evidence
- Web multi-hop / multi-evidence

### 7.3 按系统版本汇总

后续可用于比较不同模型或不同训练阶段下的 Agent 系统效果。

建议统一输出如下结构：

| System | Dataset | Accuracy | F1 | Avg Tool Calls | Avg Steps | Avg Tokens |
|---|---|---:|---:|---:|---:|---:|

如果实现了证据诊断，再附加：

| System | Dataset | Evidence Recall | All-Evidence Recall |
|---|---:|---:|

---

## 8. Codex 实现建议

Codex 在实现时建议重点完成以下模块：

1. **统一工具接口**
   - `search_local(query)`
   - `search_web(query)`
   - 可选干扰工具（如天气、日期）

2. **统一 Agent 运行日志**
   - 问题
   - 工具调用
   - 工具返回
   - 最终答案
   - 搜索步数
   - token 使用量

3. **统一评测器**
   - Answer Quality
   - Tool Use
   - Task Step
   - Token Usage
   - 可选的 Evidence Acquisition

4. **统一评测输出文件**
   - 每题明细结果
   - 每个数据集统计结果
   - Overall summary

---

## 9. 当前版本边界

本说明文档是 **v1.2 简版实现说明**，主要服务于第一版工程实现。

当前不展开以下内容：

- 强化学习奖励函数实现；
- 具体训练框架细节；
- 后续蒸馏训练细节；
- 更复杂的网页后端切换机制。

当前阶段优先目标是：

> **让 Search Agent 跑通统一搜索流程，并建立稳定、可重复的评测管线。**

