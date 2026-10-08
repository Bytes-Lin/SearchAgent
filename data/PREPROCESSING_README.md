# Search Agent 数据预处理

## 文件

- `preprocess_search_agent.py`：四数据集统一预处理 CLI。
- `preprocessing_config.yaml`：输入路径、配额、随机种子和 Web 语料策略。

所有相对路径都相对于 YAML 所在目录解析。原始数据只读，脚本不会改写 `origin/`。

## 预处理依赖

```bash
pip install pyarrow pyyaml tqdm
```

## 运行

```bash
python data/preprocess_search_agent.py --config data/preprocessing_config.yaml
```

已存在非空输出目录时脚本默认拒绝覆盖。确认需要替换本脚本管理的输出文件时，使用：

```bash
python data/preprocess_search_agent.py \
  --config data/preprocessing_config.yaml \
  --overwrite
```

禁用进度条：

```bash
python data/preprocess_search_agent.py \
  --config data/preprocessing_config.yaml \
  --no-progress
```

## 输出

```text
data/processed/
  episodes/{train,dev,test}.jsonl
  labels/{train,dev,test}.jsonl
  corpus/local_documents.jsonl
  corpus/web_documents.jsonl
  reports/manifest.json
  reports/counts.json
  reports/quality.json
  reports/leakage.json
  reports/quarantine.jsonl
  config_resolved.yaml
```

脚本先校验和去重，再分组、抽样、生成语料与稳定文档 ID。硬异常会写入 `quarantine.jsonl`，不进入采样候选池。当分组隔离导致无法精确满足配额时，`counts.json` 会如实报告 `shortfall`。

## Local Corpus 向量化

向量化脚本使用 `Qwen/Qwen3-Embedding-0.6B` 和 ChromaDB，读取
`processed/corpus/local_documents.jsonl`，默认将持久化数据库写入
`processed/chroma/`。Chroma ID 与 corpus `doc_id` 完全一致。

额外依赖：

```bash
pip install chromadb torch "transformers>=4.51.0" pyyaml tqdm
```

首次构建：

```bash
CUDA_VISIBLE_DEVICES=2 python data/build_local_vector_db.py \
  --config data/local_embedding_config.yaml
```

显式重建 Local collection：

```bash
CUDA_VISIBLE_DEVICES=2 python data/build_local_vector_db.py \
  --config data/local_embedding_config.yaml \
  --rebuild
```

脚本默认使用 `collection.upsert()`，相同 `doc_id` 会被更新。如果语料已删除
某些文档或更换了 embedding 模型，应使用 `--rebuild` 先删除并重建
目标 Local collection，避免保留旧记录。

向量化约定与 `utils/tools.py` 一致：

- 文档仅对 `text` 字段编码，不添加 query instruction；
- 使用 last-token pooling；
- 写入 Chroma 前执行 L2 归一化；
- collection 使用 cosine distance；
- `doc_id` 作为 Chroma ID，标题作为 metadata，原始段落作为 Chroma document。
