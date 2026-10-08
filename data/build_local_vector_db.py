#!/usr/bin/env python3
"""Vectorize the processed local corpus and store it in ChromaDB.

Core data flow:

1. Read ``processed/corpus/local_documents.jsonl``.
2. Encode each document's ``text`` with Qwen3-Embedding-0.6B.
3. Apply last-token pooling and L2 normalization.
4. Upsert ``doc_id``, text, title metadata, and embedding into ChromaDB.

All relative paths in the YAML config are resolved from the config directory.
"""

from __future__ import annotations

import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import chromadb
import torch
import torch.nn.functional as F
import yaml
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


@dataclass(frozen=True)
class Settings:
    """Resolved runtime parameters loaded from the YAML file."""

    corpus_path: Path
    database_path: Path
    collection_name: str
    model_name: str
    cache_dir: Path | None
    device: str
    dtype: str
    max_length: int
    batch_size: int
    distance: str
    show_progress: bool


def resolve_path(value: str, base_dir: Path) -> Path:
    """Resolve a config path relative to the YAML file, not the shell cwd."""

    path = Path(value)
    return (base_dir / path).resolve() if not path.is_absolute() else path.resolve()


def load_settings(config_path: Path, no_progress: bool) -> Settings:
    """Load and minimally validate vectorization parameters."""

    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("The YAML root must be a mapping")

    embedding = config.get("embedding")
    chroma = config.get("chroma")
    if not isinstance(embedding, dict) or not isinstance(chroma, dict):
        raise ValueError("Config must contain embedding and chroma mappings")

    base_dir = config_path.parent
    corpus_path = resolve_path(str(config["input_corpus"]), base_dir)
    database_path = resolve_path(str(config["database_path"]), base_dir)
    cache_value = embedding.get("cache_dir")
    cache_dir = resolve_path(str(cache_value), base_dir) if cache_value else None

    max_length = int(embedding.get("max_length", 8192))
    batch_size = int(embedding.get("batch_size", 16))
    if max_length < 1 or batch_size < 1:
        raise ValueError("max_length and batch_size must be positive")
    if not corpus_path.is_file():
        raise FileNotFoundError(f"Local corpus does not exist: {corpus_path}")

    dtype = str(embedding.get("dtype", "float16"))
    if dtype not in {"float16", "bfloat16", "float32"}:
        raise ValueError("dtype must be float16, bfloat16, or float32")
    distance = str(chroma.get("distance", "cosine"))
    if distance not in {"cosine", "l2", "ip"}:
        raise ValueError("distance must be cosine, l2, or ip")

    return Settings(
        corpus_path=corpus_path,
        database_path=database_path,
        collection_name=str(config.get("collection_name", "local_documents")),
        model_name=str(embedding.get("model_name", "Qwen/Qwen3-Embedding-0.6B")),
        cache_dir=cache_dir,
        device=str(embedding.get("device", "cuda:0")),
        dtype=dtype,
        max_length=max_length,
        batch_size=batch_size,
        distance=distance,
        show_progress=bool(config.get("progress", True)) and not no_progress,
    )


def read_documents(path: Path) -> Iterator[dict[str, Any]]:
    """Stream and validate the three fields required by the vector database."""

    seen_ids: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_number}: {exc}") from exc

            doc_id = item.get("doc_id")
            text = item.get("text")
            title = item.get("title")
            if not isinstance(doc_id, str) or not doc_id.strip():
                raise ValueError(f"Invalid doc_id at line {line_number}")
            if doc_id in seen_ids:
                raise ValueError(f"Duplicate doc_id: {doc_id}")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Empty text at line {line_number}")
            if title is not None and not isinstance(title, str):
                raise ValueError(f"Invalid title at line {line_number}")

            seen_ids.add(doc_id)
            yield {"doc_id": doc_id, "title": title or "", "text": text}


def batched(
    documents: Iterable[dict[str, Any]], size: int
) -> Iterator[list[dict[str, Any]]]:
    """Yield small batches so model and Chroma memory use stay bounded."""

    batch: list[dict[str, Any]] = []
    for document in documents:
        batch.append(document)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def last_token_pool(
    last_hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Select the last non-padding token, as required by Qwen3 Embedding."""

    left_padding = bool((attention_mask[:, -1].sum() == attention_mask.shape[0]).item())
    if left_padding:
        return last_hidden_states[:, -1]

    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[
        torch.arange(batch_size, device=last_hidden_states.device),
        sequence_lengths,
    ]


def load_model(settings: Settings) -> tuple[Any, Any]:
    """Load tokenizer/model once; document encoding does not use an instruction."""

    if settings.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA is unavailable, but device={settings.device!r}")

    dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[settings.dtype]
    cache_dir = str(settings.cache_dir) if settings.cache_dir else None
    tokenizer = AutoTokenizer.from_pretrained(
        settings.model_name,
        cache_dir=cache_dir,
        padding_side="left",
    )
    model = AutoModel.from_pretrained(
        settings.model_name,
        cache_dir=cache_dir,
        dtype=dtype,
    ).to(settings.device)
    model.eval()
    return tokenizer, model


def embed_texts(
    texts: list[str],
    tokenizer: Any,
    model: Any,
    settings: Settings,
) -> list[list[float]]:
    """Encode raw document text, pool the last token, and L2-normalize."""

    # Retrieval documents stay unprefixed. Only queries receive an instruction
    # later in utils/tools.py.
    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=settings.max_length,
        return_tensors="pt",
    ).to(settings.device)

    with torch.inference_mode():
        outputs = model(**inputs)
        embeddings = last_token_pool(
            outputs.last_hidden_state,
            inputs["attention_mask"],
        )
        embeddings = F.normalize(embeddings, p=2, dim=1)

    return embeddings.float().cpu().tolist()


def collection_names(client: Any) -> set[str]:
    """Handle Chroma versions returning collection names or collection objects."""

    return {
        item if isinstance(item, str) else item.name
        for item in client.list_collections()
    }


def open_collection(client: Any, settings: Settings, rebuild: bool) -> Any:
    """Open the local collection; optionally remove only that collection first."""

    if rebuild and settings.collection_name in collection_names(client):
        client.delete_collection(name=settings.collection_name)

    # hnsw:space is supported by old Chroma releases and remains backward
    # compatible in current releases. Embeddings are supplied explicitly, so
    # Chroma's default embedding function is never used for these records.
    return client.get_or_create_collection(
        name=settings.collection_name,
        metadata={"hnsw:space": settings.distance},
    )


def build_database(settings: Settings, rebuild: bool) -> None:
    """Run batched embedding and persist each batch with Chroma ``upsert``."""

    # The processed corpus is small enough to validate before loading the model.
    # This prevents a malformed late record from leaving a partially written DB.
    documents = list(read_documents(settings.corpus_path))
    total = len(documents)
    if total == 0:
        raise ValueError("Local corpus is empty")

    tokenizer, model = load_model(settings)
    settings.database_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(settings.database_path))
    collection = open_collection(client, settings, rebuild)

    batches = batched(documents, settings.batch_size)
    progress = tqdm(
        batches,
        total=(total + settings.batch_size - 1) // settings.batch_size,
        desc="Embedding local documents",
        unit="batch",
        disable=not settings.show_progress,
        dynamic_ncols=True,
    )
    written = 0
    for batch in progress:
        texts = [item["text"] for item in batch]
        embeddings = embed_texts(texts, tokenizer, model, settings)

        # doc_id is both the stable corpus identifier and the Chroma record ID.
        collection.upsert(
            ids=[item["doc_id"] for item in batch],
            documents=texts,
            metadatas=[{"title": item["title"]} for item in batch],
            embeddings=embeddings,
        )
        written += len(batch)

    if written != total:
        raise RuntimeError(f"Expected {total} documents, wrote {written}")
    print(
        f"Stored {written} documents in collection {settings.collection_name!r} "
        f"at {settings.database_path}"
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Embed local SearchAgent passages into persistent ChromaDB."
    )
    parser.add_argument("--config", required=True, help="Embedding YAML path")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete and recreate only the configured collection before writing",
    )
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        config_path = Path(args.config).resolve()
        settings = load_settings(config_path, args.no_progress)
        build_database(settings, args.rebuild)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    main()
