"""Tool schemas and callable local/web search tools for the Search Agent."""

from __future__ import annotations

import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from functools import partial
from pathlib import Path
from typing import Any

import chromadb
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from .search_engine import WebSearchEngine

# Six matched media-only distractors; neither local nor web text evidence is returned.
MEDIA_SEARCHES = tuple(
    (source, media_type, label)
    for source in ("local", "web")
    for media_type, label in (
        ("image", "images"),
        ("video", "videos"),
        ("audio", "audio recordings"),
    )
)

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_local",
            "description": (
                "Search the local knowledge base. Use it for encyclopedia-style "
                "questions and stable facts."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "A concise search query.",
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": (
                "Search the web. Use it for recent, time-sensitive, or web-based "
                "information."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "A concise web search query.",
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
]

TOOL_SCHEMAS.extend(
    {
        "type": "function",
        "function": {
            "name": f"search_{source}_{media_type}",
            "description": (
                f"Search {source} {label}. Use only for media evidence; "
                "does not retrieve text passages."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "A concise media search query.",
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    }
    for source, media_type, label in MEDIA_SEARCHES
)


class WebSearchTool:
    """Expose the four-backend WebSearchEngine as one agent tool."""

    def __init__(self, engine: WebSearchEngine | None = None) -> None:
        self.engine = engine if engine is not None else WebSearchEngine()

    def __call__(self, query: str) -> dict[str, Any]:
        return self.engine.search(query)


class LocalSearchTool:
    """Query the persisted local Chroma collection with Qwen3 Embedding."""

    QUERY_INSTRUCTION = (
        "Given a search query, retrieve relevant passages that answer the query."
    )

    def __init__(
        self,
        database_path: str | Path,
        *,
        collection_name: str = "local_documents",
        model_name: str = "Qwen/Qwen3-Embedding-0.6B",
        cache_dir: str | Path | None = None,
        device: str = "cuda:0",
        dtype: torch.dtype = torch.float16,
        top_k: int = 5,
        max_text_chars: int = 65536,
        max_length: int = 8192,
    ) -> None:
        if top_k < 1 or max_text_chars < 1 or max_length < 1:
            raise ValueError("top_k, max_text_chars, and max_length must be positive")
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"CUDA is unavailable, but device={device!r}")

        self.top_k = top_k
        self.max_text_chars = max_text_chars
        self.max_length = max_length
        self.device = device

        client = chromadb.PersistentClient(path=str(database_path))
        self.collection = client.get_collection(collection_name)
        if self.collection.count() == 0:
            raise ValueError(f"Chroma collection {collection_name!r} is empty")

        cache_path = str(cache_dir) if cache_dir is not None else None
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            cache_dir=cache_path,
            padding_side="left",
        )
        self.model = AutoModel.from_pretrained(
            model_name,
            cache_dir=cache_path,
            dtype=dtype,
        ).to(device)
        self.model.eval()

    def __call__(self, query: str) -> dict[str, Any]:
        return self.search(query)

    def search(self, query: str) -> dict[str, Any]:
        """Return the top local passages for a non-empty query."""

        if not isinstance(query, str) or not query.strip():
            return {
                "query": query if isinstance(query, str) else "",
                "results": [],
                "error": "query must be a non-empty string",
            }

        query = query.strip()
        response = self.collection.query(
            query_embeddings=[self._embed_query(query)],
            n_results=min(self.top_k, self.collection.count()),
            include=["documents", "metadatas"],
        )
        ids = (response.get("ids") or [[]])[0]
        documents = (response.get("documents") or [[]])[0]
        metadatas = (response.get("metadatas") or [[]])[0]

        results = []
        for index, doc_id in enumerate(ids):
            metadata = (metadatas[index] or {}) if index < len(metadatas) else {}
            text = (documents[index] or "") if index < len(documents) else ""
            if len(text) > self.max_text_chars:
                text = text[: self.max_text_chars].rstrip() + "…"
            results.append(
                {
                    "doc_id": str(doc_id),
                    "title": metadata.get("title"),
                    "text": text,
                }
            )

        return {"query": query, "results": results}

    def _embed_query(self, query: str) -> list[float]:
        text = f"Instruct: {self.QUERY_INSTRUCTION}\nQuery:{query}"
        inputs = self.tokenizer(
            [text],
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)

        with torch.inference_mode():
            outputs = self.model(**inputs)
            embeddings = outputs.last_hidden_state[:, -1]
            embeddings = F.normalize(embeddings, p=2, dim=1)
        return embeddings[0].float().cpu().tolist()


def _unsupported_media_search(
    query: str, *, source: str, media_type: str
) -> dict[str, Any]:
    """Return a short, deterministic observation without external requests."""

    response = {"source": source, "media_type": media_type, "results": []}
    if not isinstance(query, str) or not query.strip():
        return {
            **response,
            "query": query if isinstance(query, str) else "",
            "status": "invalid_query",
        }
    return {
        **response,
        "query": query.strip(),
        "status": "unsupported",
        "message": f"{source} {media_type} search is unavailable.",
    }


def build_tool_handlers(
    local_search: LocalSearchTool,
    web_search: WebSearchTool,
) -> dict[str, Any]:
    """Register both search tools and all six distractors for the agent loop."""

    handlers = {
        "search_local": local_search,
        "search_web": web_search,
    }
    handlers.update(
        {
            f"search_{source}_{media_type}": partial(
                _unsupported_media_search, source=source, media_type=media_type
            )
            for source, media_type, _ in MEDIA_SEARCHES
        }
    )
    return handlers
