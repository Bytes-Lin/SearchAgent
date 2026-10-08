#!/usr/bin/env python3
"""Build SearchAgent episodes, private labels, corpora, and audit reports.

Raw inputs are opened read-only. Invalid records are quarantined before any
grouping or sampling. Paths in the YAML file are resolved relative to that
file, so the CLI is independent of the current working directory.
"""

from __future__ import annotations

import argparse
import ast
import csv
import glob
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence
from urllib.parse import urlsplit, urlunsplit

try:
    import pyarrow.parquet as pq
    import yaml
    from tqdm import tqdm
except ImportError as exc:  # pragma: no cover - dependency error is user-facing
    raise SystemExit(
        "Missing dependency. Install with: pip install pyarrow pyyaml tqdm"
    ) from exc


DATASETS = ("squad", "hotpotqa", "chronoqa", "freshqa")
PROJECT_SPLITS = ("train", "dev", "test")
BUCKETS = ("single", "multi")
URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
SPACE_RE = re.compile(r"\s+")
ANSWER_COLUMN_RE = re.compile(r"answer_(\d+)$")


@dataclass
class DocumentCandidate:
    key: tuple[Any, ...]
    kind: str
    payload: dict[str, Any]
    source_ref: str


@dataclass
class Record:
    dataset: str
    source_split: str
    source_ref: dict[str, Any]
    raw_id: str | None
    episode_id: str
    question: str
    mode: str
    reference_date: str | None
    task_bucket: str
    gold_answers: list[str]
    evidence: list[dict[str, Any]]
    metadata: dict[str, Any]
    documents: list[DocumentCandidate]
    group_keys: list[tuple[Any, ...]]
    stratum: tuple[str, ...]
    dedupe_key: tuple[Any, ...]
    sampling_eligible: bool = True
    exclusion_reasons: list[str] = field(default_factory=list)
    normalizations: list[str] = field(default_factory=list)
    project_split: str | None = None
    component_id: int | None = None
    duplicate_of: str | None = None

    def exclude(self, reason: str) -> None:
        self.sampling_eligible = False
        if reason not in self.exclusion_reasons:
            self.exclusion_reasons.append(reason)


class Progress:
    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def iter(
        self,
        iterable: Iterable[Any],
        *,
        desc: str,
        total: int | None = None,
        unit: str = "item",
    ) -> Iterable[Any]:
        return tqdm(
            iterable,
            desc=desc,
            total=total,
            unit=unit,
            disable=not self.enabled,
            dynamic_ncols=True,
        )

    def bar(self, *, desc: str, total: int, unit: str) -> Any:
        return tqdm(
            desc=desc,
            total=total,
            unit=unit,
            unit_scale=unit == "B",
            disable=not self.enabled,
            dynamic_ncols=True,
        )


class DisjointSet:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


def normalize_question(value: str) -> str:
    return SPACE_RE.sub(" ", value).strip().casefold()


def normalize_title(value: str | None) -> str:
    return SPACE_RE.sub(" ", value or "").strip().casefold()


def normalize_url(value: str) -> str:
    value = value.strip()
    parts = urlsplit(value)
    if parts.scheme.lower() not in {"http", "https"} or not parts.netloc:
        return ""
    return urlunsplit(
        (parts.scheme.lower(), parts.netloc.lower(), parts.path, parts.query, "")
    )


def freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return tuple((key, freeze(value[key])) for key in sorted(value))
    if isinstance(value, (list, tuple)):
        return tuple(freeze(item) for item in value)
    return value


def clean_answers(
    values: Iterable[Any], *, deduplicate: bool, preserve_text: bool = False
) -> list[str]:
    answers: list[str] = []
    for value in values:
        if value is None:
            continue
        raw_text = str(value)
        stripped = raw_text.strip()
        if not stripped or stripped.casefold() == "nan":
            continue
        text = raw_text if preserve_text else stripped
        if not deduplicate or text not in answers:
            answers.append(text)
    return answers


def describe_value(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        kinds = sorted({describe_value(item) for item in value})
        return f"array<{','.join(kinds) or 'unknown'}>"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def parse_date(value: Any) -> tuple[str | None, str | None]:
    if not isinstance(value, str) or not value.strip():
        return None, None
    raw = value.strip()
    try:
        return date.fromisoformat(raw).isoformat(), None
    except ValueError:
        pass
    patterns = (
        (r"(\d{4})-(\d{1,2})-(\d{1,2})", "normalize_unpadded_date"),
        (r"(\d{4})-(\d{1,2})\u6708(\d{1,2})\u65e5", "normalize_localized_date"),
    )
    for pattern, normalization in patterns:
        match = re.fullmatch(pattern, raw)
        if not match:
            continue
        try:
            parsed = date(*(int(part) for part in match.groups()))
        except ValueError:
            continue
        return parsed.isoformat(), normalization
    return None, None


def parse_list_cell(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return []
    for parser in (json.loads, ast.literal_eval):
        try:
            return parser(text)
        except (ValueError, SyntaxError, json.JSONDecodeError):
            continue
    return value


def source_ref_text(source_ref: dict[str, Any]) -> str:
    return f"{source_ref['file']}:{source_ref['row']}"


def make_local_document(
    title: Any,
    text: Any,
    source_ref: dict[str, Any],
    sentences: list[str] | None = None,
) -> DocumentCandidate:
    raw_title = str(title).strip() if title is not None else ""
    raw_text = str(text)
    payload: dict[str, Any] = {"title": raw_title, "text": raw_text}
    if sentences is not None:
        payload["sentences"] = sentences
    # Text remains byte-for-byte equivalent at the Python string level so SQuAD
    # character offsets and HotpotQA sentence mappings are never invalidated.
    key = ("local", normalize_title(raw_title), raw_text)
    return DocumentCandidate(key, "local", payload, source_ref_text(source_ref))


def make_web_document(
    url: str, text: str, source_ref: dict[str, Any]
) -> DocumentCandidate:
    normalized_url = normalize_url(url)
    raw_text = text.strip()
    payload = {
        "title": None,
        "text": raw_text,
        "url": url.strip(),
        "published_at": None,
        "content_kind": "gold_excerpt_proxy",
    }
    key = ("web", normalized_url, SPACE_RE.sub(" ", raw_text).strip())
    return DocumentCandidate(key, "web", payload, source_ref_text(source_ref))


def expand_paths(base_dir: Path, spec: Any) -> list[Path]:
    specs = [spec] if isinstance(spec, str) else list(spec or [])
    resolved: list[Path] = []
    for item in specs:
        pattern = Path(item)
        if not pattern.is_absolute():
            pattern = base_dir / pattern
        matches = sorted(Path(path).resolve() for path in glob.glob(str(pattern)))
        if not matches:
            raise FileNotFoundError(f"Input path matched no files: {pattern}")
        resolved.extend(matches)
    unique = list(dict.fromkeys(resolved))
    if not unique:
        raise ValueError("An input path list is empty")
    return unique


def relative_name(path: Path, base_dir: Path) -> str:
    try:
        return str(path.relative_to(base_dir))
    except ValueError:
        return str(path)


def sha256_file(path: Path, progress: Progress) -> str:
    digest = hashlib.sha256()
    bar = progress.bar(desc=f"SHA256 {path.name}", total=path.stat().st_size, unit="B")
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
                bar.update(len(chunk))
    finally:
        bar.close()
    return digest.hexdigest()


def file_audit(
    path: Path,
    base_dir: Path,
    source_split: str,
    row_count: int,
    fields: Sequence[str],
    field_types: dict[str, str],
    mapped_columns: set[str],
    progress: Progress,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "file": relative_name(path, base_dir),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path, progress),
        "source_split": source_split,
        "row_count": row_count,
        "fields": list(fields),
        "field_types": field_types,
        "unmapped_columns": sorted(set(fields) - mapped_columns),
        **extra,
    }


def parquet_rows(
    path: Path, progress: Progress, desc: str
) -> Iterator[tuple[int, dict[str, Any]]]:
    parquet = pq.ParquetFile(path)
    total = parquet.metadata.num_rows
    row_number = 0
    bar = progress.bar(desc=desc, total=total, unit="row")
    try:
        for batch in parquet.iter_batches(batch_size=2048):
            rows = batch.to_pylist()
            for row in rows:
                row_number += 1
                yield row_number, row
            bar.update(len(rows))
    finally:
        bar.close()


def normalize_squad_answers(value: Any) -> tuple[list[str], list[Any]]:
    if isinstance(value, dict):
        texts = value.get("text") or []
        starts = value.get("answer_start") or []
    elif isinstance(value, list):
        texts = [item.get("text") for item in value if isinstance(item, dict)]
        starts = [item.get("answer_start") for item in value if isinstance(item, dict)]
    else:
        return [], []
    return list(texts), list(starts)


def build_squad_record(
    raw: dict[str, Any], source_split: str, source_ref: dict[str, Any]
) -> Record:
    raw_id = str(raw.get("id") or "").strip()
    fallback = f"{Path(source_ref['file']).stem}:{source_ref['row']:06d}"
    episode_id = f"squad:{raw_id or fallback}"
    question = raw.get("question") if isinstance(raw.get("question"), str) else ""
    title = raw.get("title") if isinstance(raw.get("title"), str) else ""
    context = raw.get("context") if isinstance(raw.get("context"), str) else ""
    answer_texts, answer_starts = normalize_squad_answers(raw.get("answers"))
    answers = clean_answers(answer_texts, deduplicate=False, preserve_text=True)
    document = make_local_document(title, context, source_ref)
    spans: list[dict[str, Any]] = []
    record = Record(
        dataset="squad",
        source_split=source_split,
        source_ref=source_ref,
        raw_id=raw_id or None,
        episode_id=episode_id,
        question=question,
        mode="local",
        reference_date=None,
        task_bucket="single",
        gold_answers=answers,
        evidence=[],
        metadata={"hop_label_kind": "dataset_task"},
        documents=[document],
        group_keys=[],
        stratum=(normalize_title(title),),
        dedupe_key=(),
    )
    if not raw_id:
        record.exclude("missing_id")
    if not question.strip():
        record.exclude("missing_question")
    if not context:
        record.exclude("missing_context")
    if len(answer_texts) != len(answer_starts):
        record.exclude("answer_span_parallel_mismatch")
    for text, start in zip(answer_texts, answer_starts):
        if not isinstance(text, str) or not text.strip():
            record.exclude("empty_answer")
            continue
        if isinstance(start, bool) or not isinstance(start, int):
            record.exclude("invalid_answer_start")
            continue
        end = start + len(text)
        if start < 0 or end > len(context) or context[start:end] != text:
            record.exclude("invalid_answer_span")
            continue
        spans.append({"text": text, "start": start, "end": end})
    if not answers:
        record.exclude("missing_gold_answers")
    record.evidence = [{"_doc_key": document.key, "answer_spans": spans}]
    record.group_keys = [
        ("squad", "context", document.key),
        ("squad", "question", normalize_question(question)),
    ]
    record.dedupe_key = freeze(
        (question, title, context, answer_texts, answer_starts, source_split)
    )
    return record


def squad_json_rows(path: Path) -> tuple[list[dict[str, Any]], str]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    rows: list[dict[str, Any]] = []
    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
        for article in payload["data"]:
            for paragraph in article.get("paragraphs", []):
                for qa in paragraph.get("qas", []):
                    rows.append(
                        {
                            "id": qa.get("id"),
                            "title": article.get("title"),
                            "context": paragraph.get("context"),
                            "question": qa.get("question"),
                            "answers": qa.get("answers"),
                        }
                    )
        return rows, "official_nested_json"
    if isinstance(payload, list):
        return payload, "flat_json"
    raise ValueError(f"Unsupported SQuAD JSON structure: {path}")


def load_squad(
    config: dict[str, Any], base_dir: Path, progress: Progress
) -> tuple[list[Record], list[dict[str, Any]]]:
    records: list[Record] = []
    audits: list[dict[str, Any]] = []
    mapped = {"id", "title", "context", "question", "answers"}
    for source_split in ("train", "validation"):
        for path in expand_paths(base_dir, config["inputs"]["squad"][source_split]):
            if path.suffix == ".parquet":
                parquet = pq.ParquetFile(path)
                schema = parquet.schema_arrow
                fields = schema.names
                types = {field.name: str(field.type) for field in schema}
                total = parquet.metadata.num_rows
                for row_number, raw in parquet_rows(
                    path, progress, f"SQuAD {source_split} {path.name}"
                ):
                    ref = {"file": relative_name(path, base_dir), "row": row_number}
                    records.append(build_squad_record(raw, source_split, ref))
                format_name = "parquet"
            elif path.suffix.lower() == ".json":
                rows, format_name = squad_json_rows(path)
                total = len(rows)
                fields = sorted({key for row in rows for key in row})
                types = {
                    key: describe_value(
                        next((row[key] for row in rows if key in row), None)
                    )
                    for key in fields
                }
                for row_number, raw in progress.iter(
                    enumerate(rows, 1),
                    desc=f"SQuAD {source_split} {path.name}",
                    total=total,
                    unit="row",
                ):
                    ref = {"file": relative_name(path, base_dir), "row": row_number}
                    records.append(build_squad_record(raw, source_split, ref))
            else:
                raise ValueError(f"Unsupported SQuAD file: {path}")
            audits.append(
                file_audit(
                    path,
                    base_dir,
                    source_split,
                    total,
                    fields,
                    types,
                    mapped,
                    progress,
                    format=format_name,
                )
            )
    return records, audits


def normalize_hotpot_context(value: Any) -> tuple[list[Any], list[Any]]:
    if isinstance(value, dict):
        return list(value.get("title") or []), list(value.get("sentences") or [])
    if isinstance(value, list):
        titles: list[Any] = []
        sentences: list[Any] = []
        for item in value:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                titles.append(item[0])
                sentences.append(item[1])
        return titles, sentences
    return [], []


def normalize_hotpot_support(value: Any) -> tuple[list[Any], list[Any]]:
    if isinstance(value, dict):
        return list(value.get("title") or []), list(value.get("sent_id") or [])
    if isinstance(value, list):
        titles: list[Any] = []
        sent_ids: list[Any] = []
        for item in value:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                titles.append(item[0])
                sent_ids.append(item[1])
        return titles, sent_ids
    return [], []


def build_hotpot_record(
    raw: dict[str, Any], source_split: str, source_ref: dict[str, Any]
) -> Record:
    raw_id = str(raw.get("id") or raw.get("_id") or "").strip()
    fallback = f"{Path(source_ref['file']).stem}:{source_ref['row']:06d}"
    question = raw.get("question") if isinstance(raw.get("question"), str) else ""
    answer = raw.get("answer") if isinstance(raw.get("answer"), str) else ""
    titles, sentence_groups = normalize_hotpot_context(raw.get("context"))
    support_titles, support_ids = normalize_hotpot_support(raw.get("supporting_facts"))
    documents: list[DocumentCandidate] = []
    documents_by_position: dict[int, DocumentCandidate] = {}
    title_locations: defaultdict[str, list[int]] = defaultdict(list)
    record = Record(
        dataset="hotpotqa",
        source_split=source_split,
        source_ref=source_ref,
        raw_id=raw_id or None,
        episode_id=f"hotpotqa:{raw_id or fallback}",
        question=question,
        mode="local",
        reference_date=None,
        task_bucket="multi",
        gold_answers=clean_answers([answer], deduplicate=False, preserve_text=True),
        evidence=[],
        metadata={
            "type": raw.get("type"),
            "level": raw.get("level"),
            "hop_label_kind": "dataset_task",
        },
        documents=documents,
        group_keys=[],
        stratum=(str(raw.get("type") or "unknown"), str(raw.get("level") or "unknown")),
        dedupe_key=(),
    )
    if not raw_id:
        record.exclude("missing_id")
    if not question.strip():
        record.exclude("missing_question")
    if not answer.strip():
        record.exclude("missing_gold_answers")
    if len(titles) != len(sentence_groups) or not titles:
        record.exclude("context_parallel_mismatch")
    for index, (title, sentences_raw) in enumerate(zip(titles, sentence_groups)):
        if not isinstance(title, str) or not isinstance(sentences_raw, list):
            record.exclude("invalid_context_structure")
            continue
        if not all(isinstance(sentence, str) for sentence in sentences_raw):
            record.exclude("invalid_context_sentence")
            continue
        title_locations[title].append(index)
        document = make_local_document(
            title, "".join(sentences_raw), source_ref, list(sentences_raw)
        )
        documents.append(document)
        documents_by_position[index] = document
    if any(len(locations) != 1 for locations in title_locations.values()):
        record.exclude("duplicate_context_title")
    if len(support_titles) != len(support_ids) or not support_titles:
        record.exclude("support_parallel_mismatch")
    aggregated: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    evidence_doc_keys: list[tuple[Any, ...]] = []
    for title, sent_id in zip(support_titles, support_ids):
        if not isinstance(title, str):
            record.exclude("invalid_support_title")
            continue
        locations = title_locations.get(title, [])
        if len(locations) != 1:
            record.exclude("support_title_missing_or_not_unique")
            continue
        location = locations[0]
        sentences = sentence_groups[location]
        document = documents_by_position.get(location)
        if document is None:
            record.exclude("support_context_invalid")
            continue
        if (
            isinstance(sent_id, bool)
            or not isinstance(sent_id, int)
            or sent_id < 0
            or sent_id >= len(sentences)
        ):
            record.exclude("support_sent_id_out_of_range")
            continue
        aggregated[document.key].append(sent_id)
        evidence_doc_keys.append(document.key)
    record.evidence = [
        {"_doc_key": key, "sent_ids": sorted(set(sent_ids))}
        for key, sent_ids in aggregated.items()
    ]
    evidence_group = tuple(
        sorted((repr(key), tuple(ids)) for key, ids in aggregated.items())
    )
    record.group_keys = [
        ("hotpotqa", "question", normalize_question(question)),
        ("hotpotqa", "evidence", evidence_group),
    ]
    record.dedupe_key = freeze(
        (
            question,
            answer,
            raw.get("type"),
            raw.get("level"),
            titles,
            sentence_groups,
            support_titles,
            support_ids,
            source_split,
        )
    )
    return record


def load_hotpotqa(
    config: dict[str, Any], base_dir: Path, progress: Progress
) -> tuple[list[Record], list[dict[str, Any]]]:
    records: list[Record] = []
    audits: list[dict[str, Any]] = []
    mapped = {
        "id",
        "_id",
        "question",
        "answer",
        "type",
        "level",
        "supporting_facts",
        "context",
    }
    for source_split in ("train", "validation"):
        for path in expand_paths(base_dir, config["inputs"]["hotpotqa"][source_split]):
            if path.suffix == ".parquet":
                parquet = pq.ParquetFile(path)
                schema = parquet.schema_arrow
                fields = schema.names
                types = {field.name: str(field.type) for field in schema}
                total = parquet.metadata.num_rows
                iterator = parquet_rows(
                    path, progress, f"HotpotQA {source_split} {path.name}"
                )
                format_name = "parquet"
            elif path.suffix.lower() == ".json":
                with path.open(encoding="utf-8") as handle:
                    payload = json.load(handle)
                if not isinstance(payload, list):
                    raise ValueError(f"HotpotQA JSON must be an array: {path}")
                total = len(payload)
                fields = sorted(
                    {key for row in payload if isinstance(row, dict) for key in row}
                )
                types = infer_field_types(payload, fields)
                iterator = progress.iter(
                    enumerate(payload, 1),
                    desc=f"HotpotQA {source_split} {path.name}",
                    total=total,
                    unit="row",
                )
                format_name = "json"
            else:
                raise ValueError(f"Unsupported HotpotQA file: {path}")
            for row_number, raw in iterator:
                if not isinstance(raw, dict):
                    raw = {}
                ref = {"file": relative_name(path, base_dir), "row": row_number}
                records.append(build_hotpot_record(raw, source_split, ref))
            audits.append(
                file_audit(
                    path,
                    base_dir,
                    source_split,
                    total,
                    fields,
                    types,
                    mapped,
                    progress,
                    format=format_name,
                )
            )
    return records, audits


def infer_field_types(rows: Sequence[Any], fields: Sequence[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for key in fields:
        types = sorted(
            {
                describe_value(row.get(key))
                for row in rows
                if isinstance(row, dict) and key in row
            }
        )
        result[key] = " | ".join(types) if types else "unknown"
    return result


def chrono_file_token(path: Path) -> str:
    token = re.sub(r"[^A-Za-z0-9]+", "_", path.stem).strip("_").lower()
    return token or "input"


def build_chrono_record(
    raw: dict[str, Any],
    source_ref: dict[str, Any],
    file_token: str,
    web_corpus_policy: str,
) -> Record:
    row_number = int(source_ref["row"])
    episode_id = f"chronoqa:{file_token}:{row_number:06d}"
    question = raw.get("question") if isinstance(raw.get("question"), str) else ""
    answer_value = raw.get("answer")
    answer_values = answer_value if isinstance(answer_value, list) else [answer_value]
    answers = clean_answers(answer_values, deduplicate=True)
    reference_date, date_normalization = parse_date(raw.get("question_date"))
    reference_count = raw.get("reference_document_count")
    bucket = {"single": "single", "multiple": "multi"}.get(reference_count, "unknown")
    chunks = parse_list_cell(raw.get("golden_chunks"))
    urls = parse_list_cell(raw.get("golden_chunks_urls"))
    record = Record(
        dataset="chronoqa",
        source_split="custom",
        source_ref=source_ref,
        raw_id=None,
        episode_id=episode_id,
        question=question,
        mode="web",
        reference_date=reference_date,
        task_bucket=bucket,
        gold_answers=answers,
        evidence=[],
        metadata={
            "temporal_type": raw.get("temporal_type"),
            "temporal_expression_type": raw.get("temporal_expression_type"),
            "temporal_scope": raw.get("temporal_scope"),
            "temporal_granularity": raw.get("temporal_granularity"),
            "answer_type": raw.get("answer_type"),
            "reference_document_count": reference_count,
            "hop_label_kind": "evidence_count_proxy",
        },
        documents=[],
        group_keys=[],
        stratum=(
            str(raw.get("temporal_type") or "unknown"),
            str(raw.get("temporal_expression_type") or "unknown"),
        ),
        dedupe_key=(),
    )
    if not question.strip():
        record.exclude("missing_question")
    if not answers:
        record.exclude("missing_gold_answers")
    if reference_date is None:
        record.exclude("invalid_reference_date")
    elif date_normalization:
        record.normalizations.append(date_normalization)
    if bucket == "unknown":
        record.exclude("unknown_reference_document_count")
    if not isinstance(chunks, list) or not isinstance(urls, list):
        record.exclude("evidence_not_array")
        chunks = [] if not isinstance(chunks, list) else chunks
        urls = [] if not isinstance(urls, list) else urls
    if len(chunks) != len(urls):
        record.exclude("evidence_url_length_mismatch")
    if reference_count == "single" and len(chunks) != 1:
        record.exclude("single_evidence_count_mismatch")
    if reference_count == "multiple" and len(chunks) < 2:
        record.exclude("multiple_evidence_count_mismatch")
    url_group_keys: list[tuple[Any, ...]] = []
    valid_evidence_keys: set[tuple[Any, ...]] = set()
    for chunk, url in zip(chunks, urls):
        if not isinstance(chunk, str) or not chunk.strip():
            record.exclude("empty_evidence_chunk")
            continue
        if not isinstance(url, str) or not normalize_url(url):
            record.exclude("invalid_evidence_url")
            continue
        document = make_web_document(url, chunk, source_ref)
        valid_evidence_keys.add(document.key)
        if web_corpus_policy == "evidence_passage_simulation":
            record.documents.append(document)
            doc_key: tuple[Any, ...] | None = document.key
        else:
            doc_key = None
        record.evidence.append(
            {"_doc_key": doc_key, "url": url.strip(), "text": chunk.strip()}
        )
        url_group_keys.append(("chronoqa", "url", normalize_url(url)))
    if reference_count == "multiple" and len(valid_evidence_keys) < 2:
        record.exclude("multiple_unique_evidence_count_mismatch")
    record.group_keys = [
        ("chronoqa", "question", normalize_question(question)),
        *url_group_keys,
    ]
    event_name = str(raw.get("event_name") or "").strip()
    event_time = str(raw.get("event_time") or "").strip()
    original_question = str(raw.get("original_question") or "").strip()
    if event_name:
        record.group_keys.append(
            ("chronoqa", "event", event_name.casefold(), event_time)
        )
    if original_question:
        record.group_keys.append(
            ("chronoqa", "original_question", normalize_question(original_question))
        )
    record.dedupe_key = freeze(
        {
            "question": question,
            "question_date": reference_date,
            "answers": answers,
            "reference_document_count": reference_count,
            "chunks": chunks,
            "urls": urls,
            "metadata": record.metadata,
        }
    )
    return record


def load_chronoqa(
    config: dict[str, Any], base_dir: Path, progress: Progress
) -> tuple[list[Record], list[dict[str, Any]]]:
    records: list[Record] = []
    audits: list[dict[str, Any]] = []
    mapped = {
        "question",
        "question_date",
        "answer",
        "reference_document_count",
        "golden_chunks",
        "golden_chunks_urls",
        "temporal_type",
        "temporal_expression_type",
        "temporal_scope",
        "temporal_granularity",
        "answer_type",
        "event_name",
        "event_time",
        "original_question",
    }
    policy = config["web_corpus_policy"]
    for path in expand_paths(base_dir, config["inputs"]["chronoqa"]["files"]):
        if path.suffix.lower() == ".json":
            with path.open(encoding="utf-8") as handle:
                rows = json.load(handle)
            if not isinstance(rows, list):
                raise ValueError(f"ChronoQA JSON must be an array: {path}")
            format_name = "json"
        elif path.suffix.lower() == ".csv":
            with path.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            format_name = "csv"
        else:
            raise ValueError(f"Unsupported ChronoQA file: {path}")
        fields = sorted({key for row in rows if isinstance(row, dict) for key in row})
        types = infer_field_types(rows, fields)
        token = chrono_file_token(path)
        for row_number, raw in progress.iter(
            enumerate(rows, 1),
            desc=f"ChronoQA {path.name}",
            total=len(rows),
            unit="row",
        ):
            if not isinstance(raw, dict):
                raw = {}
            ref = {"file": relative_name(path, base_dir), "row": row_number}
            records.append(build_chrono_record(raw, ref, token, policy))
        audits.append(
            file_audit(
                path,
                base_dir,
                "custom",
                len(rows),
                fields,
                types,
                mapped,
                progress,
                format=format_name,
            )
        )
    return records, audits


def read_fresh_csv(
    path: Path,
) -> tuple[list[dict[str, str]], list[str], list[str], int]:
    required = {"id", "split", "question", "num_hops", "source", "answer_0"}
    preamble: list[str] = []
    rows: list[dict[str, str]] = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header: list[str] | None = None
        for candidate in reader:
            normalized = [cell.strip() for cell in candidate]
            if required.issubset(normalized):
                header = normalized
                break
            preamble.append(",".join(candidate))
        if header is None:
            raise ValueError(f"FreshQA header not found: {path}")
        for values in reader:
            if not any(cell.strip() for cell in values):
                continue
            if len(values) < len(header):
                values = values + [""] * (len(header) - len(values))
            row = dict(zip(header, values[: len(header)]))
            if len(values) > len(header):
                row["__extra_columns__"] = json.dumps(
                    values[len(header) :], ensure_ascii=False
                )
            rows.append(row)
        physical_line_count = reader.line_num
    return rows, header, preamble, physical_line_count


def build_fresh_record(
    raw: dict[str, Any], source_ref: dict[str, Any], answer_columns: list[str]
) -> Record:
    raw_id = str(raw.get("id") or "").strip()
    fallback = f"{Path(source_ref['file']).stem}:{source_ref['row']:06d}"
    source_split = str(raw.get("split") or "").strip().upper()
    question = raw.get("question") if isinstance(raw.get("question"), str) else ""
    answers = clean_answers(
        (raw.get(column) for column in answer_columns), deduplicate=True
    )
    raw_hops = str(raw.get("num_hops") or "").strip()
    bucket = {"one-hop": "single", "multi-hop": "multi"}.get(raw_hops, "unknown")
    source_raw = str(raw.get("source") or "")
    urls: list[str] = []
    for match in URL_RE.findall(source_raw):
        candidate = match.strip()
        if normalize_url(candidate) and candidate not in urls:
            urls.append(candidate)
    record = Record(
        dataset="freshqa",
        source_split=source_split,
        source_ref=source_ref,
        raw_id=raw_id or None,
        episode_id=f"freshqa:{raw_id or fallback}",
        question=question,
        mode="web",
        reference_date=None,
        task_bucket=bucket,
        gold_answers=answers,
        evidence=[{"url": url} for url in urls],
        metadata={
            "num_hops": raw_hops,
            "fact_type": raw.get("fact_type"),
            "false_premise": raw.get("false_premise"),
            "effective_year": raw.get("effective_year"),
            "next_review": raw.get("next_review"),
            "source_raw": source_raw,
        },
        documents=[],
        group_keys=[],
        stratum=(
            str(raw.get("fact_type") or "unknown"),
            str(raw.get("false_premise") or "unknown"),
        ),
        dedupe_key=(),
    )
    if not raw_id:
        record.exclude("missing_id")
    if source_split not in {"DEV", "TEST"}:
        record.exclude("unknown_source_split")
    if not question.strip():
        record.exclude("missing_question")
    if not answers:
        record.exclude("missing_gold_answers")
    if bucket == "unknown":
        record.exclude("unknown_num_hops")
    if not urls:
        record.exclude("missing_source_url")
    if "__extra_columns__" in raw:
        record.exclude("csv_extra_columns")
    record.group_keys = [
        ("freshqa", "question", normalize_question(question)),
        *(("freshqa", "url", normalize_url(url)) for url in urls),
    ]
    record.dedupe_key = freeze(
        {
            "source_split": source_split,
            "question": question,
            "answers": answers,
            "num_hops": raw_hops,
            "source": source_raw,
            "metadata": record.metadata,
        }
    )
    return record


def load_freshqa(
    config: dict[str, Any], base_dir: Path, progress: Progress
) -> tuple[list[Record], list[dict[str, Any]]]:
    records: list[Record] = []
    audits: list[dict[str, Any]] = []
    mapped_base = {
        "id",
        "split",
        "question",
        "effective_year",
        "next_review",
        "false_premise",
        "false_prem",
        "num_hops",
        "fact_type",
        "source",
    }
    for path in expand_paths(base_dir, config["inputs"]["freshqa"]["files"]):
        if path.suffix.lower() != ".csv":
            raise ValueError(f"FreshQA input must be CSV: {path}")
        rows, fields, preamble, physical_lines = read_fresh_csv(path)
        answer_columns = sorted(
            (field for field in fields if ANSWER_COLUMN_RE.fullmatch(field)),
            key=lambda field: int(ANSWER_COLUMN_RE.fullmatch(field).group(1)),  # type: ignore[union-attr]
        )
        if not answer_columns:
            raise ValueError(f"FreshQA has no answer_N columns: {path}")
        mapped = mapped_base | set(answer_columns)
        for row_number, raw in progress.iter(
            enumerate(rows, 1), desc=f"FreshQA {path.name}", total=len(rows), unit="row"
        ):
            if "false_premise" not in raw and "false_prem" in raw:
                raw["false_premise"] = raw.get("false_prem")
            ref = {"file": relative_name(path, base_dir), "row": row_number}
            records.append(build_fresh_record(raw, ref, answer_columns))
        audits.append(
            file_audit(
                path,
                base_dir,
                "DEV/TEST",
                len(rows),
                fields,
                {field: "string" for field in fields},
                mapped,
                progress,
                format="csv",
                preamble_record_count=len(preamble),
                physical_line_count=physical_lines,
            )
        )
    return records, audits


def validate_config(config: dict[str, Any]) -> None:
    if config.get("version") != 1:
        raise ValueError("Only preprocessing config version 1 is supported")
    if config.get("corpus_scope", "selected") != "selected":
        raise ValueError("Only corpus_scope=selected is currently supported")
    if config.get("web_corpus_policy") not in {
        "evidence_passage_simulation",
        "labels_only",
    }:
        raise ValueError(
            "web_corpus_policy must be evidence_passage_simulation or labels_only"
        )
    quotas = config.get("quotas")
    if not isinstance(quotas, dict):
        raise ValueError("quotas must be a mapping")
    for dataset in DATASETS:
        if dataset not in quotas:
            raise ValueError(f"Missing quotas for {dataset}")
        for split in PROJECT_SPLITS:
            split_quota = quotas[dataset].get(split)
            if not isinstance(split_quota, dict):
                raise ValueError(f"Missing quota for {dataset}.{split}")
            for bucket in BUCKETS:
                value = split_quota.get(bucket)
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(
                        f"Quota {dataset}.{split}.{bucket} must be a non-negative integer"
                    )


def mark_duplicates(records: list[Record]) -> None:
    episode_ids: defaultdict[str, list[Record]] = defaultdict(list)
    for record in records:
        episode_ids[record.episode_id].append(record)
    for collisions in episode_ids.values():
        if len(collisions) > 1:
            for record in collisions:
                record.exclude("duplicate_episode_id")

    seen: dict[tuple[str, Any], Record] = {}
    ordered = sorted(
        records,
        key=lambda item: (
            item.dataset,
            item.source_ref["file"],
            int(item.source_ref["row"]),
            item.episode_id,
        ),
    )
    for record in ordered:
        key = (record.dataset, record.dedupe_key)
        canonical = seen.get(key)
        if canonical is None:
            seen[key] = record
            continue
        record.exclude("duplicate_record")
        record.duplicate_of = canonical.episode_id


def allowed_splits(record: Record) -> set[str]:
    if record.dataset in {"squad", "hotpotqa"}:
        if record.source_split == "train":
            return {"train"}
        if record.source_split == "validation":
            return {"dev", "test"}
        return set()
    if record.dataset == "freshqa":
        return (
            {"dev"}
            if record.source_split == "DEV"
            else ({"test"} if record.source_split == "TEST" else set())
        )
    if record.dataset == "chronoqa":
        return set(PROJECT_SPLITS)
    return set()


def build_components(records: list[Record], progress: Progress) -> list[dict[str, Any]]:
    eligible_indices = [
        index for index, record in enumerate(records) if record.sampling_eligible
    ]
    dsu = DisjointSet(len(records))
    owners: dict[tuple[Any, ...], int] = {}
    for index in progress.iter(
        eligible_indices,
        desc="Build leakage groups",
        total=len(eligible_indices),
        unit="row",
    ):
        for key in records[index].group_keys:
            owner = owners.setdefault(key, index)
            dsu.union(owner, index)

    members: defaultdict[int, list[Record]] = defaultdict(list)
    for index in eligible_indices:
        members[dsu.find(index)].append(records[index])
    ordered_groups = sorted(
        members.values(), key=lambda group: min(record.episode_id for record in group)
    )
    components: list[dict[str, Any]] = []
    for component_id, group in enumerate(ordered_groups, 1):
        allowed = set(PROJECT_SPLITS)
        for record in group:
            allowed &= allowed_splits(record)
        if not allowed:
            for record in group:
                record.exclude("source_constraint_group_conflict")
            continue
        datasets = {record.dataset for record in group}
        if len(datasets) != 1:
            raise AssertionError("Grouping keys unexpectedly joined different datasets")
        for record in group:
            record.component_id = component_id
        components.append(
            {
                "id": component_id,
                "dataset": next(iter(datasets)),
                "records": group,
                "allowed": allowed,
                "stratum": tuple(sorted({record.stratum for record in group})),
            }
        )
    return components


def component_bucket_counts(component: dict[str, Any]) -> Counter[str]:
    return Counter(record.task_bucket for record in component["records"])


def fits_quota(counts: Counter[str], remaining: dict[str, int]) -> bool:
    return all(counts.get(bucket, 0) <= remaining[bucket] for bucket in BUCKETS)


def sample_records(
    records: list[Record],
    components: list[dict[str, Any]],
    quotas: dict[str, Any],
    seed: int,
    progress: Progress,
) -> None:
    by_dataset: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for component in components:
        by_dataset[component["dataset"]].append(component)

    total_steps = len(DATASETS) * len(PROJECT_SPLITS)
    bar = progress.bar(
        desc="Group-aware stratified sampling", total=total_steps, unit="step"
    )
    try:
        for dataset in DATASETS:
            assigned: set[int] = set()
            dataset_components = by_dataset.get(dataset, [])
            for split in PROJECT_SPLITS:
                remaining = {
                    bucket: int(quotas[dataset][split][bucket]) for bucket in BUCKETS
                }
                candidates = [
                    component
                    for component in dataset_components
                    if component["id"] not in assigned and split in component["allowed"]
                ]
                strata: defaultdict[Any, list[dict[str, Any]]] = defaultdict(list)
                for component in candidates:
                    strata[component["stratum"]].append(component)
                queues: dict[Any, deque[dict[str, Any]]] = {}
                for stratum in sorted(strata, key=repr):
                    items = sorted(
                        strata[stratum],
                        key=lambda item: min(
                            record.episode_id for record in item["records"]
                        ),
                    )
                    random.Random(f"{seed}:{dataset}:{split}:{repr(stratum)}").shuffle(
                        items
                    )
                    queues[stratum] = deque(items)

                made_progress = True
                while made_progress and any(value > 0 for value in remaining.values()):
                    made_progress = False
                    for stratum in sorted(queues, key=repr):
                        queue = queues[stratum]
                        while queue:
                            component = queue.popleft()
                            counts = component_bucket_counts(component)
                            if not fits_quota(counts, remaining):
                                continue
                            for record in component["records"]:
                                record.project_split = split
                            assigned.add(component["id"])
                            for bucket in BUCKETS:
                                remaining[bucket] -= counts.get(bucket, 0)
                            made_progress = True
                            break
                bar.update(1)
    finally:
        bar.close()


def collect_documents(
    selected: list[Record], include_source_refs: bool
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[tuple[Any, ...], str]]:
    candidates: defaultdict[tuple[Any, ...], list[DocumentCandidate]] = defaultdict(
        list
    )
    for record in selected:
        for document in record.documents:
            candidates[document.key].append(document)

    mapping: dict[tuple[Any, ...], str] = {}
    local_documents: list[dict[str, Any]] = []
    web_documents: list[dict[str, Any]] = []
    local_index = 0
    web_index = 0
    for key in sorted(candidates, key=repr):
        variants = candidates[key]
        sentence_layouts = {
            freeze(item.payload["sentences"])
            for item in variants
            if "sentences" in item.payload
        }
        if len(sentence_layouts) > 1:
            raise ValueError(
                "Local document deduplication found conflicting HotpotQA sentence layouts "
                f"for key {repr(key)[:240]}"
            )
        canonical = min(
            variants,
            key=lambda item: json.dumps(
                item.payload, ensure_ascii=False, sort_keys=True
            ),
        )
        payload = dict(canonical.payload)
        if canonical.kind == "local":
            local_index += 1
            doc_id = f"local_{local_index:06d}"
        else:
            web_index += 1
            doc_id = f"web_{web_index:06d}"
        output = {"doc_id": doc_id, **payload}
        if include_source_refs:
            output["source_refs"] = sorted({item.source_ref for item in variants})
        mapping[key] = doc_id
        if canonical.kind == "local":
            local_documents.append(output)
        else:
            web_documents.append(output)
    return local_documents, web_documents, mapping


def validate_selected_records(
    selected: list[Record], document_ids: dict[tuple[Any, ...], str]
) -> None:
    episode_ids = [record.episode_id for record in selected]
    if len(episode_ids) != len(set(episode_ids)):
        raise AssertionError("Selected episode_id values are not unique")
    for record in selected:
        if record.project_split not in PROJECT_SPLITS:
            raise AssertionError(f"Invalid project split for {record.episode_id}")
        if not record.sampling_eligible:
            raise AssertionError(
                f"Quarantined record was selected: {record.episode_id}"
            )
        if record.task_bucket not in BUCKETS:
            raise AssertionError(f"Invalid task bucket for {record.episode_id}")
        if not record.gold_answers:
            raise AssertionError(f"Selected record has no answers: {record.episode_id}")
        for evidence in record.evidence:
            key = evidence.get("_doc_key")
            if key is not None and key not in document_ids:
                raise AssertionError(
                    f"Evidence document was not exported for {record.episode_id}"
                )


def episode_output(record: Record) -> dict[str, Any]:
    return {
        "episode_id": record.episode_id,
        "question": record.question,
        "mode": record.mode,
        "reference_date": record.reference_date,
    }


def label_output(
    record: Record, document_ids: dict[tuple[Any, ...], str]
) -> dict[str, Any]:
    evidence_output: list[dict[str, Any]] = []
    for evidence in record.evidence:
        output = {key: value for key, value in evidence.items() if key != "_doc_key"}
        if "_doc_key" in evidence:
            key = evidence["_doc_key"]
            output = {
                "doc_id": document_ids.get(key) if key is not None else None,
                **output,
            }
        evidence_output.append(output)
    return {
        "episode_id": record.episode_id,
        "dataset": record.dataset,
        "source_split": record.source_split,
        "task_bucket": record.task_bucket,
        "gold_answers": record.gold_answers,
        "gold_evidence": evidence_output,
        "metadata": record.metadata,
    }


def quarantine_output(record: Record) -> dict[str, Any]:
    output = {
        "dataset": record.dataset,
        "source_split": record.source_split,
        "source_ref": record.source_ref,
        "raw_id": record.raw_id,
        "episode_id": record.episode_id,
        "question": record.question,
        "sampling_eligible": False,
        "exclusion_reasons": sorted(record.exclusion_reasons),
        "normalizations": sorted(record.normalizations),
    }
    if record.duplicate_of:
        output["duplicate_of"] = record.duplicate_of
    return output


def build_counts_report(
    selected: list[Record], quotas: dict[str, Any]
) -> dict[str, Any]:
    actual = Counter(
        (record.dataset, record.project_split, record.task_bucket)
        for record in selected
    )
    datasets: dict[str, Any] = {}
    mode_summary: dict[str, Any] = {
        split: {
            mode: {"target": 0, "actual": 0, "shortfall": 0}
            for mode in ("local", "web")
        }
        for split in PROJECT_SPLITS
    }
    modes = {"squad": "local", "hotpotqa": "local", "chronoqa": "web", "freshqa": "web"}
    for dataset in DATASETS:
        datasets[dataset] = {}
        for split in PROJECT_SPLITS:
            datasets[dataset][split] = {}
            for bucket in BUCKETS:
                target = int(quotas[dataset][split][bucket])
                count = actual[(dataset, split, bucket)]
                datasets[dataset][split][bucket] = {
                    "target": target,
                    "actual": count,
                    "shortfall": max(0, target - count),
                }
                mode_summary[split][modes[dataset]]["target"] += target
                mode_summary[split][modes[dataset]]["actual"] += count
    for split in PROJECT_SPLITS:
        for mode in ("local", "web"):
            item = mode_summary[split][mode]
            item["shortfall"] = max(0, item["target"] - item["actual"])
    return {"datasets": datasets, "mode_summary": mode_summary}


def build_quality_report(records: list[Record]) -> dict[str, Any]:
    datasets: dict[str, Any] = {}
    for dataset in DATASETS:
        subset = [record for record in records if record.dataset == dataset]
        reasons = Counter(
            reason for record in subset for reason in record.exclusion_reasons
        )
        normalizations = Counter(
            item for record in subset for item in record.normalizations
        )
        answer_counts = Counter(len(record.gold_answers) for record in subset)
        evidence_counts = Counter(len(record.evidence) for record in subset)
        answer_spans = sum(
            len(evidence.get("answer_spans", []))
            for record in subset
            for evidence in record.evidence
        )
        supporting_sentences = sum(
            len(evidence.get("sent_ids", []))
            for record in subset
            for evidence in record.evidence
        )
        evidence_urls = sum(
            isinstance(evidence.get("url"), str)
            for record in subset
            for evidence in record.evidence
        )
        datasets[dataset] = {
            "parsed": len(subset),
            "sampling_eligible": sum(record.sampling_eligible for record in subset),
            "quarantined": sum(not record.sampling_eligible for record in subset),
            "selected": sum(record.project_split is not None for record in subset),
            "exclusion_reasons": dict(sorted(reasons.items())),
            "normalizations": dict(sorted(normalizations.items())),
            "gold_answer_count_distribution": {
                str(key): value for key, value in sorted(answer_counts.items())
            },
            "gold_evidence_count_distribution": {
                str(key): value for key, value in sorted(evidence_counts.items())
            },
            "validated_answer_spans": answer_spans,
            "validated_supporting_sentence_references": supporting_sentences,
            "valid_evidence_urls": evidence_urls,
        }
    return {"datasets": datasets}


def intersections(values: dict[str, set[Any]]) -> dict[str, int]:
    output: dict[str, int] = {}
    for left_index, left in enumerate(PROJECT_SPLITS):
        for right in PROJECT_SPLITS[left_index + 1 :]:
            output[f"{left}_{right}"] = len(values[left] & values[right])
    return output


def build_leakage_report(
    selected: list[Record], document_ids: dict[tuple[Any, ...], str]
) -> dict[str, Any]:
    episode_ids = {split: set() for split in PROJECT_SPLITS}
    questions = {split: set() for split in PROJECT_SPLITS}
    components = {split: set() for split in PROJECT_SPLITS}
    evidence_docs = {split: set() for split in PROJECT_SPLITS}
    evidence_urls = {split: set() for split in PROJECT_SPLITS}
    for record in selected:
        split = record.project_split
        if split is None:
            continue
        episode_ids[split].add(record.episode_id)
        questions[split].add(normalize_question(record.question))
        components[split].add(record.component_id)
        for evidence in record.evidence:
            key = evidence.get("_doc_key")
            if key is not None and key in document_ids:
                evidence_docs[split].add(document_ids[key])
            url = evidence.get("url")
            if isinstance(url, str) and normalize_url(url):
                evidence_urls[split].add(normalize_url(url))
    return {
        "cross_split_duplicate_episode_ids": intersections(episode_ids),
        "cross_split_duplicate_normalized_questions": intersections(questions),
        "cross_split_group_overlap": intersections(components),
        "cross_split_gold_document_overlap": intersections(evidence_docs),
        "cross_split_gold_url_overlap": intersections(evidence_urls),
        "notes": [
            "Document and URL overlap is reported diagnostically and is not silently removed.",
            "A non-zero group overlap is an acceptance failure.",
        ],
    }


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_write_yaml(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            yaml.safe_dump(payload, handle, allow_unicode=True, sort_keys=False)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_write_jsonl(
    path: Path, rows: Sequence[dict[str, Any]], progress: Progress, desc: str
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            for row in progress.iter(rows, desc=desc, total=len(rows), unit="row"):
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
                handle.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def ensure_output_directory(output_dir: Path, overwrite: bool) -> None:
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. Use --overwrite to replace generated files."
        )
    output_dir.mkdir(parents=True, exist_ok=True)


def load_all(
    config: dict[str, Any], base_dir: Path, progress: Progress
) -> tuple[list[Record], list[dict[str, Any]]]:
    records: list[Record] = []
    audits: list[dict[str, Any]] = []
    loaders = (load_squad, load_hotpotqa, load_chronoqa, load_freshqa)
    for loader in loaders:
        dataset_records, dataset_audits = loader(config, base_dir, progress)
        records.extend(dataset_records)
        audits.extend(dataset_audits)
    return records, audits


def resolve_output_dir(
    config: dict[str, Any], config_dir: Path, cli_output: str | None
) -> Path:
    configured = (
        Path(cli_output) if cli_output else Path(config.get("output_dir", "processed"))
    )
    if not configured.is_absolute():
        configured = config_dir / configured
    return configured.resolve()


def validate_output_location(output_dir: Path, config_dir: Path) -> None:
    raw_root = (config_dir / "origin").resolve()
    if output_dir == config_dir:
        raise ValueError("output_dir cannot be the data/config directory itself")
    if output_dir == raw_root or raw_root in output_dir.parents:
        raise ValueError("output_dir cannot be inside the read-only origin directory")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess SQuAD, HotpotQA, ChronoQA, and FreshQA for SearchAgent."
    )
    parser.add_argument("--config", required=True, help="Path to preprocessing YAML")
    parser.add_argument("--output-dir", help="Override config output_dir")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace files managed by this script in a non-empty output directory",
    )
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm bars")
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> None:
    config_path = Path(args.config).resolve()
    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("The YAML root must be a mapping")
    validate_config(config)
    config_dir = config_path.parent
    output_dir = resolve_output_dir(config, config_dir, args.output_dir)
    validate_output_location(output_dir, config_dir)
    ensure_output_directory(output_dir, args.overwrite)
    progress = Progress(bool(config.get("progress", True)) and not args.no_progress)

    records, file_audits = load_all(config, config_dir, progress)
    mark_duplicates(records)
    components = build_components(records, progress)
    sample_records(
        records,
        components,
        config["quotas"],
        int(config.get("seed", 42)),
        progress,
    )
    selected = sorted(
        (record for record in records if record.project_split is not None),
        key=lambda record: (
            PROJECT_SPLITS.index(record.project_split),
            record.episode_id,
        ),  # type: ignore[arg-type]
    )
    local_documents, web_documents, document_ids = collect_documents(
        selected, bool(config.get("include_source_refs", True))
    )
    validate_selected_records(selected, document_ids)

    for split in PROJECT_SPLITS:
        split_records = sorted(
            (record for record in selected if record.project_split == split),
            key=lambda record: record.episode_id,
        )
        episodes = [episode_output(record) for record in split_records]
        labels = [label_output(record, document_ids) for record in split_records]
        atomic_write_jsonl(
            output_dir / "episodes" / f"{split}.jsonl",
            episodes,
            progress,
            f"Write episodes/{split}",
        )
        atomic_write_jsonl(
            output_dir / "labels" / f"{split}.jsonl",
            labels,
            progress,
            f"Write labels/{split}",
        )

    atomic_write_jsonl(
        output_dir / "corpus" / "local_documents.jsonl",
        local_documents,
        progress,
        "Write local corpus",
    )
    atomic_write_jsonl(
        output_dir / "corpus" / "web_documents.jsonl",
        web_documents,
        progress,
        "Write web corpus",
    )
    quarantined = sorted(
        (
            quarantine_output(record)
            for record in records
            if not record.sampling_eligible
        ),
        key=lambda item: (
            item["dataset"],
            item["source_ref"]["file"],
            item["source_ref"]["row"],
        ),
    )
    atomic_write_jsonl(
        output_dir / "reports" / "quarantine.jsonl",
        quarantined,
        progress,
        "Write quarantine",
    )

    manifest = {
        "schema_version": 1,
        "config_file": str(config_path),
        "raw_files": sorted(file_audits, key=lambda item: item["file"]),
        "record_counts": {
            dataset: sum(record.dataset == dataset for record in records)
            for dataset in DATASETS
        },
    }
    atomic_write_json(output_dir / "reports" / "manifest.json", manifest)
    atomic_write_json(
        output_dir / "reports" / "counts.json",
        build_counts_report(selected, config["quotas"]),
    )
    atomic_write_json(
        output_dir / "reports" / "quality.json", build_quality_report(records)
    )
    leakage = build_leakage_report(selected, document_ids)
    if any(leakage["cross_split_group_overlap"].values()):
        raise AssertionError("Selected records contain a cross-split leakage group")
    atomic_write_json(output_dir / "reports" / "leakage.json", leakage)

    resolved_config = dict(config)
    resolved_config["config_path"] = str(config_path)
    resolved_config["output_dir"] = str(output_dir)
    resolved_config["resolved_input_files"] = [
        item["file"] for item in manifest["raw_files"]
    ]
    atomic_write_yaml(output_dir / "config_resolved.yaml", resolved_config)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        run(args)
    except (OSError, ValueError, KeyError, AssertionError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
