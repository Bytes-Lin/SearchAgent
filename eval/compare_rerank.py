"""Offline, paired comparison of Qwen3-Reranker-0.6B and 4B on saved answers.

Run with ``python -m eval.compare_rerank --details ... --output-dir ...``.
Both models use the same AnswerReranker input template and max_length. Optional
human judgments are JSONL records with ``episode_id`` and boolean ``correct``.
"""

from __future__ import annotations

import argparse
import gc
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any

import torch
from tqdm import tqdm

from eval.metrics import AnswerReranker


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_details(path: Path) -> list[dict[str, Any]]:
    rows = []
    seen = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            episode_id = row.get("episode_id")
            if not isinstance(episode_id, str) or episode_id in seen:
                raise ValueError(f"{path}:{line_number}: missing or duplicate episode_id")
            if not isinstance(row.get("question"), str) or not row["question"].strip():
                raise ValueError(f"{path}:{line_number}: missing question")
            if not isinstance(row.get("final_answer"), str):
                raise ValueError(f"{path}:{line_number}: missing final_answer")
            gold = row.get("gold_answers")
            if not isinstance(gold, list) or not gold or any(
                not isinstance(answer, str) or not answer.strip() for answer in gold
            ):
                raise ValueError(f"{path}:{line_number}: invalid gold_answers")
            metrics = row.get("metrics")
            if not isinstance(metrics, dict) or not isinstance(
                metrics.get("dataset"), str
            ):
                raise ValueError(f"{path}:{line_number}: missing metrics.dataset")
            seen.add(episode_id)
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no records")
    return rows


def load_judgments(path: Path, episode_ids: set[str]) -> dict[str, bool]:
    judgments = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            episode_id, correct = item.get("episode_id"), item.get("correct")
            if episode_id not in episode_ids or episode_id in judgments:
                raise ValueError(f"{path}:{line_number}: unknown or duplicate episode_id")
            if not isinstance(correct, bool):
                raise ValueError(f"{path}:{line_number}: correct must be true or false")
            judgments[episode_id] = correct
    return judgments


def score_model(
    model_name: str,
    rows: list[dict[str, Any]],
    *,
    cache_dir: Path,
    device: str,
    max_length: int,
    description: str,
) -> list[float]:
    # Score sequentially so the 4B model never shares memory with the 0.6B model.
    scorer = AnswerReranker(
        model_name=model_name,
        cache_dir=cache_dir,
        device=device,
        max_length=max_length,
    )
    scores = [
        scorer.score(row["question"], row["final_answer"], row["gold_answers"])
        for row in tqdm(rows, desc=description, unit="条")
    ]
    del scorer
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return scores


def score_summary(rows: list[dict[str, Any]]) -> dict[str, int | float | None]:
    nonempty = [row for row in rows if row["final_answer"].strip()]
    return {
        "count": len(rows),
        "nonempty_count": len(nonempty),
        "mean_0_6b": mean(row["rerank_0_6b"] for row in rows),
        "mean_4b": mean(row["rerank_4b"] for row in rows),
        "mean_nonempty_0_6b": (
            mean(row["rerank_0_6b"] for row in nonempty) if nonempty else None
        ),
        "mean_nonempty_4b": (
            mean(row["rerank_4b"] for row in nonempty) if nonempty else None
        ),
        "median_0_6b": median(row["rerank_0_6b"] for row in rows),
        "median_4b": median(row["rerank_4b"] for row in rows),
        "nonempty_ge_0_95_0_6b": sum(row["rerank_0_6b"] >= 0.95 for row in nonempty),
        "nonempty_ge_0_95_4b": sum(row["rerank_4b"] >= 0.95 for row in nonempty),
        "mean_abs_delta": mean(abs(row["delta_4b_minus_0_6b"]) for row in rows),
    }


def auc(rows: list[dict[str, Any]], score_key: str) -> float | None:
    positives = [row[score_key] for row in rows if row["manual_correct"] is True]
    negatives = [row[score_key] for row in rows if row["manual_correct"] is False]
    if not positives or not negatives:
        return None
    return sum(
        1.0 if positive > negative else 0.5 if positive == negative else 0.0
        for positive in positives
        for negative in negatives
    ) / (len(positives) * len(negatives))


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--small-model", default="Qwen/Qwen3-Reranker-0.6B")
    parser.add_argument("--large-model", default="Qwen/Qwen3-Reranker-4B")
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT.parent / "model")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--judgments", type=Path, help="JSONL: episode_id + boolean correct")
    parser.add_argument("--review-top-k", type=int, default=30)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {args.output_dir}")
    if args.review_top_k < 0:
        raise ValueError("review-top-k must be non-negative")
    rows = load_details(args.details)
    judgments = (
        load_judgments(args.judgments, {row["episode_id"] for row in rows})
        if args.judgments
        else {}
    )

    small_scores = score_model(
        args.small_model, rows, cache_dir=args.cache_dir, device=args.device,
        max_length=args.max_length, description="Reranker 0.6B",
    )
    large_scores = score_model(
        args.large_model, rows, cache_dir=args.cache_dir, device=args.device,
        max_length=args.max_length, description="Reranker 4B",
    )

    results = []
    for row, small, large in zip(rows, small_scores, large_scores):
        metrics = row.get("metrics") or {}
        results.append({
            "episode_id": row["episode_id"],
            "dataset": metrics.get("dataset"),
            "question": row["question"],
            "gold_answers": row["gold_answers"],
            "final_answer": row["final_answer"],
            "exact_match": metrics.get("exact_match"),
            "f1": metrics.get("f1"),
            "embedding_similarity": metrics.get("answer_similarity"),
            "recorded_rerank_0_6b": metrics.get("answer_rerank_score"),
            "rerank_0_6b": small,
            "rerank_4b": large,
            "delta_4b_minus_0_6b": large - small,
            "manual_correct": judgments.get(row["episode_id"]),
        })

    by_dataset = defaultdict(list)
    for row in results:
        by_dataset[row["dataset"]].append(row)
    recorded_deltas = [
        abs(row["rerank_0_6b"] - row["recorded_rerank_0_6b"])
        for row in results if row["recorded_rerank_0_6b"] is not None
    ]
    summary = {
        "source_details": str(args.details.resolve()),
        "model_0_6b": args.small_model,
        "model_4b": args.large_model,
        "device": args.device,
        "max_length": args.max_length,
        "instruction": AnswerReranker.INSTRUCTION,
        "note": "Rerank scores measure relevance, not calibrated answer correctness.",
        "overall": score_summary(results),
        "by_dataset": {name: score_summary(group) for name, group in sorted(by_dataset.items())},
        "max_0_6b_recompute_difference": max(recorded_deltas) if recorded_deltas else None,
    }
    if judgments:
        labeled = [row for row in results if row["manual_correct"] is not None]
        nonempty_labeled = [row for row in labeled if row["final_answer"].strip()]
        summary["manual_judgments"] = {
            "count": len(labeled),
            "positive_count": sum(row["manual_correct"] for row in labeled),
            "auc_0_6b": auc(labeled, "rerank_0_6b"),
            "auc_4b": auc(labeled, "rerank_4b"),
            "nonempty_count": len(nonempty_labeled),
            "nonempty_auc_0_6b": auc(nonempty_labeled, "rerank_0_6b"),
            "nonempty_auc_4b": auc(nonempty_labeled, "rerank_4b"),
        }

    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.output_dir / "scores.jsonl", results)
    review = sorted(
        (row for row in results if row["final_answer"].strip()),
        key=lambda row: abs(row["delta_4b_minus_0_6b"]), reverse=True,
    )[:args.review_top_k]
    write_jsonl(args.output_dir / "review.jsonl", review)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
