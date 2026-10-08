"""Deterministic per-episode and aggregate metrics for the Search Agent.

An episode has `episode_id` and `mode` (`local` or `web`). Its label
has the same ID, `dataset`, `task_bucket`, and `gold_answers`. A run has
`final_answer`, parsed `tool_calls` (name/arguments), `generated_tokens`,
and `observation_tokens`. Counts must come from the agent loop; this module
does not estimate tokens from text.
"""

from __future__ import annotations

import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

SEARCH_TOOLS = frozenset({"search_local", "search_web"})
_ARTICLES = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_TOKENS = re.compile(
    r"-?\d+(?:[.,:/-]\d+)*(?:%)?|[\u3400-\u9fff]|[^\W_]+|%",
    re.UNICODE,
)


class AnswerSimilarity:
    """Qwen3 embedding cosine similarity, kept separate from answer accuracy.

    The same plain-text encoding is used for predictions and references;
    retrieval-specific query instructions are not used for this symmetric task.
    Instantiate once and reuse it across episodes.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Embedding-0.6B",
        *,
        cache_dir: str | Path | None = None,
        device: str | None = None,
        max_length: int = 512,
    ) -> None:
        if max_length < 1:
            raise ValueError("max_length must be positive")

        device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"CUDA is unavailable, but device={device!r}")

        self._torch = torch
        self.device = device
        self.max_length = max_length
        cache_path = str(cache_dir) if cache_dir is not None else None
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, cache_dir=cache_path, padding_side="left"
        )
        self.model = AutoModel.from_pretrained(
            model_name,
            cache_dir=cache_path,
            dtype=torch.float16 if device.startswith("cuda") else torch.float32,
        ).to(device)
        self.model.eval()

    def score(self, prediction: str, gold_answers: Sequence[str]) -> float:
        """Return the highest cosine similarity to any reference, or 0 if empty."""

        if not isinstance(prediction, str):
            raise TypeError("prediction must be a string")
        if isinstance(gold_answers, (str, bytes)) or not gold_answers:
            raise ValueError("gold_answers must contain at least one non-empty string")
        if any(
            not isinstance(answer, str) or not answer.strip() for answer in gold_answers
        ):
            raise ValueError("gold_answers must contain only non-empty strings")
        if not prediction.strip():
            return 0.0

        embeddings = self._embed(
            [prediction.strip(), *(answer.strip() for answer in gold_answers)]
        )
        return float((embeddings[1:] @ embeddings[0]).max().clamp(-1, 1).item())

    def _embed(self, texts: list[str]):
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)
        with self._torch.inference_mode():
            hidden = self.model(**inputs).last_hidden_state[:, -1].float()
            embeddings = self._torch.nn.functional.normalize(hidden, p=2, dim=1)
        return embeddings.cpu()


class AnswerReranker:
    """Qwen3 yes/no relevance score for an answer against a question and reference."""

    INSTRUCTION = (
        "Judge whether the Document gives the same answer to the question as the "
        "reference answer. Check numbers, units, dates, entities, and negation. "
        "A merely related or contradictory answer does not match."
    )
    PREFIX = (
        "<|im_start|>system\nJudge whether the Document meets the requirements "
        "based on the Query and the Instruct provided. Note that the answer can "
        "only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n"
    )
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Reranker-4B",
        *,
        cache_dir: str | Path | None = None,
        device: str | None = None,
        max_length: int = 2048,
    ) -> None:
        if (
            isinstance(max_length, bool)
            or not isinstance(max_length, int)
            or max_length < 1
        ):
            raise ValueError("max_length must be a positive integer")
        device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"CUDA is unavailable, but device={device!r}")
        cache_path = str(cache_dir) if cache_dir is not None else None
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, cache_dir=cache_path, padding_side="left"
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            cache_dir=cache_path,
            dtype=torch.float16 if device.startswith("cuda") else torch.float32,
        ).to(device)
        self.model.eval()
        self.false_id = self.tokenizer.convert_tokens_to_ids("no")
        self.true_id = self.tokenizer.convert_tokens_to_ids("yes")
        self.prefix_ids = self.tokenizer.encode(self.PREFIX, add_special_tokens=False)
        self.suffix_ids = self.tokenizer.encode(self.SUFFIX, add_special_tokens=False)
        if max_length <= len(self.prefix_ids) + len(self.suffix_ids):
            raise ValueError("max_length is too short for the reranker template")
        self.max_length = max_length

    def score(
        self, question: str, prediction: str, gold_answers: Sequence[str]
    ) -> float:
        """Return max yes/no relevance over references; empty predictions score zero."""

        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        if not isinstance(prediction, str):
            raise TypeError("prediction must be a string")
        if isinstance(gold_answers, (str, bytes)) or not gold_answers:
            raise ValueError("gold_answers must contain at least one non-empty string")
        if any(not isinstance(gold, str) or not gold.strip() for gold in gold_answers):
            raise ValueError("gold_answers must contain only non-empty strings")
        if not prediction.strip():
            return 0.0

        pairs = [
            f"<Instruct>: {self.INSTRUCTION}\n"
            f"<Query>: Question: {question.strip()}\nReference answer: {gold.strip()}\n"
            f"<Document>: {prediction.strip()}"
            for gold in gold_answers
        ]
        inputs = self.tokenizer(
            pairs,
            padding=False,
            truncation="longest_first",
            return_attention_mask=False,
            max_length=self.max_length - len(self.prefix_ids) - len(self.suffix_ids),
        )
        inputs["input_ids"] = [
            self.prefix_ids + ids + self.suffix_ids for ids in inputs["input_ids"]
        ]
        inputs = self.tokenizer.pad(inputs, padding=True, return_tensors="pt").to(
            self.device
        )
        # Official yes/no logit scoring; the result is relevance, not calibrated accuracy.
        with torch.inference_mode():
            logits = self.model(**inputs).logits[:, -1, :].float()
            scores = torch.stack(
                [logits[:, self.false_id], logits[:, self.true_id]], dim=1
            ).softmax(dim=1)[:, 1]
        return float(scores.max().item())


def normalize_answer(text: str) -> str:
    """Normalize case, articles and punctuation while preserving numeric syntax."""

    folded = text.casefold()
    characters = []
    for index, char in enumerate(folded):
        if not unicodedata.category(char).startswith("P"):
            characters.append(char)
        elif char in ".,:/" and 0 < index < len(folded) - 1:
            if folded[index - 1].isdigit() and folded[index + 1].isdigit():
                characters.append(char)
        elif char == "-" and index + 1 < len(folded):
            if folded[index + 1].isdigit():
                characters.append(char)
        elif char == "%" and index > 0 and folded[index - 1].isdigit():
            characters.append(char)
    return " ".join(_ARTICLES.sub(" ", "".join(characters)).split())


def answer_quality(prediction: str, gold_answers: Sequence[str]) -> dict[str, float]:
    """Best normalized EM and token F1 over all accepted references.

    Han characters count as individual tokens; other words remain whole.
    These lexical scores do not claim semantic or temporal equivalence.
    """

    if not isinstance(prediction, str):
        raise TypeError("prediction must be a string")
    if isinstance(gold_answers, (str, bytes)) or not gold_answers:
        raise ValueError("gold_answers must contain at least one non-empty string")
    if any(
        not isinstance(answer, str) or not answer.strip() for answer in gold_answers
    ):
        raise ValueError("gold_answers must contain only non-empty strings")

    normalized_prediction = normalize_answer(prediction)
    normalized_gold = [normalize_answer(answer) for answer in gold_answers]
    if any(not answer for answer in normalized_gold):
        raise ValueError("gold_answers must remain non-empty after normalization")
    exact_match = float(normalized_prediction in normalized_gold)

    prediction_tokens = _TOKENS.findall(normalized_prediction)
    prediction_counts = Counter(prediction_tokens)
    f1 = 0.0
    for reference in normalized_gold:
        reference_tokens = _TOKENS.findall(reference)
        if not prediction_tokens or not reference_tokens:
            score = float(prediction_tokens == reference_tokens)
        else:
            overlap = sum((prediction_counts & Counter(reference_tokens)).values())
            score = 2 * overlap / (len(prediction_tokens) + len(reference_tokens))
        f1 = max(f1, score)
    return {"exact_match": exact_match, "f1": f1}


def tool_use_metrics(
    tool_calls: Sequence[Mapping[str, Any]], mode: str
) -> dict[str, int | float]:
    """Score calls against the expected search tool for this episode.

    A valid call uses the mode's search tool with exactly one non-empty string
    query. Rates use all calls for validity and search calls for query metrics.
    Duplicate queries are repeated (tool name, casefolded/trimmed query) pairs.
    """

    if mode not in {"local", "web"}:
        raise ValueError("mode must be 'local' or 'web'")
    if isinstance(tool_calls, (str, bytes)) or not isinstance(tool_calls, Sequence):
        raise TypeError("tool_calls must be a sequence")

    expected_tool = f"search_{mode}"
    search_calls = valid_calls = non_empty_queries = repeated_queries = 0
    seen_queries: set[tuple[str, str]] = set()

    for call in tool_calls:
        name = call.get("name") if isinstance(call, Mapping) else None
        arguments = call.get("arguments") if isinstance(call, Mapping) else None
        arguments = arguments if isinstance(arguments, Mapping) else {}
        query = arguments.get("query")
        non_empty = isinstance(query, str) and bool(query.strip())

        if isinstance(name, str) and name in SEARCH_TOOLS:
            search_calls += 1
            if non_empty:
                non_empty_queries += 1
                key = (name, " ".join(query.casefold().split()))
                if key in seen_queries:
                    repeated_queries += 1
                seen_queries.add(key)

        if name == expected_tool and set(arguments) == {"query"} and non_empty:
            valid_calls += 1

    count = len(tool_calls)
    return {
        "tool_calls": count,
        "search_calls": search_calls,
        "valid_tool_calls": valid_calls,
        "non_empty_queries": non_empty_queries,
        "repeated_queries": repeated_queries,
        "tool_validity_rate": valid_calls / count if count else 0.0,
        "query_non_empty_rate": (
            non_empty_queries / search_calls if search_calls else 0.0
        ),
        "repeated_query_rate": repeated_queries / search_calls if search_calls else 0.0,
    }


def token_usage_metrics(
    generated_tokens: int | None, observation_tokens: int | None
) -> dict[str, int | None]:
    """Keep token categories separate; unknown cloud counts stay unknown."""

    for name, value in (
        ("generated_tokens", generated_tokens),
        ("observation_tokens", observation_tokens),
    ):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 0
        ):
            raise ValueError(f"{name} must be a non-negative integer or None")
    return {
        "generated_tokens": generated_tokens,
        "observation_tokens": observation_tokens,
        "total_tokens": (
            generated_tokens + observation_tokens
            if generated_tokens is not None and observation_tokens is not None
            else None
        ),
    }


def evaluate_episode(
    episode: Mapping[str, Any],
    label: Mapping[str, Any],
    run: Mapping[str, Any],
    *,
    similarity_scorer: AnswerSimilarity | None = None,
    rerank_scorer: AnswerReranker | None = None,
) -> dict[str, Any]:
    """Calculate the four core dimensions for one completed agent run.

    Each search-tool invocation is one search step, including failed calls;
    non-search distractor calls are counted under tool use but not steps.
    An episode is successful when normalized exact match equals one.
    """

    episode_id = episode["episode_id"]
    if episode_id != label["episode_id"]:
        raise ValueError("episode and label IDs do not match")
    if "episode_id" in run and episode_id != run["episode_id"]:
        raise ValueError("episode and run IDs do not match")

    answer = answer_quality(run["final_answer"], label["gold_answers"])
    answer_similarity = (
        similarity_scorer.score(run["final_answer"], label["gold_answers"])
        if similarity_scorer is not None
        else None
    )
    tools = tool_use_metrics(run["tool_calls"], episode["mode"])
    tokens = token_usage_metrics(run["generated_tokens"], run["observation_tokens"])
    row = {
        "episode_id": episode_id,
        "dataset": label["dataset"],
        "task_bucket": label["task_bucket"],
        "mode": episode["mode"],
        **answer,
        "answer_similarity": answer_similarity,
        **tools,
        "search_steps": tools["search_calls"],
        **tokens,
    }
    if rerank_scorer is not None:
        row["answer_rerank_score"] = rerank_scorer.score(
            episode["question"], run["final_answer"], label["gold_answers"]
        )
    return row


def aggregate_metrics(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, int | float | None]:
    """Macro-average per episode; use call-weighted rates for tool behavior."""

    if not rows:
        raise ValueError("rows must contain at least one evaluated episode")
    count = len(rows)
    tool_calls = sum(row["tool_calls"] for row in rows)
    search_calls = sum(row["search_calls"] for row in rows)
    judged = "llm_judge_correct" in rows[0]
    is_correct = (
        (lambda row: row["llm_judge_correct"] is True)
        if judged
        else (lambda row: row["exact_match"] == 1.0)
    )
    successful_steps = [row["search_steps"] for row in rows if is_correct(row)]
    failed_steps = [row["search_steps"] for row in rows if not is_correct(row)]
    similarities = [
        row["answer_similarity"]
        for row in rows
        if row.get("answer_similarity") is not None
    ]

    def token_total(name: str) -> int | None:
        values = [row[name] for row in rows]
        return sum(values) if all(value is not None for value in values) else None

    generated_total = token_total("generated_tokens")
    observation_total = token_total("observation_tokens")
    total_tokens = token_total("total_tokens")

    result = {
        "count": count,
        "accuracy": sum(is_correct(row) for row in rows) / count,
        "f1": sum(row["f1"] for row in rows) / count,
        "avg_answer_similarity": (
            sum(similarities) / len(similarities) if similarities else None
        ),
        "answer_similarity_count": len(similarities),
        "tool_validity_rate": (
            sum(row["valid_tool_calls"] for row in rows) / tool_calls
            if tool_calls
            else 0.0
        ),
        "avg_tool_calls": tool_calls / count,
        "repeated_query_rate": (
            sum(row["repeated_queries"] for row in rows) / search_calls
            if search_calls
            else 0.0
        ),
        "query_non_empty_rate": (
            sum(row["non_empty_queries"] for row in rows) / search_calls
            if search_calls
            else 0.0
        ),
        "avg_search_steps": search_calls / count,
        "avg_successful_steps": (
            sum(successful_steps) / len(successful_steps) if successful_steps else None
        ),
        "avg_failed_steps": (
            sum(failed_steps) / len(failed_steps) if failed_steps else None
        ),
        "avg_generated_tokens": generated_total / count if generated_total is not None else None,
        "avg_observation_tokens": observation_total / count if observation_total is not None else None,
        "avg_total_tokens": total_tokens / count if total_tokens is not None else None,
        "total_generated_tokens": generated_total,
        "total_observation_tokens": observation_total,
        "total_tokens": total_tokens,
    }
    rerank_scores = [
        row["answer_rerank_score"]
        for row in rows
        if row.get("answer_rerank_score") is not None
    ]
    if rerank_scores:
        result["avg_answer_rerank_score"] = sum(rerank_scores) / len(rerank_scores)
        result["answer_rerank_count"] = len(rerank_scores)
    if judged:
        result["exact_match_accuracy"] = sum(row["exact_match"] for row in rows) / count
        result["llm_judge_valid_count"] = sum(
            row["llm_judge_correct"] is not None for row in rows
        )
        result["llm_judge_invalid_count"] = count - result["llm_judge_valid_count"]
    return result


def summarize_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return overall, per-dataset, and local/web × single/multi summaries."""

    overall = aggregate_metrics(rows)
    by_dataset: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_task_type: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_dataset[row["dataset"]].append(row)
        by_task_type[f'{row["mode"]}_{row["task_bucket"]}'].append(row)
    return {
        "overall": overall,
        "by_dataset": {
            name: aggregate_metrics(group) for name, group in sorted(by_dataset.items())
        },
        "by_task_type": {
            name: aggregate_metrics(group)
            for name, group in sorted(by_task_type.items())
        },
    }
