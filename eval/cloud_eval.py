"""Evaluate OpenAI-compatible cloud models with the existing search tools."""

from __future__ import annotations

import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import argparse
import json
from pathlib import Path
from urllib.parse import urlsplit

import torch
import yaml

from eval.eval import PROJECT_ROOT, _create_run_dir, evaluate_split
from eval.llm_judge import CloudAnswerJudge
from eval.metrics import AnswerReranker, AnswerSimilarity
from main.cloud_agent import CloudSearchAgent, RequestPacer
from utils.search_engine import WebSearchEngine
from utils.tools import LocalSearchTool, WebSearchTool, build_tool_handlers


DEFAULT_CONFIG = PROJECT_ROOT / "eval/cloud_eval_config.yaml"


def _load_config(path: Path) -> tuple[argparse.Namespace, str]:
    """Load one cloud run configuration; paths are project-root relative."""

    config_text = path.read_text(encoding="utf-8")
    config = yaml.safe_load(config_text)
    if not isinstance(config, dict):
        raise ValueError(f"{path}: expected a YAML mapping")

    required = {
        "split",
        "data_dir",
        "output_dir",
        "database_path",
        "cache_dir",
        "base_url",
        "model_name",
        "api_key_env",
        "api_timeout",
        "api_max_retries",
        "api_request_interval",
        "parallel_workers",
        "max_tokens_field",
        "temperature",
        "extra_body",
        "local_device",
        "limit",
        "max_turns",
        "max_new_tokens",
        "max_observation_chars",
        "guided_fraction",
        "web_request_interval",
        "web_timeout",
        "web_top_k",
        "web_min_relevance_score",
        "answer_similarity",
        "similarity_device",
        "answer_rerank",
        "rerank_model_name",
        "rerank_device",
        "rerank_max_length",
        "answer_judge",
        "judge_model_name",
        "judge_max_tokens",
        "seed",
    }
    missing, unknown = required - config.keys(), config.keys() - required
    if missing or unknown:
        raise ValueError(
            f"{path}: missing keys={sorted(missing)}, unknown keys={sorted(unknown)}"
        )
    for key in ("data_dir", "output_dir", "database_path", "cache_dir"):
        value = config[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a non-empty path")
        config[key] = (PROJECT_ROOT / Path(value).expanduser()).resolve()
    if config["split"] not in {"train", "dev", "test"}:
        raise ValueError("split must be train, dev, or test")
    for key in ("base_url", "model_name", "api_key_env"):
        if not isinstance(config[key], str) or not config[key].strip():
            raise ValueError(f"{key} must be set in {path}")
    url = urlsplit(config["base_url"])
    if url.scheme not in {"http", "https"} or not url.netloc:
        raise ValueError("base_url must be an HTTP(S) API root, usually ending in /v1")
    if url.path.rstrip("/").endswith("/chat/completions"):
        raise ValueError("base_url must not include /chat/completions")
    if config["max_tokens_field"] not in {"max_tokens", "max_completion_tokens"}:
        raise ValueError("max_tokens_field must be max_tokens or max_completion_tokens")
    for key in ("local_device", "similarity_device", "rerank_device"):
        if config[key] is not None and (
            not isinstance(config[key], str) or not config[key].strip()
        ):
            raise ValueError(f"{key} must be a device string or null")
    for key in (
        "parallel_workers",
        "max_turns",
        "max_new_tokens",
        "max_observation_chars",
        "web_top_k",
        "api_max_retries",
        "limit",
        "seed",
        "rerank_max_length",
        "judge_max_tokens",
    ):
        value = config[key]
        if key == "limit" and value is None:
            continue
        minimum = 0 if key in {"api_max_retries", "seed"} else 1
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    if config["max_observation_chars"] < 64:
        raise ValueError("max_observation_chars must be at least 64")
    if not 0 <= config["web_min_relevance_score"] <= 1 or isinstance(config["web_min_relevance_score"], bool):
        raise ValueError("web_min_relevance_score must be between 0 and 1")
    if (
        isinstance(config["guided_fraction"], bool)
        or not isinstance(config["guided_fraction"], (int, float))
        or not 0 <= config["guided_fraction"] <= 1
    ):
        raise ValueError("guided_fraction must be between 0 and 1")
    for key in (
        "api_timeout",
        "api_request_interval",
        "web_timeout",
        "web_request_interval",
    ):
        value = config[key]
        minimum = 0 if key.endswith("interval") else 0.0
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or value < minimum
        ):
            raise ValueError(f"{key} must be a non-negative number")
        if key.endswith("timeout") and value == 0:
            raise ValueError(f"{key} must be positive")
    if config["temperature"] is not None and (
        isinstance(config["temperature"], bool)
        or not isinstance(config["temperature"], (int, float))
    ):
        raise ValueError("temperature must be a number or null")
    if not isinstance(config["extra_body"], dict):
        raise ValueError("extra_body must be a mapping")
    if not isinstance(config["answer_similarity"], bool):
        raise ValueError("answer_similarity must be true or false")
    if not isinstance(config["answer_rerank"], bool):
        raise ValueError("answer_rerank must be true or false")
    if not isinstance(config["answer_judge"], bool):
        raise ValueError("answer_judge must be true or false")
    if config["judge_model_name"] is not None and (
        not isinstance(config["judge_model_name"], str)
        or not config["judge_model_name"].strip()
    ):
        raise ValueError("judge_model_name must be a model ID or null")
    if (
        not isinstance(config["rerank_model_name"], str)
        or not config["rerank_model_name"].strip()
    ):
        raise ValueError("rerank_model_name must be a non-empty model ID or path")
    return argparse.Namespace(**config), config_text


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a cloud search agent")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args, config_text = _load_config(parser.parse_args().config)
    api_key = os.getenv(args.api_key_env)
    if not api_key:
        raise RuntimeError(f"Set the {args.api_key_env} environment variable first")

    local_device = args.local_device or (
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )
    run_dir = _create_run_dir(args.output_dir, args.split)
    (run_dir / "config.yaml").write_text(config_text, encoding="utf-8")
    print(f"Evaluation output: {run_dir}", flush=True)
    torch.manual_seed(args.seed)

    pacer = RequestPacer(args.api_request_interval)
    agents = []
    for _ in range(args.parallel_workers):
        # Independent API clients and local embedding stacks per worker.
        local_search = LocalSearchTool(
            args.database_path,
            cache_dir=args.cache_dir,
            device=local_device,
            dtype=torch.float16 if local_device.startswith("cuda") else torch.float32,
        )
        web_search = WebSearchTool(
            WebSearchEngine(
                top_k=args.web_top_k,
                min_relevance_score=args.web_min_relevance_score,
                timeout=args.web_timeout,
                min_request_interval=args.web_request_interval,
            )
        )
        agents.append(
            CloudSearchAgent(
                base_url=args.base_url,
                api_key=api_key,
                model_name=args.model_name,
                tool_handlers=build_tool_handlers(local_search, web_search),
                max_turns=args.max_turns,
                max_new_tokens=args.max_new_tokens,
                max_tokens_field=args.max_tokens_field,
                max_observation_chars=args.max_observation_chars,
                temperature=args.temperature,
                timeout=args.api_timeout,
                max_retries=args.api_max_retries,
                extra_body=args.extra_body,
                pacer=pacer,
            )
        )

    similarity_device = args.similarity_device or (
        "cpu" if args.parallel_workers > 1 else local_device
    )
    similarity_scorer = (
        AnswerSimilarity(cache_dir=args.cache_dir, device=similarity_device)
        if args.answer_similarity
        else None
    )
    rerank_device = args.rerank_device or similarity_device
    rerank_scorer = (
        AnswerReranker(
            model_name=args.rerank_model_name,
            cache_dir=args.cache_dir,
            device=rerank_device,
            max_length=args.rerank_max_length,
        )
        if args.answer_rerank
        else None
    )
    # Reuse the endpoint, client and pacer; the judge never receives search tools.
    answer_judge = (
        CloudAnswerJudge(
            client=agents[0].client,
            model_name=args.judge_model_name or args.model_name,
            max_tokens=args.judge_max_tokens,
            max_tokens_field=args.max_tokens_field,
            extra_body=agents[0].extra_body,
            pacer=pacer,
        )
        if args.answer_judge
        else None
    )
    summary = evaluate_split(
        agents,
        args.data_dir / "episodes" / f"{args.split}.jsonl",
        args.data_dir / "labels" / f"{args.split}.jsonl",
        run_dir,
        similarity_scorer=similarity_scorer,
        rerank_scorer=rerank_scorer,
        answer_judge=answer_judge,
        limit=args.limit,
        seed=args.seed,
        guided_fraction=args.guided_fraction,
        system_info={
            "backend": "openai_compatible_chat_completions",
            "base_url": args.base_url,
            "api_timeout": args.api_timeout,
            "api_max_retries": args.api_max_retries,
            "max_tokens_field": args.max_tokens_field,
            "answer_judge_enabled": args.answer_judge,
            "judge_model_name": answer_judge.model_name if answer_judge else None,
            "judge_max_tokens": args.judge_max_tokens if answer_judge else None,
            "accuracy_source": "llm_judge" if answer_judge else "exact_match",
            "answer_rerank_enabled": args.answer_rerank,
            "rerank_model_name": args.rerank_model_name if args.answer_rerank else None,
            "rerank_device": rerank_device if args.answer_rerank else None,
            "rerank_max_length": args.rerank_max_length if args.answer_rerank else None,
            "rerank_instruction": (
                AnswerReranker.INSTRUCTION if args.answer_rerank else None
            ),
        },
    )
    print(json.dumps(summary["overall"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
