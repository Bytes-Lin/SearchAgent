"""Evaluate SearchAgent episodes and save per-question and aggregate metrics."""

from __future__ import annotations

import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import argparse
import gc
import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import yaml
from tqdm import tqdm

from eval.llm_judge import LocalAnswerJudge
from eval.metrics import (
    AnswerReranker,
    AnswerSimilarity,
    evaluate_episode,
    summarize_metrics,
)
from main.agent import SearchAgent, load_agent_model
from utils.search_engine import WebSearchEngine
from utils.tools import LocalSearchTool, WebSearchTool, build_tool_handlers


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "eval/eval_config.yaml"


def _load_config(path: Path) -> tuple[argparse.Namespace, str]:
    # All relative paths inside the YAML are based on the project root.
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
        "model_name",
        "device",
        "devices",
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
        "judge_device",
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
    if not isinstance(config["model_name"], str) or not config["model_name"].strip():
        raise ValueError("model_name must be a non-empty string")
    for key in ("device", "similarity_device", "rerank_device", "judge_device"):
        if config[key] is not None and (
            not isinstance(config[key], str) or not config[key].strip()
        ):
            raise ValueError(f"{key} must be a device string or null")
    devices = config["devices"]
    if devices is not None and (
        not isinstance(devices, list)
        or not devices
        or any(not isinstance(device, str) or not device for device in devices)
    ):
        raise ValueError("devices must be a non-empty list of device strings or null")
    if config["device"] is not None and devices is not None:
        raise ValueError("device and devices cannot both be set")
    if (
        devices is not None
        and len(devices) > 1
        and (
            len(set(devices)) != len(devices)
            or not all(device.startswith("cuda:") for device in devices)
        )
    ):
        raise ValueError("parallel inference requires distinct CUDA devices")

    for key in (
        "limit",
        "max_turns",
        "max_new_tokens",
        "max_observation_chars",
        "web_top_k",
        "rerank_max_length",
        "judge_max_tokens",
    ):
        value = config[key]
        if value is None and key == "limit":
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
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
    for key in ("web_request_interval", "web_timeout"):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise ValueError(f"{key} must be a non-negative number")
    if config["web_timeout"] == 0:
        raise ValueError("web_timeout must be positive")
    if not isinstance(config["answer_similarity"], bool):
        raise ValueError("answer_similarity must be true or false")
    for key in ("answer_rerank", "answer_judge"):
        if not isinstance(config[key], bool):
            raise ValueError(f"{key} must be true or false")
    if (
        not isinstance(config["rerank_model_name"], str)
        or not config["rerank_model_name"].strip()
    ):
        raise ValueError("rerank_model_name must be a non-empty model ID or path")
    judge_model = config["judge_model_name"]
    if judge_model is not None and (
        not isinstance(judge_model, str) or not judge_model.strip()
    ):
        raise ValueError("judge_model_name must be a model ID/path or null")
    if config["answer_judge"] and judge_model is None:
        raise ValueError("set judge_model_name when answer_judge is true")
    if isinstance(config["seed"], bool) or not isinstance(config["seed"], int):
        raise ValueError("seed must be an integer")
    return argparse.Namespace(**config), config_text


def _create_run_dir(output_dir: Path, split: str) -> Path:
    """Reserve a unique timestamped run directory without overwriting results."""

    timestamp = datetime.now().astimezone().strftime("%y%m%d_%H%M")
    suffix = 0
    while True:
        name = timestamp if suffix == 0 else f"{timestamp}_{suffix:02d}"
        run_dir = output_dir / name
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
            split_dir = run_dir / split
            split_dir.mkdir()
            return split_dir
        except FileExistsError:
            suffix += 1


def _load_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: expected an object")
            episode_id = record.get("episode_id")
            if not isinstance(episode_id, str) or not episode_id:
                raise ValueError(f"{path}:{line_number}: missing episode_id")
            if episode_id in records:
                raise ValueError(f"{path}:{line_number}: duplicate {episode_id}")
            records[episode_id] = record
    return records


def _assign_search_routes(
    selected: list[dict[str, Any]], guided_fraction: float, seed: int | None
) -> None:
    """Assign a reproducible guided/autonomous split within each task mode."""

    if not 0 <= guided_fraction <= 1:
        raise ValueError("guided_fraction must be between 0 and 1")
    groups: dict[str, list[dict[str, Any]]] = {"local": [], "web": []}
    for episode in selected:
        mode = episode.get("mode")
        if mode not in groups:
            raise ValueError(f"unsupported episode mode: {mode!r}")
        groups[mode].append(episode)
    auto_ids: set[str] = set()
    for group in groups.values():
        ranked = sorted(
            group,
            key=lambda episode: hashlib.sha256(
                f"{seed}:{episode['episode_id']}".encode("utf-8")
            ).digest(),
        )
        auto_count = round((1 - guided_fraction) * len(group))
        auto_ids.update(item["episode_id"] for item in ranked[:auto_count])
    for episode in selected:
        episode["search_route"] = (
            "auto" if episode["episode_id"] in auto_ids else episode["mode"]
        )


def evaluate_split(
    agent: Any | Sequence[Any],
    episodes_path: str | Path,
    labels_path: str | Path,
    output_dir: str | Path,
    *,
    similarity_scorer: AnswerSimilarity | None = None,
    rerank_scorer: AnswerReranker | None = None,
    answer_judge: Any | None = None,
    limit: int | None = None,
    seed: int | None = None,
    guided_fraction: float = 0.7,
    system_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a split using one or more independent agent replicas.

    Agents only receive Episode fields. Labels are joined after inference.
    Multiple agents run concurrently, each on its own single-thread worker.
    """

    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    agents = list(agent) if isinstance(agent, (list, tuple)) else [agent]
    if not agents:
        raise ValueError("at least one agent is required")

    episodes = _load_jsonl(Path(episodes_path))
    labels = _load_jsonl(Path(labels_path))
    if not episodes:
        raise ValueError("episode split is empty")
    if episodes.keys() != labels.keys():
        missing = set(episodes) - set(labels)
        extra = set(labels) - set(episodes)
        raise ValueError(
            f"episode/label IDs differ: missing={len(missing)}, extra={len(extra)}"
        )

    output_dir = Path(output_dir)
    details_path = output_dir / "details.jsonl"
    summary_path = output_dir / "summary.json"
    if details_path.exists() or summary_path.exists():
        raise FileExistsError(
            f"Evaluation output already exists in {output_dir}; choose another output directory"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = list(episodes.values())[:limit]
    _assign_search_routes(selected, guided_fraction, seed)
    rows: list[dict[str, Any]] = []
    api_error_count = api_usage_count = api_prompt_tokens = api_total_tokens = 0

    def record_run(handle: Any, episode: dict[str, Any], run: dict[str, Any]) -> None:
        nonlocal api_error_count, api_usage_count, api_prompt_tokens, api_total_tokens
        if run.get("stop_reason") == "api_error":
            api_error_count += 1
        if isinstance(run.get("api_total_tokens"), int) and isinstance(
            run.get("api_prompt_tokens"), int
        ):
            api_usage_count += 1
            api_prompt_tokens += run["api_prompt_tokens"]
            api_total_tokens += run["api_total_tokens"]
        label = labels[episode["episode_id"]]
        row = evaluate_episode(
            episode,
            label,
            run,
            similarity_scorer=similarity_scorer,
            rerank_scorer=rerank_scorer,
        )
        # Judge sees the references only after the agent has produced its final answer.
        judgment = None
        if answer_judge is not None:
            if run.get("stop_reason") in {"fallback_no_answer", "api_error"}:
                # A deterministic abstention or API failure is never a correct answer.
                judgment = {
                    "correct": False,
                    "raw_output": None,
                    "status": "agent_abstained",
                }
            else:
                judgment = answer_judge.judge(
                    run["final_answer"], label["gold_answers"]
                )
            row["llm_judge_correct"] = judgment["correct"]
        rows.append(row)
        # Put analysis fields first; labels are joined only after inference.
        detail = {
            "episode_id": episode["episode_id"],
            "question": episode["question"],
            "final_answer": run["final_answer"],
            "gold_answers": label["gold_answers"],
            "search_mode": episode["mode"],
            "search_mode_specified": episode["search_route"] != "auto",
            "search_route": episode["search_route"],
            "episode": episode,
            "run": run,
            "metrics": row,
        }
        if judgment is not None:
            detail["llm_judge"] = judgment
        handle.write(json.dumps(detail, ensure_ascii=False, default=str) + "\n")

    with (
        details_path.open("w", encoding="utf-8") as handle,
        tqdm(
            total=len(selected), desc=f"{Path(episodes_path).stem} 推理", unit="条"
        ) as progress,
    ):
        if len(agents) == 1:
            for episode in selected:
                run = agents[0].run(episode)
                record_run(handle, episode, run)
                progress.update(1)
        else:
            # Keep output ordered; progress counts fully scored episodes.
            with ExitStack() as stack:
                pools = [
                    stack.enter_context(ThreadPoolExecutor(max_workers=1))
                    for _ in agents
                ]
                futures = {
                    pools[index % len(agents)].submit(
                        agents[index % len(agents)].run, episode
                    ): index
                    for index, episode in enumerate(selected)
                }
                pending: dict[int, dict[str, Any]] = {}
                next_index = 0
                for future in as_completed(futures):
                    pending[futures[future]] = future.result()
                    while next_index in pending:
                        record_run(
                            handle, selected[next_index], pending.pop(next_index)
                        )
                        progress.update(1)
                        next_index += 1

    summary = summarize_metrics(rows)
    summary["by_search_route"] = {
        route: summarize_metrics(
            [
                row
                for episode, row in zip(selected, rows)
                if episode["search_route"] == route
            ]
        )["overall"]
        for route in ("local", "web", "auto")
        if any(episode["search_route"] == route for episode in selected)
    }
    summary["system"] = {
        "model": agents[0].model_name,
        "parallel_workers": len(agents),
        "devices": [
            str(
                getattr(
                    replica,
                    "device",
                    getattr(getattr(replica, "model", None), "device", "unknown"),
                )
            )
            for replica in agents
        ],
        "episodes_path": str(Path(episodes_path)),
        "labels_path": str(Path(labels_path)),
        "evaluated_count": len(rows),
        "answer_similarity_enabled": similarity_scorer is not None,
        "seed": seed,
        "routing": {
            "guided_fraction": guided_fraction,
            "counts": dict(Counter(episode["search_route"] for episode in selected)),
        },
        "max_turns": getattr(agents[0], "max_turns", None),
        "max_new_tokens": getattr(agents[0], "max_new_tokens", None),
        "max_observation_chars": getattr(agents[0], "max_observation_chars", None),
    }
    if any(hasattr(replica, "base_url") for replica in agents):
        summary["system"].update(
            {
                "api_error_count": api_error_count,
                "api_usage_complete_episodes": api_usage_count,
                "api_prompt_tokens": (
                    api_prompt_tokens if api_usage_count == len(rows) else None
                ),
                "api_total_tokens": (
                    api_total_tokens if api_usage_count == len(rows) else None
                ),
            }
        )
    if system_info:
        summary["system"].update(system_info)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return summary


def run_inference(args: argparse.Namespace, config_text: str) -> Path:
    """Save Agent traces without loading gold labels or scoring models."""

    devices = args.devices or [
        args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    ]
    run_dir = _create_run_dir(args.output_dir, args.split)
    (run_dir / "config.yaml").write_text(config_text, encoding="utf-8")
    print(f"Inference output: {run_dir}", flush=True)

    torch.manual_seed(args.seed)
    episodes_path = args.data_dir / "episodes" / f"{args.split}.jsonl"
    episodes = _load_jsonl(episodes_path)
    if not episodes:
        raise ValueError("episode split is empty")
    selected = list(episodes.values())[: args.limit]
    _assign_search_routes(selected, args.guided_fraction, args.seed)

    agents = []
    for device in devices:
        # Each device owns an independent Agent and local-search embedding model.
        local_search = LocalSearchTool(
            args.database_path,
            cache_dir=args.cache_dir,
            device=device,
            dtype=torch.float16 if device.startswith("cuda") else torch.float32,
        )
        web_search = WebSearchTool(
            WebSearchEngine(
                top_k=args.web_top_k,
                min_relevance_score=args.web_min_relevance_score,
                timeout=args.web_timeout,
                min_request_interval=args.web_request_interval,
            )
        )
        model, tokenizer = load_agent_model(
            args.model_name, cache_dir=args.cache_dir, device=device
        )
        agents.append(
            SearchAgent(
                model,
                tokenizer,
                build_tool_handlers(local_search, web_search),
                model_name=args.model_name,
                max_turns=args.max_turns,
                max_new_tokens=args.max_new_tokens,
                max_observation_chars=args.max_observation_chars,
            )
        )

    # Preserve dataset order even if independent devices finish out of order.
    with (
        (run_dir / "inference.jsonl").open("w", encoding="utf-8") as handle,
        tqdm(total=len(selected), desc=f"{args.split} 推理", unit="条") as progress,
    ):
        def record(index: int, result: dict[str, Any]) -> None:
            episode = selected[index]
            handle.write(
                json.dumps(
                    {
                        "episode_id": episode["episode_id"],
                        "episode": episode,
                        "run": result,
                    },
                    ensure_ascii=False,
                    default=str,
                )
                + "\n"
            )
            progress.update(1)

        if len(agents) == 1:
            for index, episode in enumerate(selected):
                record(index, agents[0].run(episode))
        else:
            with ExitStack() as stack:
                pools = [
                    stack.enter_context(ThreadPoolExecutor(max_workers=1))
                    for _ in agents
                ]
                futures = {
                    pools[index % len(agents)].submit(
                        agents[index % len(agents)].run, episode
                    ): index
                    for index, episode in enumerate(selected)
                }
                pending: dict[int, dict[str, Any]] = {}
                next_index = 0
                for future in as_completed(futures):
                    pending[futures[future]] = future.result()
                    while next_index in pending:
                        record(next_index, pending.pop(next_index))
                        next_index += 1

    # A manifest written last tells the score phase this inference is complete.
    manifest = {
        "backend": "local_transformers",
        "split": args.split,
        "model": args.model_name,
        "devices": devices,
        "parallel_workers": len(agents),
        "episodes_path": str(episodes_path),
        "labels_path": str(args.data_dir / "labels" / f"{args.split}.jsonl"),
        "evaluated_count": len(selected),
        "episode_ids": [episode["episode_id"] for episode in selected],
        "seed": args.seed,
        "guided_fraction": args.guided_fraction,
        "routing_counts": dict(Counter(item["search_route"] for item in selected)),
        "max_turns": args.max_turns,
        "max_new_tokens": args.max_new_tokens,
        "max_observation_chars": args.max_observation_chars,
    }
    (run_dir / "inference_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return run_dir


def score_inference(
    args: argparse.Namespace,
    config_text: str,
    run_dir: Path,
    score_output_dir: Path | None = None,
) -> dict[str, Any]:
    """Score saved runs in a separate process, one scoring model at a time."""

    manifest_path = run_dir / "inference_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"completed inference manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("backend") != "local_transformers":
        raise ValueError("score phase requires a local inference run")
    saved = _load_jsonl(run_dir / "inference.jsonl")
    if list(saved) != manifest["episode_ids"]:
        raise ValueError("inference log is incomplete or does not match its manifest")
    labels = _load_jsonl(Path(manifest["labels_path"]))
    missing = saved.keys() - labels.keys()
    if missing:
        raise ValueError(f"missing labels for {len(missing)} inferred episodes")

    output_dir = score_output_dir or run_dir
    if output_dir != run_dir and output_dir.exists():
        raise FileExistsError(f"score output directory already exists: {output_dir}")
    details_path = output_dir / "details.jsonl"
    summary_path = output_dir / "summary.json"
    if details_path.exists() or summary_path.exists():
        raise FileExistsError(
            f"scores already exist in {output_dir}; use --score-output-dir to rescore"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "score_config.yaml").write_text(config_text, encoding="utf-8")

    torch.manual_seed(args.seed)
    details = []
    rows = []
    # Core metrics are deterministic and need neither the Agent nor a scorer.
    for item in tqdm(saved.values(), desc="基础指标", unit="条"):
        episode, run = item["episode"], item["run"]
        label = labels[item["episode_id"]]
        row = evaluate_episode(episode, label, run)
        rows.append(row)
        details.append(
            {
                "episode_id": item["episode_id"],
                "question": episode["question"],
                "final_answer": run["final_answer"],
                "gold_answers": label["gold_answers"],
                "search_mode": episode["mode"],
                "search_mode_specified": episode["search_route"] != "auto",
                "search_route": episode["search_route"],
                "episode": episode,
                "run": run,
                "metrics": row,
            }
        )

    # Release each scoring model before loading the next one on the same GPU.
    if args.answer_similarity:
        scorer = AnswerSimilarity(cache_dir=args.cache_dir, device=args.similarity_device)
        for detail, row in tqdm(
            zip(details, rows), total=len(rows), desc="Embedding 评分", unit="条"
        ):
            row["answer_similarity"] = scorer.score(
                detail["final_answer"], detail["gold_answers"]
            )
        del scorer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if args.answer_rerank:
        scorer = AnswerReranker(
            model_name=args.rerank_model_name,
            cache_dir=args.cache_dir,
            device=args.rerank_device,
            max_length=args.rerank_max_length,
        )
        for detail, row in tqdm(
            zip(details, rows), total=len(rows), desc="Rerank 评分", unit="条"
        ):
            row["answer_rerank_score"] = scorer.score(
                detail["question"], detail["final_answer"], detail["gold_answers"]
            )
        del scorer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if args.answer_judge:
        judge = LocalAnswerJudge(
            model_name=args.judge_model_name,
            cache_dir=args.cache_dir,
            device=args.judge_device,
            max_tokens=args.judge_max_tokens,
        )
        for detail, row in tqdm(
            zip(details, rows), total=len(rows), desc="Judge 评分", unit="条"
        ):
            if detail["run"].get("stop_reason") in {"fallback_no_answer", "api_error"}:
                judgment = {
                    "correct": False,
                    "raw_output": None,
                    "status": "agent_abstained",
                }
            else:
                judgment = judge.judge(
                    detail["final_answer"], detail["gold_answers"]
                )
            row["llm_judge_correct"] = judgment["correct"]
            detail["llm_judge"] = judgment
        del judge
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    with details_path.open("w", encoding="utf-8") as handle:
        for detail in details:
            handle.write(json.dumps(detail, ensure_ascii=False, default=str) + "\n")

    summary = summarize_metrics(rows)
    summary["by_search_route"] = {
        route: summarize_metrics(
            [
                row
                for detail, row in zip(details, rows)
                if detail["search_route"] == route
            ]
        )["overall"]
        for route in ("local", "web", "auto")
        if any(detail["search_route"] == route for detail in details)
    }
    summary["system"] = {
        **manifest,
        "inference_dir": str(run_dir),
        "answer_similarity_enabled": args.answer_similarity,
        "similarity_device": args.similarity_device if args.answer_similarity else None,
        "answer_rerank_enabled": args.answer_rerank,
        "rerank_model_name": args.rerank_model_name if args.answer_rerank else None,
        "rerank_device": args.rerank_device if args.answer_rerank else None,
        "rerank_max_length": args.rerank_max_length if args.answer_rerank else None,
        "rerank_instruction": AnswerReranker.INSTRUCTION if args.answer_rerank else None,
        "answer_judge_enabled": args.answer_judge,
        "judge_model_name": args.judge_model_name if args.answer_judge else None,
        "judge_device": args.judge_device if args.answer_judge else None,
        "judge_max_tokens": args.judge_max_tokens if args.answer_judge else None,
        "accuracy_source": "llm_judge" if args.answer_judge else "exact_match",
    }
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Infer or score local SearchAgent runs")
    parser.add_argument("phase", choices=("infer", "score"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--run-dir", type=Path, help="completed inference split directory")
    parser.add_argument("--score-output-dir", type=Path, help="separate directory for rescoring")
    options = parser.parse_args()
    args, config_text = _load_config(options.config)
    if options.phase == "infer":
        if options.run_dir is not None or options.score_output_dir is not None:
            parser.error("--run-dir and --score-output-dir are only valid for score")
        run_inference(args, config_text)
    else:
        if options.run_dir is None:
            parser.error("score requires --run-dir")
        summary = score_inference(
            args,
            config_text,
            options.run_dir.resolve(),
            options.score_output_dir.resolve() if options.score_output_dir else None,
        )
        print(json.dumps(summary["overall"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
