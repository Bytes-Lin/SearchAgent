"""Qwen3 search-agent loop with native tool calling and auditable traces."""

from __future__ import annotations

import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import json
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils.tools import TOOL_SCHEMAS


_TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_INVALID_TOOL = "invalid_tool_call"
FINALIZATION_PROMPT = (
    "Search time is over. Do not call tools. Give a brief final answer using only "
    "the evidence already retrieved. If it is insufficient, say clearly that "
    "the answer cannot be determined from the available search results."
)


def unresolved_answer(question: str) -> str:
    """Explicit abstention if the answer-only model turn is empty or invalid."""

    if re.search(r"[\u3400-\u9fff]", question):
        return "根据现有检索结果，无法确定答案。"
    return "The available search results do not establish an answer."


SYSTEM_PROMPT = (
    "You are a search agent. Choose a suitable evidence source, taking any stated "
    "source preference into account. If evidence is "
    "insufficient, refine the query and search again. If a reference date is "
    "provided in the question, use it for relative dates. Do not invent evidence. "
    "When ready, give only a concise final answer without tool tags."
)

ROUTE_PROMPTS = {
    "local": (
        "For this question, prioritize evidence from the local knowledge base. "
        "If local evidence is missing or insufficient, refine the query or "
        "continue with web sources."
    ),
    "web": (
        "For this question, prioritize evidence from the web. If the first web "
        "results are insufficient, refine the web query; use the local knowledge "
        "base only when stable background is needed."
    ),
    "auto": (
        "Decide whether local knowledge or web sources are more appropriate. "
        "Try local retrieval first. If local retrieval does not provide useful evidence, "
        "continue with web search."
    ),
}


def build_system_prompt(episode: Mapping[str, Any]) -> str:
    """Expose only the assigned search route, never answer labels."""

    route = episode.get("search_route", "auto")
    if route not in ROUTE_PROMPTS:
        raise ValueError(f"invalid search_route: {route!r}")
    return f"{SYSTEM_PROMPT}\n\n{ROUTE_PROMPTS[route]}"


def load_agent_model(
    model_name: str = "Qwen/Qwen3-1.7B",
    *,
    cache_dir: str | Path | None = None,
    device: str | None = None,
) -> tuple[Any, Any]:
    """Load one causal LM and tokenizer for repeated evaluation episodes."""

    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA is unavailable, but device={device!r}")
    if device.startswith("cuda"):
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32
    cache_path = str(cache_dir) if cache_dir is not None else None
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, cache_dir=cache_path, dtype=dtype
    ).to(device)
    model.eval()
    return model, tokenizer


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    """Parse Qwen-style tool blocks; malformed attempts remain visible in logs."""

    blocks = _TOOL_CALL.findall(text)
    if text.count("<tool_call>") > len(blocks):
        blocks.append("")
    calls = []
    for block in blocks:
        try:
            payload = json.loads(block)
            if not isinstance(payload, dict):
                raise ValueError("tool call must be a JSON object")
            name = payload.get("name")
            arguments = payload.get("arguments")
            if not isinstance(name, str) or not name:
                raise ValueError("tool name must be a non-empty string")
            if not isinstance(arguments, dict):
                raise ValueError("tool arguments must be a JSON object")
            calls.append({"name": name, "arguments": arguments})
        except (json.JSONDecodeError, ValueError) as exc:
            calls.append(
                {"name": _INVALID_TOOL, "arguments": {}, "parse_error": str(exc)}
            )
    return calls


class SearchAgent:
    """Run bounded model/tool turns with an optional search-route hint."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        tool_handlers: Mapping[str, Callable[..., Any]],
        *,
        tool_schemas: Sequence[Mapping[str, Any]] = TOOL_SCHEMAS,
        model_name: str | None = None,
        max_turns: int = 8,
        max_new_tokens: int = 512,
        max_observation_chars: int = 6000,
    ) -> None:
        if min(max_turns, max_new_tokens) < 1:
            raise ValueError("turn and generation limits must be positive")
        if max_observation_chars < 64:
            raise ValueError("max_observation_chars must be at least 64")
        self.model = model
        self.tokenizer = tokenizer
        self.tool_handlers = dict(tool_handlers)
        self.tool_schemas = list(tool_schemas)
        self.model_name = model_name or getattr(
            getattr(model, "config", None), "_name_or_path", None
        )
        self.max_turns = max_turns
        self.max_new_tokens = max_new_tokens
        self.max_observation_chars = max_observation_chars

    def run(self, episode: Mapping[str, Any]) -> dict[str, Any]:
        """Return final answer, visible transcript, calls, and token counts."""

        question = episode["question"]
        if not isinstance(question, str) or not question.strip():
            raise ValueError("episode question must be a non-empty string")
        # The user turn contains no labels; only the system route hint may reveal mode.
        reference_date = episode.get("reference_date")
        prompt = question.strip()
        if isinstance(reference_date, str) and reference_date.strip():
            prompt = f"当前日期：{reference_date.strip()}\n\n问题：{prompt}"
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": build_system_prompt(episode)},
            {"role": "user", "content": prompt},
        ]
        calls: list[dict[str, Any]] = []
        model_outputs: list[str] = []
        response_trace: list[dict[str, Any]] = []
        generated_tokens = observation_tokens = 0
        final_answer = ""
        stop_reason = "max_turns"
        finalization_used = False

        for _ in range(self.max_turns):
            raw_text, token_count = self._generate(messages, allow_tools=True)
            generated_tokens += token_count
            model_outputs.append(raw_text)
            visible_text = _THINK.sub("", raw_text).strip()
            requested = parse_tool_calls(visible_text)
            response_trace.append(
                {
                    "completion_tokens": token_count,
                    "content_chars": len(raw_text),
                    "tool_call_count": len(requested),
                    "finalization": False,
                }
            )

            if not requested:
                final_answer = visible_text
                messages.append({"role": "assistant", "content": raw_text})
                stop_reason = "final_answer" if final_answer else "empty_output"
                break

            content = _TOOL_CALL.sub("", visible_text).strip()
            if "<tool_call>" in content:
                content = ""
            # The chat template needs structured assistant calls before tool replies.
            messages.append(
                {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": call["name"],
                                "arguments": call["arguments"],
                            },
                        }
                        for call in requested
                    ],
                }
            )
            for call in requested:
                name, arguments = call["name"], call["arguments"]
                if "parse_error" in call:
                    result = {"status": "error", "error": call["parse_error"]}
                elif name not in self.tool_handlers:
                    result = {"status": "error", "error": f"unknown tool: {name}"}
                else:
                    try:
                        result = self.tool_handlers[name](**arguments)
                    except Exception as exc:
                        # Failed tools become observations; do not abort the episode.
                        result = {
                            "status": "error",
                            "error": f"{type(exc).__name__}: {exc}",
                        }

                observation = self._format_observation(result)
                observation_tokens += len(
                    self.tokenizer.encode(observation, add_special_tokens=False)
                )
                messages.append({"role": "tool", "content": observation})
                calls.append({**call, "observation": observation})

        if stop_reason in {"max_turns", "empty_output"}:
            # This extra response is outside the ReACT budget and cannot use tools.
            finalization_used = True
            messages.append({"role": "user", "content": FINALIZATION_PROMPT})
            raw_text, token_count = self._generate(messages, allow_tools=False)
            generated_tokens += token_count
            model_outputs.append(raw_text)
            messages.append({"role": "assistant", "content": raw_text})
            visible_text = _THINK.sub("", raw_text).strip()
            requested = parse_tool_calls(visible_text)
            response_trace.append(
                {
                    "completion_tokens": token_count,
                    "content_chars": len(raw_text),
                    "tool_call_count": len(requested),
                    "finalization": True,
                }
            )
            if visible_text and not requested:
                final_answer = visible_text
                stop_reason = "final_answer_after_budget"
            else:
                final_answer = unresolved_answer(question)
                stop_reason = "fallback_no_answer"

        return {
            "episode_id": episode["episode_id"],
            "final_answer": final_answer,
            "tool_calls": calls,
            "messages": messages,
            "model_outputs": model_outputs,
            "response_trace": response_trace,
            "generated_tokens": generated_tokens,
            "observation_tokens": observation_tokens,
            "stop_reason": stop_reason,
            "finalization_used": finalization_used,
        }

    def _generate(
        self, messages: list[dict[str, Any]], *, allow_tools: bool
    ) -> tuple[str, int]:
        """Generate one model response, with tools hidden for finalization."""

        template_options = {"tools": self.tool_schemas} if allow_tools else {}
        inputs = self.tokenizer.apply_chat_template(
            messages,
            **template_options,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=False,
        ).to(self.model.device)
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.8,
                top_k=20,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        # Count generated tokens only, excluding the repeated chat prompt.
        token_ids = output[0, inputs["input_ids"].shape[-1] :]
        return self.tokenizer.decode(token_ids, skip_special_tokens=True), token_ids.numel()

    def _format_observation(self, result: Any) -> str:
        text = json.dumps(result, ensure_ascii=False, default=str)
        if len(text) <= self.max_observation_chars:
            return text
        # Truncate inside a JSON wrapper so the model still sees valid JSON.
        low, high = 0, len(text)
        while low < high:
            middle = (low + high + 1) // 2
            candidate = json.dumps(
                {"truncated": True, "preview": text[:middle]}, ensure_ascii=False
            )
            if len(candidate) <= self.max_observation_chars:
                low = middle
            else:
                high = middle - 1
        return json.dumps(
            {"truncated": True, "preview": text[:low]}, ensure_ascii=False
        )
