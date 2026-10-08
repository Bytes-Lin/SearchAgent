"""Search-agent loop for OpenAI-compatible Chat Completions endpoints."""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from openai import APIError, APIStatusError, OpenAI

from main.agent import (
    FINALIZATION_PROMPT,
    build_system_prompt,
    parse_tool_calls,
    unresolved_answer,
)
from utils.tools import TOOL_SCHEMAS


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


class RequestPacer:
    """Space API request starts across parallel agent workers."""

    def __init__(self, interval: float) -> None:
        if interval < 0:
            raise ValueError("request interval cannot be negative")
        self.interval = interval
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait(self) -> None:
        with self._lock:
            delay = self._next_allowed - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self._next_allowed = time.monotonic() + self.interval


class CloudSearchAgent:
    """Run the existing search tools through a remote function-calling model."""

    device = "api"

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model_name: str,
        tool_handlers: Mapping[str, Callable[..., Any]],
        tool_schemas: Sequence[Mapping[str, Any]] = TOOL_SCHEMAS,
        max_turns: int = 8,
        max_new_tokens: int = 512,
        max_tokens_field: str = "max_tokens",
        max_observation_chars: int = 6000,
        temperature: float | None = None,
        timeout: float = 60.0,
        max_retries: int = 2,
        extra_body: Mapping[str, Any] | None = None,
        pacer: RequestPacer | None = None,
        client: OpenAI | None = None,
    ) -> None:
        if not all((base_url, api_key, model_name)):
            raise ValueError("base_url, api_key and model_name are required")
        if min(max_turns, max_new_tokens) < 1:
            raise ValueError("turn and generation limits must be positive")
        if max_observation_chars < 64 or timeout <= 0:
            raise ValueError("observation limit or timeout is invalid")
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative")
        if max_tokens_field not in {"max_tokens", "max_completion_tokens"}:
            raise ValueError("max_tokens_field is unsupported")
        extra_body = dict(extra_body or {})
        if extra_body.keys() & {
            "model",
            "messages",
            "tools",
            "tool_choice",
            "max_tokens",
            "max_completion_tokens",
            "temperature",
        }:
            raise ValueError("extra_body cannot override core request fields")
        chat_template_kwargs = extra_body.get("chat_template_kwargs", {})
        if not isinstance(chat_template_kwargs, Mapping):
            raise ValueError("chat_template_kwargs must be a mapping")
        extra_body["chat_template_kwargs"] = {
            **chat_template_kwargs,
            "enable_thinking": False,
        }

        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.tool_handlers = dict(tool_handlers)
        self.tool_schemas = list(tool_schemas)
        self.max_turns = max_turns
        self.max_new_tokens = max_new_tokens
        self.max_tokens_field = max_tokens_field
        self.max_observation_chars = max_observation_chars
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries
        self.extra_body = extra_body
        self.pacer = pacer
        self.client = client or OpenAI(
            api_key=api_key,
            base_url=self.base_url,
            timeout=timeout,
            max_retries=max_retries,
        )

    def run(self, episode: Mapping[str, Any]) -> dict[str, Any]:
        question = episode["question"]
        if not isinstance(question, str) or not question.strip():
            raise ValueError("episode question must be a non-empty string")
        # Only the assigned route hint may reveal task mode; answers stay private.
        prompt = question.strip()
        reference_date = episode.get("reference_date")
        if isinstance(reference_date, str) and reference_date.strip():
            prompt = f"当前日期：{reference_date.strip()}\n\n问题：{prompt}"
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": build_system_prompt(episode)},
            {"role": "user", "content": prompt},
        ]
        calls: list[dict[str, Any]] = []
        model_outputs: list[str] = []
        response_trace: list[dict[str, Any]] = []
        completion_tokens = prompt_tokens = total_api_tokens = 0
        usage_complete = True
        final_answer = ""
        stop_reason = "max_turns"
        error: str | None = None
        finalization_used = False

        for _ in range(self.max_turns):
            try:
                response = self._complete(messages)
                choices = response["choices"]
                message = choices[0]["message"]
                if not isinstance(message, dict):
                    raise ValueError("response message is not an object")
            except APIStatusError as exc:
                # Invalid credentials, model names and request schemas must fail fast.
                if exc.status_code in {400, 401, 403, 404, 422}:
                    raise
                stop_reason, error = "api_error", str(exc)[:500]
                usage_complete = False
                break
            except (APIError, KeyError, IndexError, TypeError, ValueError) as exc:
                stop_reason, error = "api_error", str(exc)[:500]
                usage_complete = False
                break

            usage = response.get("usage")
            if isinstance(usage, dict) and all(
                isinstance(usage.get(key), int) and not isinstance(usage[key], bool)
                for key in ("prompt_tokens", "completion_tokens")
            ):
                prompt_tokens += usage["prompt_tokens"]
                completion_tokens += usage["completion_tokens"]
                total_api_tokens += usage.get(
                    "total_tokens", usage["prompt_tokens"] + usage["completion_tokens"]
                )
            else:
                usage_complete = False

            content = message.get("content") or ""
            if not isinstance(content, str):
                content = ""
            model_outputs.append(content)
            visible_text = _THINK.sub("", content).strip()
            requested = message.get("tool_calls") or []
            # Keep response metadata, not hidden reasoning text, for diagnosis.
            reasoning = message.get("reasoning_content")
            response_trace.append(
                {
                    "finish_reason": choices[0].get("finish_reason"),
                    "completion_tokens": (
                        usage.get("completion_tokens")
                        if isinstance(usage, dict)
                        else None
                    ),
                    "content_chars": len(content),
                    "reasoning_content_chars": (
                        len(reasoning) if isinstance(reasoning, str) else None
                    ),
                    "tool_call_count": (
                        len(requested) if isinstance(requested, list) else None
                    ),
                }
            )
            if not requested:
                final_answer = visible_text
                messages.append({"role": "assistant", "content": content})
                stop_reason = "final_answer" if final_answer else "empty_output"
                break
            if not isinstance(requested, list):
                stop_reason, error = "api_error", "tool_calls must be a list"
                break

            # Preserve the assistant call IDs; each tool reply must reference one.
            assistant_calls = []
            parsed_calls = []
            for call in requested:
                if not isinstance(call, dict) or not isinstance(call.get("id"), str):
                    stop_reason, error = "api_error", "invalid tool call ID"
                    break
                function = call.get("function") or {}
                name = function.get("name", "")
                raw_arguments = function.get("arguments", "{}")
                if isinstance(raw_arguments, dict):
                    raw_arguments = json.dumps(raw_arguments, ensure_ascii=False)
                if not isinstance(name, str) or not isinstance(raw_arguments, str):
                    stop_reason, error = "api_error", "invalid tool call payload"
                    break
                assistant_calls.append(
                    {
                        "id": call["id"],
                        "type": "function",
                        "function": {"name": name, "arguments": raw_arguments},
                    }
                )
                try:
                    arguments = json.loads(raw_arguments)
                    if not isinstance(arguments, dict):
                        raise ValueError("tool arguments must be a JSON object")
                    parsed_calls.append(
                        {"id": call["id"], "name": name, "arguments": arguments}
                    )
                except (json.JSONDecodeError, ValueError) as exc:
                    parsed_calls.append(
                        {
                            "id": call["id"],
                            "name": name,
                            "arguments": {},
                            "parse_error": str(exc),
                        }
                    )
            if error:
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": content or None,
                    "tool_calls": assistant_calls,
                }
            )
            for call in parsed_calls:
                name, arguments = call["name"], call["arguments"]
                if "parse_error" in call:
                    result = {"status": "error", "error": call["parse_error"]}
                elif name not in self.tool_handlers:
                    result = {"status": "error", "error": f"unknown tool: {name}"}
                else:
                    try:
                        result = self.tool_handlers[name](**arguments)
                    except Exception as exc:
                        result = {
                            "status": "error",
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                observation = self._format_observation(result)
                messages.append(
                    {"role": "tool", "tool_call_id": call["id"], "content": observation}
                )
                calls.append({**call, "observation": observation})

        if stop_reason in {"max_turns", "empty_output"}:
            # One answer-only response after the ReACT budget; no more tool calls.
            finalization_used = True
            messages.append({"role": "user", "content": FINALIZATION_PROMPT})
            try:
                response = self._complete(messages, allow_tools=False)
                choice = response["choices"][0]
                message = choice["message"]
                if not isinstance(message, dict):
                    raise ValueError("response message is not an object")
                usage = response.get("usage")
                if isinstance(usage, dict) and all(
                    isinstance(usage.get(key), int) and not isinstance(usage[key], bool)
                    for key in ("prompt_tokens", "completion_tokens")
                ):
                    prompt_tokens += usage["prompt_tokens"]
                    completion_tokens += usage["completion_tokens"]
                    total_api_tokens += usage.get(
                        "total_tokens", usage["prompt_tokens"] + usage["completion_tokens"]
                    )
                else:
                    usage_complete = False
                content = message.get("content") or ""
                if not isinstance(content, str):
                    content = ""
                model_outputs.append(content)
                reasoning = message.get("reasoning_content")
                requested = message.get("tool_calls") or []
                response_trace.append(
                    {
                        "finish_reason": choice.get("finish_reason"),
                        "completion_tokens": (
                            usage.get("completion_tokens")
                            if isinstance(usage, dict)
                            else None
                        ),
                        "content_chars": len(content),
                        "reasoning_content_chars": (
                            len(reasoning) if isinstance(reasoning, str) else None
                        ),
                        "tool_call_count": (
                            len(requested) if isinstance(requested, list) else None
                        ),
                        "finalization": True,
                    }
                )
                messages.append({"role": "assistant", "content": content})
                visible_text = _THINK.sub("", content).strip()
                if visible_text and not requested and not parse_tool_calls(visible_text):
                    final_answer = visible_text
                    stop_reason = "final_answer_after_budget"
                else:
                    final_answer = unresolved_answer(question)
                    stop_reason = "fallback_no_answer"
            except APIStatusError as exc:
                if exc.status_code in {400, 401, 403, 404, 422}:
                    raise
                stop_reason, error = "api_error", str(exc)[:500]
                usage_complete = False
                final_answer = unresolved_answer(question)
            except (APIError, KeyError, IndexError, TypeError, ValueError) as exc:
                stop_reason, error = "api_error", str(exc)[:500]
                usage_complete = False
                final_answer = unresolved_answer(question)

        return {
            "episode_id": episode["episode_id"],
            "final_answer": final_answer,
            "tool_calls": calls,
            "messages": messages,
            "model_outputs": model_outputs,
            "response_trace": response_trace,
            "generated_tokens": completion_tokens if usage_complete else None,
            # A provider's prompt_tokens cannot isolate tool-observation tokens.
            "observation_tokens": None,
            "api_prompt_tokens": prompt_tokens if usage_complete else None,
            "api_total_tokens": total_api_tokens if usage_complete else None,
            "stop_reason": stop_reason,
            "error": error,
            "finalization_used": finalization_used,
        }

    def _complete(
        self, messages: list[dict[str, Any]], *, allow_tools: bool = True
    ) -> dict[str, Any]:
        request = {
            "model": self.model_name,
            "messages": messages,
            "tools": self.tool_schemas,
            "tool_choice": "auto" if allow_tools else "none",
            self.max_tokens_field: self.max_new_tokens,
            "extra_body": self.extra_body,
        }
        if self.temperature is not None:
            request["temperature"] = self.temperature
        if self.pacer is not None:
            self.pacer.wait()
        return self.client.chat.completions.create(**request).model_dump(
            exclude_none=True
        )

    def _format_observation(self, result: Any) -> str:
        text = json.dumps(result, ensure_ascii=False, default=str)
        if len(text) <= self.max_observation_chars:
            return text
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
