"""Binary answer judges for cloud and local SearchAgent evaluations."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from openai import APIError, APIStatusError, OpenAI

from main.agent import load_agent_model

if TYPE_CHECKING:
    from main.cloud_agent import RequestPacer


_VERDICT = re.compile(r"\s*(true|false)\s*[.!。]?\s*", re.IGNORECASE)


def _judge_content(prediction: str, gold_answers: Sequence[str]) -> str:
    # Gold answers are alternatives, not separate requirements.
    references = list(dict.fromkeys(answer.strip() for answer in gold_answers))
    return (
        f"Reference answers (match any one): {json.dumps(references, ensure_ascii=False)}\n"
        f"Candidate answer: {prediction}"
    )


class CloudAnswerJudge:
    """Compare a final answer with all accepted alternatives in one request."""

    PROMPT = (
        "参考答案是不同的可接受写法；候选答案与其中任意一个表达相同核心意思即为一致，不要求匹配全部。"
        "补充信息可以存在，但数值、日期或事实不能明显矛盾；仅相关或无法判断则为不一致。"
        "只输出 true 或 false。\n"
        "The references are alternative accepted answers. Return true if the candidate "
        "has the same core meaning as any one reference, not necessarily all of them. "
        "Extra details are allowed, but clear contradictions in numbers, dates, or "
        "facts do not match. Related or unclear content does not match. "
        "Output only true or false."
    )

    def __init__(
        self,
        *,
        client: OpenAI,
        model_name: str,
        max_tokens: int = 32,
        max_tokens_field: str = "max_tokens",
        extra_body: dict[str, Any] | None = None,
        pacer: RequestPacer | None = None,
    ) -> None:
        if not model_name.strip() or max_tokens < 1:
            raise ValueError("judge model and token limit must be set")
        if max_tokens_field not in {"max_tokens", "max_completion_tokens"}:
            raise ValueError("unsupported max_tokens_field")
        self.client = client
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.max_tokens_field = max_tokens_field
        self.extra_body = dict(extra_body or {})
        self.pacer = pacer

    def judge(self, prediction: str, gold_answers: Sequence[str]) -> dict[str, Any]:
        """Return a parsed verdict and raw response; failed judgments stay unknown."""

        if not prediction.strip():
            return {"correct": False, "raw_output": None, "status": "empty_answer"}
        content = _judge_content(prediction, gold_answers)
        try:
            if self.pacer is not None:
                self.pacer.wait()
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": self.PROMPT},
                    {"role": "user", "content": content},
                ],
                **{self.max_tokens_field: self.max_tokens},
                extra_body=self.extra_body or None,
            )
            raw = response.choices[0].message.content or ""
            if not isinstance(raw, str):
                raise ValueError("judge response content is not text")
        except APIStatusError as exc:
            # Bad credentials, model names and request schemas should stop the run.
            if exc.status_code in {400, 401, 403, 404, 422}:
                raise
            return {
                "correct": None,
                "raw_output": None,
                "status": "api_error",
                "error": str(exc)[:500],
            }
        except (APIError, AttributeError, IndexError, TypeError, ValueError) as exc:
            return {
                "correct": None,
                "raw_output": None,
                "status": "api_error",
                "error": str(exc)[:500],
            }
        match = _VERDICT.fullmatch(raw)
        return {
            "correct": match.group(1).lower() == "true" if match else None,
            "raw_output": raw,
            "status": "ok" if match else "invalid_output",
        }


class LocalAnswerJudge:
    """Run the same binary Judge contract with locally loaded Qwen weights."""

    PROMPT = CloudAnswerJudge.PROMPT

    def __init__(
        self,
        *,
        model_name: str,
        cache_dir: str | Path | None = None,
        device: str | None = None,
        max_tokens: int = 32,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("judge model_name must be a non-empty model ID or path")
        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or max_tokens < 1
        ):
            raise ValueError("judge max_tokens must be a positive integer")
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.model, self.tokenizer = load_agent_model(
            model_name, cache_dir=cache_dir, device=device
        )
        self.device = str(self.model.device)

    def judge(self, prediction: str, gold_answers: Sequence[str]) -> dict[str, Any]:
        """Return the same parsed fields as CloudAnswerJudge."""

        if not prediction.strip():
            return {"correct": False, "raw_output": None, "status": "empty_answer"}
        messages = [
            {"role": "system", "content": self.PROMPT},
            {"role": "user", "content": _judge_content(prediction, gold_answers)},
        ]
        try:
            inputs = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                add_generation_prompt=True,
                enable_thinking=False,
            ).to(self.model.device)
            with torch.inference_mode():
                output = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            token_ids = output[0, inputs["input_ids"].shape[-1] :]
            raw = self.tokenizer.decode(token_ids, skip_special_tokens=True)
        except (RuntimeError, TypeError, ValueError) as exc:
            return {
                "correct": None,
                "raw_output": None,
                "status": "inference_error",
                "error": f"{type(exc).__name__}: {exc}"[:500],
            }
        match = _VERDICT.fullmatch(raw)
        return {
            "correct": match.group(1).lower() == "true" if match else None,
            "raw_output": raw,
            "status": "ok" if match else "invalid_output",
        }
