"""Provider-agnostic LLM backend protocol, OpenAI-compatible HTTP client, and offline replay backend."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import json
import os
import time
from typing import Any
import urllib.error
import urllib.request


@dataclass
class ChatMessage:
    """Single chat turn passed to or returned from an LLM backend."""

    role: str
    content: str
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.name is not None:
            payload["name"] = self.name
        if self.tool_call_id is not None:
            payload["tool_call_id"] = self.tool_call_id
        if self.tool_calls is not None:
            payload["tool_calls"] = self.tool_calls
        return payload


@dataclass
class LLMResponse:
    """Normalized response from any chat-completion backend with token and cost telemetry."""

    text: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    usd_cost: float = 0.0
    model: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


class LLMBackend(ABC):
    """Abstract base class for provider-agnostic chat completion backends."""

    model: str = ""

    @abstractmethod
    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        seed: int | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Run one chat completion turn and return normalized text/tool calls and telemetry."""
        raise NotImplementedError


def _normalize_tool_calls(raw_calls: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Normalize OpenAI-style tool_calls into {id, name, arguments} dicts."""
    if not raw_calls:
        return []
    normalized: list[dict[str, Any]] = []
    for idx, call in enumerate(raw_calls):
        if "function" in call and isinstance(call["function"], dict):
            fn = call["function"]
            name = str(fn.get("name", ""))
            args_raw = fn.get("arguments", {})
            if isinstance(args_raw, str):
                try:
                    args = json.loads(args_raw) if args_raw.strip() else {}
                except json.JSONDecodeError:
                    args = {"_raw": args_raw}
            elif isinstance(args_raw, dict):
                args = args_raw
            else:
                args = {}
            normalized.append(
                {
                    "id": str(call.get("id", f"call_{idx}")),
                    "name": name,
                    "arguments": args,
                }
            )
        elif "name" in call:
            args = call.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"_raw": args}
            normalized.append(
                {
                    "id": str(call.get("id", f"call_{idx}")),
                    "name": str(call["name"]),
                    "arguments": args if isinstance(args, dict) else {},
                }
            )
    return normalized


class OpenAICompatibleBackend(LLMBackend):
    """Stdlib HTTP client for any /v1/chat/completions endpoint (Ollama, vLLM, LM Studio, personal API)."""

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434/v1",
        model: str = "llama3.2",
        api_key_env: str | None = None,
        temperature: float = 0.0,
        seed: int | None = None,
        timeout_s: float = 60.0,
        input_cost_per_1m: float = 0.0,
        output_cost_per_1m: float = 0.0,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.temperature = float(temperature)
        self.seed = seed
        self.timeout_s = float(timeout_s)
        self.input_cost_per_1m = float(input_cost_per_1m)
        self.output_cost_per_1m = float(output_cost_per_1m)
        self.extra_headers = dict(extra_headers or {})

    def _resolve_api_key(self) -> str | None:
        if not self.api_key_env:
            return None
        val = os.environ.get(self.api_key_env)
        if not val:
            raise RuntimeError(
                f"API key environment variable {self.api_key_env!r} is not set."
            )
        return val

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        seed: int | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        endpoint = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [m.to_dict() for m in messages],
            "temperature": self.temperature if temperature is None else float(temperature),
        }
        effective_seed = self.seed if seed is None else seed
        if effective_seed is not None:
            payload["seed"] = int(effective_seed)
        if max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)
        if tools:
            payload["tools"] = tools

        headers = {
            "Content-Type": "application/json",
            **self.extra_headers,
        }
        api_key = self._resolve_api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(
                f"LLM endpoint HTTP {exc.code} at {endpoint}: {body}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Failed to connect to LLM endpoint {endpoint}: {exc.reason}"
            ) from exc
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        data = json.loads(raw_bytes.decode("utf-8"))
        choices = data.get("choices") or []
        message = choices[0].get("message", {}) if choices else {}
        text = message.get("content") or ""
        tool_calls = _normalize_tool_calls(message.get("tool_calls"))

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        usd_cost = (
            (prompt_tokens / 1_000_000.0) * self.input_cost_per_1m
            + (completion_tokens / 1_000_000.0) * self.output_cost_per_1m
        )

        return LLMResponse(
            text=str(text),
            tool_calls=tool_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=elapsed_ms,
            usd_cost=usd_cost,
            model=str(data.get("model", self.model)),
            raw=data,
        )


ReplayResponder = Callable[[Sequence[ChatMessage], int, int | None], LLMResponse | str]


class ReplayLLMBackend(LLMBackend):
    """Deterministic offline LLM backend for unit tests, CI, and --mode replay verification."""

    def __init__(
        self,
        *,
        responses: Sequence[LLMResponse | str] | None = None,
        responder: ReplayResponder | None = None,
        model: str = "replay-offline-v0",
        input_cost_per_1m: float = 0.0,
        output_cost_per_1m: float = 0.0,
    ) -> None:
        self.model = model
        self._responses = list(responses or [])
        self._responder = responder
        self.input_cost_per_1m = float(input_cost_per_1m)
        self.output_cost_per_1m = float(output_cost_per_1m)
        self.call_count = 0
        self.history: list[list[ChatMessage]] = []

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        seed: int | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        turn_idx = self.call_count
        self.call_count += 1
        self.history.append(list(messages))

        if self._responder is not None:
            out = self._responder(messages, turn_idx, seed)
        elif self._responses:
            out = self._responses[min(turn_idx, len(self._responses) - 1)]
        else:
            out = '{"score": 0.0, "passed": false, "rationale": "default replay response"}'

        if isinstance(out, LLMResponse):
            if not out.model:
                out.model = self.model
            return out

        prompt_tokens = max(1, sum(len(m.content.split()) for m in messages))
        completion_tokens = max(1, len(str(out).split()))
        usd_cost = (
            (prompt_tokens / 1_000_000.0) * self.input_cost_per_1m
            + (completion_tokens / 1_000_000.0) * self.output_cost_per_1m
        )
        return LLMResponse(
            text=str(out),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=0.05,
            usd_cost=usd_cost,
            model=self.model,
        )
