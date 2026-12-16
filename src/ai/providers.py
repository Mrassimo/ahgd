"""Pluggable LLM provider abstraction for AHGD V3.

Uses only the Python standard library (``urllib.request``) so the AI layer runs
deterministically offline via ``LocalHeuristicProvider`` with zero external SDK
dependencies, while optionally supporting OpenAI-compatible APIs (OpenAI,
Ollama), Anthropic Claude, and Google Gemini via environment variables.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

DEFAULT_OPENAI_MODEL: str = "gpt-4o-mini"
DEFAULT_ANTHROPIC_MODEL: str = "claude-sonnet-4-6"
DEFAULT_GEMINI_MODEL: str = "gemini-3.5-flash-lite"


@dataclass
class LLMResponse:
    """Standardised response returned by any configured LLM provider."""

    content: str
    provider: str
    model: str
    usage: dict[str, int] = field(default_factory=dict)
    latency_ms: float = 0.0
    raw: dict[str, Any] | None = None


@dataclass
class ToolCall:
    """Structured tool call requested by a tool-capable LLM provider."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolTurnResponse:
    """Response from a single tool-calling LLM turn."""

    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    model: str = "unknown"
    provider: str = "base"
    latency_ms: float = 0.0
    usage: dict[str, int] = field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    raw_parts: list[dict[str, Any]] = field(default_factory=list)
    raw: dict[str, Any] | None = None


class LLMProvider(ABC):
    """Abstract base class for pluggable LLM providers."""

    name: str = "base"
    model: str = "unknown"

    @property
    def supports_tool_calling(self) -> bool:
        """Return True if this provider supports native structured tool calling."""
        return False

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if this provider is configured and ready for calls."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        """Generate a text completion for the given prompt."""

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_prompt: str = "",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> ToolTurnResponse:
        """Run a single multi-turn tool-calling step (override in tool-capable providers)."""
        raise NotImplementedError(
            f"Provider '{self.name}' does not support native tool calling."
        )


class LocalHeuristicProvider(LLMProvider):
    """Deterministic offline provider requiring no network or API credentials.

    Used by default for reproducible local execution, CI/CD evaluation suites,
    and air-gapped deployments.
    """

    name: str = "local"
    model: str = "ahgd-deterministic-v3"

    def is_available(self) -> bool:
        return True

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        start = time.perf_counter()
        # Produce a concise, deterministic response reflecting the supplied prompt.
        cleaned = " ".join(prompt.strip().split())
        preview = cleaned[:240] + ("..." if len(cleaned) > 240 else "")
        content = (
            "Deterministic local synthesis (offline mode): "
            f"analysed request '{preview}'."
        )
        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
        approx_prompt_tokens = max(1, len((system_prompt + " " + prompt).split()))
        approx_completion_tokens = max(1, len(content.split()))
        return LLMResponse(
            content=content,
            provider=self.name,
            model=self.model,
            usage={
                "prompt_tokens": approx_prompt_tokens,
                "completion_tokens": approx_completion_tokens,
                "total_tokens": approx_prompt_tokens + approx_completion_tokens,
            },
            latency_ms=latency_ms,
        )


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: float = 30.0,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Perform a JSON HTTP POST using ``urllib.request`` with 429/503 backoff."""
    data = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", **headers}
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        request = urllib.request.Request(
            url, data=data, headers=req_headers, method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as resp:
                body = resp.read().decode("utf-8")
                return json.loads(body)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            if exc.code in (429, 503) and attempt < max_retries:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    wait_s = float(retry_after) if retry_after else float(4 * (2**attempt))
                except ValueError:
                    wait_s = float(4 * (2**attempt))
                time.sleep(min(wait_s, 30.0))
                last_exc = exc
                continue
            raise RuntimeError(
                f"HTTP {exc.code} from {url}: {detail[:300]}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Network error contacting {url}: {exc.reason}") from exc
    raise RuntimeError(f"HTTP retries exhausted for {url}") from last_exc


class OpenAICompatibleProvider(LLMProvider):
    """Adapter for OpenAI and OpenAI-compatible endpoints (including Ollama)."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        provider_name: str = "openai",
        timeout: float = 30.0,
    ) -> None:
        self.name = provider_name
        self.timeout = timeout
        if provider_name == "ollama":
            raw_base = base_url or os.getenv("OLLAMA_BASE_URL", "")
            self.base_url = raw_base.rstrip("/")
            if self.base_url and not self.base_url.endswith("/v1"):
                self.base_url = f"{self.base_url}/v1"
            self.api_key = api_key or os.getenv("OLLAMA_API_KEY", "ollama")
            self.model = model or os.getenv("OLLAMA_MODEL", "llama3.1")
        else:
            self.base_url = (
                base_url
                or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
            ).rstrip("/")
            self.api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")
            self.model = model or os.getenv("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL

    @property
    def supports_tool_calling(self) -> bool:
        return self.is_available()

    def is_available(self) -> bool:
        if self.name == "ollama":
            return bool(self.base_url)
        return bool(self.api_key)

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_prompt: str = "",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> ToolTurnResponse:
        if not self.is_available():
            raise RuntimeError(
                f"Provider '{self.name}' is not configured for chat_with_tools()."
            )
        wire_messages: list[dict[str, Any]] = []
        if system_prompt:
            wire_messages.append({"role": "system", "content": system_prompt})
        for msg in messages:
            role = msg.get("role", "user")
            if role == "assistant" and msg.get("tool_calls"):
                wire_messages.append(
                    {
                        "role": "assistant",
                        "content": msg.get("content") or None,
                        "tool_calls": [
                            {
                                "id": tc["id"],
                                "type": "function",
                                "function": {
                                    "name": tc["name"],
                                    "arguments": json.dumps(tc.get("arguments", {})),
                                },
                            }
                            for tc in msg["tool_calls"]
                        ],
                    }
                )
            elif role == "tool":
                wire_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.get("tool_call_id", ""),
                        "content": str(msg.get("content", "")),
                    }
                )
            else:
                wire_messages.append(
                    {"role": role, "content": str(msg.get("content", ""))}
                )

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": wire_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t.get(
                            "parameters", {"type": "object", "properties": {}}
                        ),
                    },
                }
                for t in tools
            ]
            payload["tool_choice"] = "auto"

        headers = {"Authorization": f"Bearer {self.api_key}"}
        start = time.perf_counter()
        raw = _post_json(
            f"{self.base_url}/chat/completions",
            payload=payload,
            headers=headers,
            timeout=self.timeout,
        )
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        message_obj = raw.get("choices", [{}])[0].get("message", {}) or {}
        content = (message_obj.get("content") or "").strip()
        parsed_calls: list[ToolCall] = []
        for idx, tc in enumerate(message_obj.get("tool_calls") or []):
            fn = tc.get("function", {}) or {}
            raw_args = fn.get("arguments", "{}")
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError:
                    args = {}
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                args = {}
            parsed_calls.append(
                ToolCall(
                    id=str(tc.get("id") or f"call_{idx}"),
                    name=str(fn.get("name", "")),
                    arguments=args if isinstance(args, dict) else {},
                )
            )
        usage_raw = raw.get("usage", {}) or {}
        prompt_tokens = int(usage_raw.get("prompt_tokens", 0))
        completion_tokens = int(usage_raw.get("completion_tokens", 0))
        total_tokens = int(
            usage_raw.get("total_tokens", prompt_tokens + completion_tokens)
        )
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }
        return ToolTurnResponse(
            content=content,
            tool_calls=parsed_calls,
            model=self.model,
            provider=self.name,
            latency_ms=latency_ms,
            usage=usage,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            raw=raw,
        )

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        if not self.is_available():
            raise RuntimeError(
                f"Provider '{self.name}' is not configured. Set the required "
                "environment variable before calling generate()."
            )
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        start = time.perf_counter()
        raw = _post_json(
            f"{self.base_url}/chat/completions",
            payload=payload,
            headers=headers,
            timeout=self.timeout,
        )
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        content = (
            raw.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
            .strip()
        )
        usage_raw = raw.get("usage", {}) or {}
        usage = {
            "prompt_tokens": int(usage_raw.get("prompt_tokens", 0)),
            "completion_tokens": int(usage_raw.get("completion_tokens", 0)),
            "total_tokens": int(usage_raw.get("total_tokens", 0)),
        }
        return LLMResponse(
            content=content,
            provider=self.name,
            model=self.model,
            usage=usage,
            latency_ms=latency_ms,
            raw=raw,
        )


class AnthropicProvider(LLMProvider):
    """Adapter for the Anthropic Messages API using ``urllib.request``."""

    name: str = "anthropic"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str = "https://api.anthropic.com/v1",
        timeout: float = 30.0,
    ) -> None:
        self.api_key = (
            api_key if api_key is not None else os.getenv("ANTHROPIC_API_KEY", "")
        )
        self.model = (
            model or os.getenv("ANTHROPIC_MODEL") or DEFAULT_ANTHROPIC_MODEL
        )
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    @property
    def supports_tool_calling(self) -> bool:
        return self.is_available()

    def is_available(self) -> bool:
        return bool(self.api_key)

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_prompt: str = "",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> ToolTurnResponse:
        if not self.is_available():
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set; cannot invoke AnthropicProvider."
            )
        wire_messages: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role", "user")
            if role == "assistant" and msg.get("tool_calls"):
                blocks: list[dict[str, Any]] = []
                if msg.get("content"):
                    blocks.append({"type": "text", "text": str(msg["content"])})
                for tc in msg["tool_calls"]:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc["id"],
                            "name": tc["name"],
                            "input": tc.get("arguments", {}),
                        }
                    )
                wire_messages.append({"role": "assistant", "content": blocks})
            elif role == "tool":
                wire_messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": msg.get("tool_call_id", ""),
                                "content": str(msg.get("content", "")),
                            }
                        ],
                    }
                )
            else:
                wire_messages.append(
                    {"role": role, "content": str(msg.get("content", ""))}
                )

        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": wire_messages,
        }
        if system_prompt:
            payload["system"] = system_prompt
        if tools:
            payload["tools"] = [
                {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "input_schema": t.get(
                        "parameters", {"type": "object", "properties": {}}
                    ),
                }
                for t in tools
            ]
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }
        start = time.perf_counter()
        raw = _post_json(
            f"{self.base_url}/messages",
            payload=payload,
            headers=headers,
            timeout=self.timeout,
        )
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        blocks = raw.get("content", []) or []
        text_parts: list[str] = []
        parsed_calls: list[ToolCall] = []
        for idx, b in enumerate(blocks):
            if not isinstance(b, dict):
                continue
            if b.get("type") == "text":
                text_parts.append(str(b.get("text", "")))
            elif b.get("type") == "tool_use":
                parsed_calls.append(
                    ToolCall(
                        id=str(b.get("id") or f"toolu_{idx}"),
                        name=str(b.get("name", "")),
                        arguments=b.get("input") if isinstance(b.get("input"), dict) else {},
                    )
                )
        usage_raw = raw.get("usage", {}) or {}
        prompt_tokens = int(usage_raw.get("input_tokens", 0))
        completion_tokens = int(usage_raw.get("output_tokens", 0))
        total_tokens = prompt_tokens + completion_tokens
        return ToolTurnResponse(
            content="\n".join(text_parts).strip(),
            tool_calls=parsed_calls,
            model=self.model,
            provider=self.name,
            latency_ms=latency_ms,
            usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
            },
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            raw=raw,
        )

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        if not self.is_available():
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set; cannot invoke AnthropicProvider."
            )
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt:
            payload["system"] = system_prompt
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }
        start = time.perf_counter()
        raw = _post_json(
            f"{self.base_url}/messages",
            payload=payload,
            headers=headers,
            timeout=self.timeout,
        )
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        blocks = raw.get("content", [])
        text_parts = [
            b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"
        ]
        content = "\n".join(text_parts).strip()
        usage_raw = raw.get("usage", {}) or {}
        prompt_tokens = int(usage_raw.get("input_tokens", 0))
        completion_tokens = int(usage_raw.get("output_tokens", 0))
        return LLMResponse(
            content=content,
            provider=self.name,
            model=self.model,
            usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            latency_ms=latency_ms,
            raw=raw,
        )


class GeminiProvider(LLMProvider):
    """Adapter for the Google Gemini Generative Language REST API."""

    name: str = "gemini"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout: float = 30.0,
    ) -> None:
        self.api_key = (
            api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")
        )
        self.model = model or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    @property
    def supports_tool_calling(self) -> bool:
        return self.is_available()

    def is_available(self) -> bool:
        return bool(self.api_key)

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_prompt: str = "",
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> ToolTurnResponse:
        if not self.is_available():
            raise RuntimeError(
                "GEMINI_API_KEY is not set; cannot invoke GeminiProvider."
            )
        contents: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role", "user")
            if role == "assistant" and msg.get("raw_parts"):
                contents.append({"role": "model", "parts": list(msg["raw_parts"])})
            elif role == "assistant" and msg.get("tool_calls"):
                parts: list[dict[str, Any]] = []
                if msg.get("content"):
                    parts.append({"text": str(msg["content"])})
                for tc in msg["tool_calls"]:
                    parts.append(
                        {
                            "functionCall": {
                                "name": tc["name"],
                                "args": tc.get("arguments", {}),
                            }
                        }
                    )
                contents.append({"role": "model", "parts": parts})
            elif role == "tool":
                raw_content = msg.get("content", "{}")
                try:
                    parsed_or_text: Any = (
                        json.loads(raw_content)
                        if isinstance(raw_content, str)
                        else raw_content
                    )
                except json.JSONDecodeError:
                    parsed_or_text = str(raw_content)
                fn_resp_part = {
                    "functionResponse": {
                        "name": str(msg.get("name", "tool")),
                        "response": {"result": parsed_or_text},
                    }
                }
                if (
                    contents
                    and contents[-1].get("role") == "user"
                    and contents[-1].get("parts")
                    and "functionResponse" in contents[-1]["parts"][-1]
                ):
                    contents[-1]["parts"].append(fn_resp_part)
                else:
                    contents.append({"role": "user", "parts": [fn_resp_part]})
            else:
                gemini_role = "model" if role == "assistant" else "user"
                contents.append(
                    {"role": gemini_role, "parts": [{"text": str(msg.get("content", ""))}]}
                )

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        if system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}
        if tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": t["name"],
                            "description": t.get("description", ""),
                            "parameters": t.get(
                                "parameters", {"type": "object", "properties": {}}
                            ),
                        }
                        for t in tools
                    ]
                }
            ]

        url = f"{self.base_url}/models/{self.model}:generateContent"
        headers = {"x-goog-api-key": self.api_key}
        start = time.perf_counter()
        raw = _post_json(url, payload=payload, headers=headers, timeout=self.timeout)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        candidates = raw.get("candidates", []) or []
        parts = (
            candidates[0].get("content", {}).get("parts", [])
            if candidates
            else []
        )
        raw_parts = [dict(p) for p in parts if isinstance(p, dict)]
        text_parts: list[str] = []
        parsed_calls: list[ToolCall] = []
        for idx, p in enumerate(raw_parts):
            if "text" in p and not p.get("thought"):
                text_parts.append(str(p["text"]))
            elif "functionCall" in p and isinstance(p["functionCall"], dict):
                fc = p["functionCall"]
                parsed_calls.append(
                    ToolCall(
                        id=f"gemini_call_{idx}",
                        name=str(fc.get("name", "")),
                        arguments=fc.get("args") if isinstance(fc.get("args"), dict) else {},
                    )
                )
        meta = raw.get("usageMetadata", {}) or {}
        prompt_tokens = int(meta.get("promptTokenCount", 0))
        completion_tokens = int(meta.get("candidatesTokenCount", 0))
        total_tokens = int(
            meta.get("totalTokenCount", prompt_tokens + completion_tokens)
        )
        return ToolTurnResponse(
            content="\n".join(text_parts).strip(),
            tool_calls=parsed_calls,
            model=self.model,
            provider=self.name,
            latency_ms=latency_ms,
            usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
            },
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            raw_parts=raw_parts,
            raw=raw,
        )

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        if not self.is_available():
            raise RuntimeError(
                "GEMINI_API_KEY is not set; cannot invoke GeminiProvider."
            )
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        if system_prompt:
            payload["systemInstruction"] = {
                "parts": [{"text": system_prompt}]
            }
        url = f"{self.base_url}/models/{self.model}:generateContent"
        headers = {"x-goog-api-key": self.api_key}
        start = time.perf_counter()
        raw = _post_json(url, payload=payload, headers=headers, timeout=self.timeout)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        candidates = raw.get("candidates", [])
        parts = (
            candidates[0].get("content", {}).get("parts", [])
            if candidates
            else []
        )
        content = "\n".join(
            p.get("text", "")
            for p in parts
            if isinstance(p, dict) and not p.get("thought")
        ).strip()
        meta = raw.get("usageMetadata", {}) or {}
        prompt_tokens = int(meta.get("promptTokenCount", 0))
        completion_tokens = int(meta.get("candidatesTokenCount", 0))
        return LLMResponse(
            content=content,
            provider=self.name,
            model=self.model,
            usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": int(
                    meta.get("totalTokenCount", prompt_tokens + completion_tokens)
                ),
            },
            latency_ms=latency_ms,
            raw=raw,
        )


def get_provider(name: str | None = None, model: str | None = None) -> LLMProvider:
    """Resolve and return the configured LLM provider.

    Resolution order when ``name`` is omitted:
      1. ``AHGD_LLM_PROVIDER`` environment variable (defaults to ``"local"``).
      2. When set to ``"auto"``, selects the first available configured remote
         provider (OpenAI -> Anthropic -> Gemini -> Ollama) and falls back to
         ``LocalHeuristicProvider``.
      3. If an explicit remote provider is requested without its required
         credential/URL configured, falls back safely to
         ``LocalHeuristicProvider`` so offline workflows never crash.
    """
    selected = (name or os.getenv("AHGD_LLM_PROVIDER", "local")).strip().lower()

    if selected in ("", "local", "heuristic", "offline"):
        return LocalHeuristicProvider()

    if selected == "auto":
        for candidate in (
            OpenAICompatibleProvider(provider_name="openai", model=model),
            AnthropicProvider(model=model),
            GeminiProvider(model=model),
            OpenAICompatibleProvider(provider_name="ollama", model=model),
        ):
            if candidate.is_available():
                return candidate
        return LocalHeuristicProvider()

    mapping: dict[str, LLMProvider] = {
        "openai": OpenAICompatibleProvider(provider_name="openai", model=model),
        "ollama": OpenAICompatibleProvider(provider_name="ollama", model=model),
        "anthropic": AnthropicProvider(model=model),
        "claude": AnthropicProvider(model=model),
        "gemini": GeminiProvider(model=model),
    }
    provider = mapping.get(selected)
    if provider is None:
        raise ValueError(
            f"Unsupported LLM provider '{selected}'. Expected one of: "
            "local, auto, openai, ollama, anthropic, gemini."
        )
    if not provider.is_available():
        return LocalHeuristicProvider()
    return provider
