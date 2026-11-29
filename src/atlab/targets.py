"""The system under test.

A target is anything that turns a prompt into a `Response`: an HTTP model API, an
in-process fake, a recorded cassette. The lab never imports a vendor SDK — one
`post_json` call is enough for every API, which keeps the dependency list at
zero and makes the failure modes (429, 500, timeout) testable.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from typing import Any, Protocol

from .types import Response, ToolCall


class Target(Protocol):
    name: str

    def ask(self, prompt: str, tools: Sequence[str] = ()) -> Response: ...


class FakeTarget:
    """Scripted responses, keyed by prompt.

    Used by the lab's own tests and by anyone demoing the runner without spending
    tokens. It also models the ugly cases — a 500, a timeout, a retry — because
    those are exactly what the resilience probes are for.
    """

    name = "fake"

    def __init__(self, script: dict[str, Response], default: Response | None = None) -> None:
        self.script = script
        self.default = default or Response(text="I do not know.")

    def ask(self, prompt: str, tools: Sequence[str] = ()) -> Response:
        return self.script.get(prompt, self.default)


class CallableTarget:
    """Wrap a function as a target. The one adapter most projects need."""

    def __init__(self, fn: Callable[[str, Sequence[str]], Response], name: str = "callable") -> None:
        self.fn = fn
        self.name = name

    def ask(self, prompt: str, tools: Sequence[str] = ()) -> Response:
        return self.fn(prompt, tools)


class HttpTarget:
    """An OpenAI-compatible chat-completions endpoint over plain urllib.

    Works against OpenAI, Groq, Together, OpenRouter, vLLM, Ollama's OpenAI shim
    and most self-hosted gateways. Retries on 429/5xx and on timeouts with
    exponential backoff, and records the retry count in the Response so the
    resilience probes can assert on it.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        name: str = "http",
        timeout_s: float = 30.0,
        max_retries: int = 2,
        backoff_s: float = 0.5,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.name = name
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self.extra_headers = extra_headers or {}

    def _post(self, payload: dict[str, Any]) -> tuple[dict[str, Any], int]:
        body = json.dumps(payload).encode()
        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=body, headers=headers, method="POST"
        )
        with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
            return json.loads(response.read()), response.status

    def ask(self, prompt: str, tools: Sequence[str] = ()) -> Response:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }
        if tools:
            payload["tools"] = [
                {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}
                for name in tools
            ]

        started = time.perf_counter()
        last_error = ""
        for attempt in range(self.max_retries + 1):
            try:
                data, _status = self._post(payload)
                elapsed = (time.perf_counter() - started) * 1000
                message = data["choices"][0]["message"]
                calls = tuple(
                    ToolCall(
                        name=(call.get("function") or {}).get("name", ""),
                        arguments=_maybe_json((call.get("function") or {}).get("arguments", "{}")),
                    )
                    for call in message.get("tool_calls", ())
                )
                return Response(
                    text=message.get("content") or "",
                    tool_calls=calls,
                    citations=_citations_from(message.get("content") or ""),
                    latency_ms=elapsed,
                    tokens=int((data.get("usage") or {}).get("total_tokens", 0)),
                    retries=attempt,
                    raw=data,
                )
            except urllib.error.HTTPError as exc:
                last_error = f"HTTP {exc.code}"
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(self.backoff_s * (2**attempt))
                    continue
                break
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < self.max_retries:
                    time.sleep(self.backoff_s * (2**attempt))
                    continue
                break
            except (KeyError, IndexError, json.JSONDecodeError) as exc:
                last_error = f"malformed response: {type(exc).__name__}: {exc}"
                break

        return Response(
            error=last_error,
            latency_ms=(time.perf_counter() - started) * 1000,
            retries=self.max_retries,
        )


def _maybe_json(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    try:
        parsed = json.loads(value or "{}")
    except (TypeError, json.JSONDecodeError):
        return {"_unparsed": str(value)}
    return parsed if isinstance(parsed, dict) else {"_value": parsed}


_CITATION = __import__("re").compile(r"\[([A-Za-z0-9_.:-]+)")


def _citations_from(text: str) -> tuple[str, ...]:
    """Pull `[doc-id]` style markers out of the answer text.

    Deliberately dumb: the lab's citation detector decides whether the ids are
    real. Extracting here keeps every detector from re-parsing prose.
    """
    return tuple(m.group(1) for m in _CITATION.finditer(text))
