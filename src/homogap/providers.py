from __future__ import annotations

import asyncio
import itertools
import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx


DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"


def load_env(path: Path = Path(".env")) -> None:
    """Load KEY=VALUE pairs from a local .env without overwriting the environment."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.lstrip().startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


@dataclass(frozen=True)
class ModelSpec:
    """One model route.

    ``api_model`` is whatever string the endpoint expects. ``provider`` is a free
    label recorded with each response; it does not select a code path.
    """

    id: str
    api_model: str
    provider: str = "openai_compatible"
    family: str | None = None
    parameter_count_b: float | None = None
    reasoning_effort: str | None = None
    seed_supported: bool = True
    # Ask the endpoint to route only to upstreams that accept every parameter
    # sent (public OpenRouter-compatible option; ignored by single-upstream
    # servers).
    require_parameters: bool = False


class ChatProvider:
    """Minimal asynchronous client for any OpenAI-compatible chat endpoint."""

    def __init__(self, provider: str = "openai_compatible", concurrency: int = 8, timeout_s: float = 90.0):
        load_env()
        self.provider = provider
        self.base_url = os.environ.get("HOMOGAP_API_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
        keys = [k for k in os.environ.get("HOMOGAP_API_KEYS", "").split(",") if k]
        if not keys:
            single = os.environ.get("HOMOGAP_API_KEY", "")
            keys = [single] if single else []
        if not keys:
            raise RuntimeError(
                "No API key configured. Set HOMOGAP_API_KEY (or HOMOGAP_API_KEYS for "
                "round-robin rotation) and HOMOGAP_API_BASE_URL in .env."
            )
        self.keys = keys
        self._key_cycle = itertools.cycle(range(len(self.keys)))
        self._key_lock = asyncio.Lock()
        self._semaphore = asyncio.Semaphore(concurrency)
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_s),
            limits=httpx.Limits(max_connections=concurrency + 4, max_keepalive_connections=concurrency),
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def _next_key(self) -> tuple[int, str]:
        async with self._key_lock:
            index = next(self._key_cycle)
        return index, self.keys[index]

    async def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float = 0.0,
        seed: int | None = None,
        logprobs: bool = False,
        reasoning_effort: str | None = None,
        require_parameters: bool = False,
        retries: int = 6,
    ) -> dict[str, Any]:
        last_error: dict[str, Any] | None = None
        for attempt in range(1, retries + 1):
            key_index, key = await self._next_key()
            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "stream": False,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if seed is not None:
                payload["seed"] = seed
            if logprobs:
                payload["logprobs"] = True
                # Five candidates cover the three answer tokens (A/B/C) and stay
                # within the limits of every endpoint used.
                payload["top_logprobs"] = 5
            if reasoning_effort is not None:
                # ``enabled: false`` is the unambiguous off-switch for models
                # whose reasoning cannot be disabled by effort level alone;
                # some upstreams otherwise spend the whole completion budget on
                # hidden reasoning and return no answer token.
                payload["reasoning"] = (
                    {"enabled": False} if reasoning_effort == "none" else {"effort": reasoning_effort}
                )
            if require_parameters:
                payload["provider"] = {"require_parameters": True}
            headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
            started = time.perf_counter()
            try:
                async with self._semaphore:
                    response = await self._client.post(
                        self.base_url + "/chat/completions", headers=headers, json=payload
                    )
                latency = time.perf_counter() - started
                try:
                    body = response.json()
                except json.JSONDecodeError:
                    body = {"non_json_body": response.text[:500]}
                if response.is_success:
                    choice = (body.get("choices") or [{}])[0]
                    message = choice.get("message") or {}
                    usage = body.get("usage") or {}
                    return {
                        "ok": True,
                        "status_code": response.status_code,
                        "attempts": attempt,
                        "key_index": key_index + 1,
                        "latency_s": latency,
                        "reported_model": body.get("model"),
                        "upstream_provider": body.get("provider"),
                        "response_id": body.get("id"),
                        "content": message.get("content"),
                        "reasoning_content": message.get("reasoning_content"),
                        "finish_reason": choice.get("finish_reason"),
                        "logprobs": choice.get("logprobs"),
                        "usage": usage,
                    }
                error = body.get("error") if isinstance(body, dict) else None
                last_error = {
                    "status_code": response.status_code,
                    "error": error or body,
                    "key_index": key_index + 1,
                }
                if response.status_code not in {408, 409, 429, 500, 502, 503, 504}:
                    break
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                last_error = {"error": f"{type(exc).__name__}: {str(exc)[:300]}", "key_index": key_index + 1}
            if attempt < retries:
                delay = min(30.0, (1.7 ** (attempt - 1)) + random.random())
                await asyncio.sleep(delay)
        return {"ok": False, "attempts": retries, **(last_error or {"error": "unknown_error"})}
