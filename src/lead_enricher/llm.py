"""Groq chat client with rate-limit pacing, retries, model fallback and cost tracking."""

import asyncio
import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from lead_enricher.config import Settings
from lead_enricher.models import ModelUsage, Usage
from lead_enricher.preprocess import estimate_tokens

log = logging.getLogger(__name__)

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
_MAX_ATTEMPTS = 4
# Groq counts tokens actually generated, and answers are far shorter than the allowed maximum.
_TYPICAL_COMPLETION_TOKENS = 1000

# USD per million tokens (input, cached input, output), from console.groq.com model pages,
# December 2026. Used for estimates only; free-tier calls are not billed.
_PRICES = {
    "openai/gpt-oss-120b": (0.33, 0.17, 0.71),
    "openai/gpt-oss-20b": (0.17, 0.09, 0.36),
}

Message = dict[str, Any]


class LLMError(Exception):
    """No configured model could answer the request."""


class _TryNextModel(Exception):
    pass


@dataclass
class _Quota:
    """Last known state of a model's tokens-per-minute allowance, which refills steadily."""

    limit: float
    remaining: float
    seen_at: float

    def seconds_until(self, needed: int) -> float:
        available = self.remaining + (time.monotonic() - self.seen_at) * self.limit / 60
        return max(0.0, (min(needed, self.limit) - available) * 60 / self.limit)


class GroqClient:
    def __init__(self, http: httpx.AsyncClient, settings: Settings) -> None:
        self._http = http
        self._settings = settings
        self._quotas: dict[str, _Quota] = {}
        # The per-minute allowance is shared, so parallel calls would only trigger 429s.
        self._lock = asyncio.Lock()

    async def extract[T: BaseModel](
        self, schema: type[T], messages: Sequence[Message], usage: Usage
    ) -> T:
        """Ask for output matching `schema`, enforced by the API and re-validated here."""
        body = {
            "messages": list(messages),
            "max_completion_tokens": self._settings.max_completion_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "strict": True,
                    "schema": schema.model_json_schema(),
                },
            },
        }

        def parse(message: Message) -> T:
            return schema.model_validate_json(message.get("content") or "")

        return await self._first_available(self._settings.extraction_models, body, parse, usage)

    async def choose_tool(
        self, tools: list[dict[str, Any]], messages: Sequence[Message], usage: Usage
    ) -> Message:
        """Ask for one tool call and return the assistant message containing it."""
        body = {
            "messages": list(messages),
            "max_completion_tokens": 1000,
            "tools": tools,
            "tool_choice": "required",
            "parallel_tool_calls": False,
        }

        def parse(message: Message) -> Message:
            json.loads(message["tool_calls"][0]["function"]["arguments"])
            return message

        return await self._first_available(self._settings.navigation_models, body, parse, usage)

    async def _first_available[R](
        self,
        models: list[str],
        body: dict[str, Any],
        parse: Callable[[Message], R],
        usage: Usage,
    ) -> R:
        reasons = []
        for model in models:
            try:
                async with self._lock:
                    return await self._call(model, body, parse, usage)
            except _TryNextModel as exc:
                log.warning("%s unavailable: %s", model, exc)
                reasons.append(f"{model}: {exc}")
        raise LLMError("; ".join(reasons))

    async def _call[R](
        self, model: str, body: dict[str, Any], parse: Callable[[Message], R], usage: Usage
    ) -> R:
        payload = {"model": model, "reasoning_effort": "low", **body}
        needed = estimate_tokens(json.dumps(body)) + _TYPICAL_COMPLETION_TOKENS
        api_key = self._settings.groq_api_key.get_secret_value()
        problem = ""
        for attempt in range(_MAX_ATTEMPTS):
            # Repeating a rejected answer at temperature 0 would only produce it again.
            payload["temperature"] = 0.3 * attempt
            if quota := self._quotas.get(model):
                await self._pause(quota.seconds_until(needed), "token allowance", model)
            try:
                response = await self._http.post(
                    GROQ_URL,
                    json=payload,
                    headers={"Authorization": f"Bearer {api_key}"},
                    timeout=self._settings.llm_timeout_s,
                )
            except httpx.HTTPError as exc:
                problem = type(exc).__name__
                await asyncio.sleep(2**attempt)
                continue

            self._remember_quota(model, response)
            if response.status_code == 429:
                problem = "rate limited"
                await self._pause(_retry_after(response, attempt), problem, model)
                continue
            if response.status_code >= 500:
                problem = f"HTTP {response.status_code}"
                await asyncio.sleep(2**attempt)
                continue
            if response.status_code == 401:
                raise LLMError("Groq rejected the API key; check GROQ_API_KEY")
            if response.status_code == 400 and "failed_generation" in response.text:
                problem = "model output did not match the schema"
                continue
            if response.status_code >= 400:
                raise _TryNextModel(f"HTTP {response.status_code}: {response.text[:200]}")

            try:
                data = response.json()
                _record_usage(usage, model, data["usage"])
                return parse(data["choices"][0]["message"])
            except (ValidationError, ValueError, KeyError, IndexError, TypeError) as exc:
                problem = f"invalid response ({type(exc).__name__})"
                log.warning("%s returned an %s", model, problem)
        raise _TryNextModel(f"{problem} after {_MAX_ATTEMPTS} attempts")

    async def _pause(self, seconds: float, reason: str, model: str) -> None:
        if seconds > self._settings.max_rate_limit_wait_s:
            raise _TryNextModel(f"{reason}: next slot in {seconds:.0f}s")
        if seconds > 0:
            log.info("Waiting %.0fs for %s (%s)", seconds, model, reason)
            await asyncio.sleep(seconds)

    def _remember_quota(self, model: str, response: httpx.Response) -> None:
        try:
            limit = float(response.headers["x-ratelimit-limit-tokens"])
            remaining = float(response.headers["x-ratelimit-remaining-tokens"])
        except (KeyError, ValueError):
            return
        if limit > 0:
            self._quotas[model] = _Quota(limit, remaining, time.monotonic())


def _retry_after(response: httpx.Response, attempt: int) -> float:
    try:
        return float(response.headers["retry-after"])
    except (KeyError, ValueError):
        return float(5 * 2**attempt)


def _record_usage(usage: Usage, model: str, reported: dict[str, Any]) -> None:
    prompt, completion = reported["prompt_tokens"], reported["completion_tokens"]
    cached = (reported.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    price_in, price_cached, price_out = _PRICES.get(model, (0.0, 0.0, 0.0))
    if model not in _PRICES:
        log.warning("No price known for %s; its cost is counted as zero", model)
    cost = ((prompt - cached) * price_in + cached * price_cached + completion * price_out) / 1e6

    entry = next((item for item in usage.llm if item.model == model), None)
    if entry is None:
        entry = ModelUsage(model=model)
        usage.llm.append(entry)
    entry.calls += 1
    entry.prompt_tokens += prompt
    entry.completion_tokens += completion
    entry.estimated_cost_usd = round(entry.estimated_cost_usd + cost, 6)
    usage.total_tokens += prompt + completion
    usage.estimated_cost_usd = round(usage.estimated_cost_usd + cost, 6)
