import json
from typing import Any

import httpx
import pytest

from lead_enricher import llm as llm_module
from lead_enricher.config import Settings
from lead_enricher.extraction import CompanyExtraction, PeopleExtraction
from lead_enricher.llm import GroqClient, LLMError
from lead_enricher.models import Usage

MESSAGES = [{"role": "user", "content": "hi"}]


def reply(content: str, headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.Response(
        200,
        headers=headers,
        json={
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 100},
        },
    )


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    recorded: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        recorded.append(seconds)

    monkeypatch.setattr(llm_module.asyncio, "sleep", fake_sleep)
    return recorded


async def run(
    settings: Settings, *responses: httpx.Response | Exception
) -> tuple[Any, Usage, list[Any]]:
    """Extract once against scripted responses; returns (result, usage, request bodies)."""
    queue, bodies = list(responses), []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        response = queue.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    usage = Usage()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        try:
            result: Any = await GroqClient(http, settings).extract(
                PeopleExtraction, MESSAGES, usage
            )
        except LLMError as exc:
            result = exc
    return result, usage, bodies


async def test_sends_strict_schema_and_records_cost(settings: Settings) -> None:
    result, usage, bodies = await run(settings, reply('{"people": []}'))
    assert result == PeopleExtraction(people=[])
    assert bodies[0]["response_format"]["json_schema"]["strict"] is True
    assert usage.total_tokens == 1100
    assert usage.estimated_cost_usd == pytest.approx((1000 * 0.33 + 100 * 0.71) / 1e6)


def test_schemas_meet_strict_mode_requirements() -> None:
    schema = CompanyExtraction.model_json_schema()
    for part in [schema, *schema["$defs"].values()]:
        assert part["additionalProperties"] is False
        assert set(part["required"]) == set(part["properties"])


async def test_short_rate_limit_waits_as_told_then_succeeds(settings, sleeps) -> None:
    limited = httpx.Response(429, headers={"retry-after": "7"})
    result, _, bodies = await run(settings, limited, reply('{"people": []}'))
    assert isinstance(result, PeopleExtraction)
    assert sleeps == [7.0]
    assert len({body["model"] for body in bodies}) == 1


async def test_exhausted_daily_quota_switches_model_without_waiting(settings, sleeps) -> None:
    exhausted = httpx.Response(429, headers={"retry-after": "3600"})
    _, usage, bodies = await run(settings, exhausted, reply('{"people": []}'))
    assert sleeps == []
    assert [body["model"] for body in bodies] == settings.extraction_models
    assert usage.llm[0].model == settings.extraction_models[1]


async def test_malformed_output_and_network_errors_are_retried(settings, sleeps) -> None:
    result, usage, bodies = await run(
        settings,
        httpx.ConnectTimeout("slow"),
        httpx.Response(503),
        reply('{"people": [{"name": "trunc'),
        reply('{"people": []}'),
    )
    assert isinstance(result, PeopleExtraction)
    assert len(bodies) == 4
    assert bodies[0]["temperature"] == 0 < bodies[-1]["temperature"]
    assert usage.llm[0].calls == 2, "a malformed answer still costs tokens"


async def test_error_when_every_model_fails(settings, sleeps) -> None:
    result, _, bodies = await run(settings, *[httpx.Response(500)] * 8)
    assert isinstance(result, LLMError)
    assert len(bodies) == 8


async def test_bad_key_fails_immediately_with_a_useful_message(settings, sleeps) -> None:
    result, _, bodies = await run(settings, httpx.Response(401))
    assert isinstance(result, LLMError)
    assert "GROQ_API_KEY" in str(result)
    assert len(bodies) == 1


async def test_waits_for_token_allowance_before_next_call(settings, sleeps) -> None:
    used_up = {"x-ratelimit-limit-tokens": "8000", "x-ratelimit-remaining-tokens": "0"}
    responses = [reply('{"people": []}', used_up), reply('{"people": []}')]
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: responses.pop(0))) as http:
        client = GroqClient(http, settings)
        for _ in range(2):
            await client.extract(PeopleExtraction, MESSAGES, Usage())
    assert len(sleeps) == 1
    assert 5 < sleeps[0] < 30
