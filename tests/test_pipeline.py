"""End-to-end runs: real browser and local site, with only the paid APIs faked."""

import json
from typing import Any

import httpx
import pytest

from lead_enricher import pipeline
from lead_enricher.config import Settings
from lead_enricher.crawler import Crawler
from lead_enricher.llm import GROQ_URL, GroqClient
from lead_enricher.models import CompanyProfile
from lead_enricher.pipeline import Enricher
from lead_enricher.search import TavilyClient

EXTRACTION = {
    "company_name": "Acme",
    "what_they_do": "Acme builds rockets",
    "how_it_helps": "It helps hobbyists fly.",
    "target_audience": "Rocket hobbyists",
    "contact_emails": [{"email": "hello@acme.test", "purpose": "general"}],
    "people": [
        {
            "name": name,
            "title": title,
            "is_founder": False,
            "employer": "Acme",
            "relationship": "founder_or_employee",
            "linkedin_url": None,
        }
        for name, title in [("Wile Coyote", "Chief Executive Officer"), ("Made Up", "CFO")]
    ],
}
PROFILE = {
    "url": "https://www.linkedin.com/in/wile",
    "title": "Wile",
    "content": "# Wile Coyote\nHeadline: CEO at Acme",
}


def fake_apis(*, llm_status: int = 200, search_status: int = 200) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) != GROQ_URL:
            return httpx.Response(search_status, json={"results": [PROFILE]})
        message = {"content": json.dumps(EXTRACTION)}
        usage = {"prompt_tokens": 100, "completion_tokens": 10}
        return httpx.Response(llm_status, json={"choices": [{"message": message}], "usage": usage})

    return httpx.MockTransport(handler)


async def enrich(
    site_url: str, settings: Settings, monkeypatch: pytest.MonkeyPatch, **api: Any
) -> CompanyProfile:
    monkeypatch.setattr(pipeline, "start_urls", lambda domain: [site_url])
    settings = settings.model_copy(update={"max_pages": 2})
    async with httpx.AsyncClient(transport=fake_apis(**api)) as http, Crawler(settings) as crawler:
        search = TavilyClient(http, settings.tavily_api_key)
        return await Enricher(crawler, GroqClient(http, settings), search, settings).enrich(
            "acme.test"
        )


async def test_full_run_returns_only_verified_facts(site_server, settings, monkeypatch) -> None:
    profile = await enrich(site_server.url, settings, monkeypatch)
    assert profile.status == "success"
    assert profile.company_overview == "Acme builds rockets. It helps hobbyists fly."
    assert [contact.email for contact in profile.contact_points] == ["hello@acme.test"]
    [leader] = profile.leadership
    assert (leader.name, leader.title) == ("Wile Coyote", "Chief Executive Officer")
    assert leader.linkedin_url == "https://www.linkedin.com/in/wile"
    assert (leader.source, leader.linkedin_source) == ("website", "search")
    assert profile.usage.total_tokens == 110
    assert profile.usage.search_calls == 1


async def test_llm_outage_keeps_contacts(site_server, settings, monkeypatch) -> None:
    profile = await enrich(site_server.url, settings, monkeypatch, llm_status=400)
    assert profile.status == "partial"
    assert [contact.email for contact in profile.contact_points] == ["hello@acme.test"]
    assert any("LLM extraction failed" in warning for warning in profile.warnings)


async def test_empty_answers_are_not_reported_as_an_overview(
    site_server, settings, monkeypatch
) -> None:
    for field in ("what_they_do", "how_it_helps", "target_audience"):
        monkeypatch.setitem(EXTRACTION, field, " ")
    profile = await enrich(site_server.url, settings, monkeypatch)
    assert profile.company_overview is None
    assert profile.target_audience is None
    assert profile.status == "partial"


async def test_search_outage_keeps_leaders(site_server, settings, monkeypatch) -> None:
    profile = await enrich(site_server.url, settings, monkeypatch, search_status=400)
    assert profile.status == "success"
    assert profile.leadership[0].linkedin_url is None
    assert any("LinkedIn lookup stopped" in warning for warning in profile.warnings)


async def test_one_bad_domain_does_not_affect_the_others(settings, monkeypatch) -> None:
    def urls(domain: str) -> list[str]:
        if domain == "bug.test":
            raise RuntimeError("programming error")
        return ["http://no-such-host.invalid"]

    monkeypatch.setattr(pipeline, "start_urls", urls)
    saved: list[int] = []

    def save(partial: pipeline.RunReport) -> None:
        partial.model_dump_json()
        saved.append(len(partial.results))
        raise OSError("disk full")

    report = await pipeline.run(
        ["m\udcfcnchen.de", "bug.test", "down.test", "down.test"], settings, save
    )
    assert [result.domain for result in report.results] == ["m?nchen.de", "bug.test", "down.test"]
    assert all(result.status == "failed" and result.warnings for result in report.results)
    assert saved == [1, 2, 3], "results are saved as each domain finishes"
