import json
from typing import Any

from lead_enricher.agent import LeadershipAgent, leadership_lines
from lead_enricher.crawler import FetchedPage
from lead_enricher.llm import LLMError
from lead_enricher.models import PageCategory, PageRecord, PageStatus, Usage
from lead_enricher.search import SearchError, SearchResult
from lead_enricher.urls import Link

HOME = "https://acme.test/"
STORY = "https://acme.test/our-story-page"
CONF = "https://acme.test/acmecon"


def page(url: str, html: str = "") -> FetchedPage:
    record = PageRecord(url=url, category=PageCategory.OTHER, status=PageStatus.OK)
    return FetchedPage(record, html=html)


class FakeSite:
    def __init__(self) -> None:
        self.pages = [page(HOME)]
        self.ok_pages = self.pages
        self.links = {STORY: Link(STORY), f"{HOME}docs": Link(f"{HOME}docs")}
        self.visited: list[str] = []

    async def visit(self, url: str) -> FetchedPage:
        self.visited.append(url)
        return page(url, "<p>Wile Coyote</p><p>Founder and CEO</p><p>Unrelated</p><p>Text</p>")


class FakeLLM:
    """Plays back tool calls and records the conversation it was shown."""

    def __init__(self, *calls: tuple[str, dict[str, str]]) -> None:
        self.calls = list(calls)
        self.messages: list[dict[str, Any]] = []
        self.tools: list[str] = []

    async def choose_tool(self, tools: Any, messages: Any, usage: Usage) -> dict[str, Any]:
        self.messages = list(messages)
        self.tools = [tool["function"]["name"] for tool in tools]
        if not self.calls:
            raise LLMError("quota used up")
        name, arguments = self.calls.pop(0)
        function = {"name": name, "arguments": json.dumps(arguments)}
        return {"tool_calls": [{"id": "1", "type": "function", "function": function}]}


class FakeSearch:
    def __init__(self, *results: SearchResult, error: bool = False) -> None:
        self.results, self.error = list(results), error

    async def search(self, query: str, usage: Usage) -> list[SearchResult]:
        if self.error:
            raise SearchError("Search failed: HTTP 500")
        return self.results


def agent(llm: FakeLLM, search: FakeSearch | None, site: FakeSite) -> LeadershipAgent:
    return LeadershipAgent(llm, search, site, "Acme", Usage())  # type: ignore[arg-type]


async def test_opens_a_listed_page_and_shows_only_leadership_lines() -> None:
    llm, site = FakeLLM(("open_page", {"url": STORY}), ("finish", {"reason": "done"})), FakeSite()
    findings = await agent(llm, None, site).run(4)
    assert "Wile Coyote" in findings.website.texts[STORY]
    assert llm.messages[-1]["content"] == "Wile Coyote\nFounder and CEO\nUnrelated"
    assert f"{HOME}docs" not in llm.messages[1]["content"]
    assert "web_search" not in llm.tools, "no search tool without a search key"


async def test_company_site_is_tried_before_the_web() -> None:
    llm, site = FakeLLM(("finish", {"reason": "x"})), FakeSite()
    site.links[f"{HOME}customers/founders"] = Link(f"{HOME}customers/founders")
    await agent(llm, FakeSearch(), site).run(4)
    assert llm.tools == ["open_page", "finish"]
    assert "customers/founders" not in llm.messages[1]["content"]

    llm, site.links = FakeLLM(("finish", {"reason": "x"})), {}
    await agent(llm, FakeSearch(), site).run(4)
    assert llm.tools == ["web_search", "finish"]


async def test_never_opens_urls_that_were_not_offered() -> None:
    llm, site = (
        FakeLLM(("open_page", {"url": "http://169.254.169.254/"}), ("finish", {})),
        FakeSite(),
    )
    await agent(llm, None, site).run(4)
    assert site.visited == []


async def test_search_separates_third_party_text_from_openable_company_pages() -> None:
    search = FakeSearch(
        SearchResult(url="https://news.test/acme", title="Acme", content="Founder Bugs Bunny"),
        SearchResult(url=CONF, title="AcmeCon", content="Speakers"),
    )
    calls = [("open_page", {"url": STORY}), ("web_search", {"query": "acme ceo"})]
    llm = FakeLLM(*calls, ("open_page", {"url": CONF}))
    site = FakeSite()
    findings = await agent(llm, search, site).run(3)
    assert set(findings.search.texts) == {"https://news.test/acme"}
    assert set(findings.website.texts) == {STORY, CONF}


async def test_step_limit_and_failures_end_cleanly() -> None:
    site = FakeSite()
    endless = FakeLLM(*[("web_search", {"query": "x"})] * 9)
    findings = await agent(endless, FakeSearch(error=True), site).run(3)
    assert len(endless.calls) == 6
    assert "Search failed: HTTP 500" in findings.warnings

    findings = await agent(FakeLLM(), None, site).run(3)
    assert "quota used up" in findings.warnings[0]


def test_leadership_lines_keep_the_neighbouring_name() -> None:
    text = "Intro\nAna Ruiz\nCTO\nQuote\nLater\nProducts for octopus owners"
    assert leadership_lines(text) == "Ana Ruiz\nCTO\nQuote"
