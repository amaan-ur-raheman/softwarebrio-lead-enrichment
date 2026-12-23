"""Tavily web search, used only to fill gaps the company's own site leaves."""

import asyncio
import logging
import re

import httpx
from pydantic import BaseModel, SecretStr, ValidationError

from lead_enricher.models import Usage
from lead_enricher.preprocess import canonical_linkedin_profile
from lead_enricher.textmatch import normalize_text

log = logging.getLogger(__name__)

TAVILY_URL = "https://api.tavily.com/search"
_ROLE = (
    r"(?:founder|ceo|cto|coo|cfo|cpo|cro|cmo|chief \w+(?: \w+)? officer|president|head|vp"
    r"|director|lead|engineer|manager|partner)"
)


class SearchError(Exception):
    pass


class SearchResult(BaseModel):
    title: str = ""
    url: str
    content: str = ""


class _Response(BaseModel):
    results: list[SearchResult]


class TavilyClient:
    def __init__(self, http: httpx.AsyncClient, api_key: SecretStr) -> None:
        self._http = http
        self._api_key = api_key

    async def search(
        self, query: str, usage: Usage, include_domains: list[str] | None = None
    ) -> list[SearchResult]:
        payload = {"query": query, "max_results": 5, "include_domains": include_domains or []}
        problem = ""
        for attempt in range(3):
            if attempt:
                await asyncio.sleep(2**attempt)
            try:
                response = await self._http.post(
                    TAVILY_URL,
                    json=payload,
                    headers={"Authorization": f"Bearer {self._api_key.get_secret_value()}"},
                    timeout=30,
                )
            except httpx.HTTPError as exc:
                problem = type(exc).__name__
                continue
            if response.status_code == 200:
                usage.search_calls += 1
                try:
                    return _Response.model_validate_json(response.content).results
                except ValidationError as exc:
                    raise SearchError("Search returned an unexpected response") from exc
            problem = f"HTTP {response.status_code}"
            if response.status_code != 429 and response.status_code < 500:
                break
        raise SearchError(f"Search failed: {problem}")

    async def find_linkedin(self, name: str, companies: list[str], usage: Usage) -> str | None:
        results = await self.search(f"{name} {companies[0]}", usage, ["linkedin.com/in"])
        for result in results:
            profile = canonical_linkedin_profile(result.url)
            if profile and is_profile_of(result, name, companies):
                return profile
        return None


def is_profile_of(result: SearchResult, name: str, companies: list[str]) -> bool:
    """True if the profile is headed by this name and lists a role at one of `companies`.

    Both are needed: namesakes are common, and other people's profiles mention founders in posts.
    """
    heading = re.search(r"^#\s+(.+)$", result.content, re.M)
    if not heading or not _name_matches(normalize_text(heading[1]), normalize_text(name)):
        return False
    lines = [normalize_text(line) for line in result.content.splitlines()]
    return any(
        re.search(rf"\b{_ROLE}\b.{{0,40}}\b{re.escape(normalize_text(company))}\b", line)
        for line in lines
        for company in companies
    )


def _name_matches(heading: str, name: str) -> bool:
    if f"{heading} ".startswith(f"{name} "):
        return True
    # LinkedIn shortens some surnames to an initial: "Jordan D".
    first, *_, last = name.split()
    return heading == f"{first} {last[0]}"
