import json

import httpx
import pytest
from pydantic import SecretStr

from lead_enricher import search as search_module
from lead_enricher.models import Usage
from lead_enricher.search import SearchError, SearchResult, TavilyClient, is_profile_of


def profile(content: str, url: str = "https://www.linkedin.com/in/jordandearsley") -> SearchResult:
    return SearchResult(url=url, title=url, content=content)


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("# Jordan Dearsley\nHeadline: Founder, CEO at Vapi", True),
        ("# Jordan D\n## Experience\n- Founder, CEO at Vapi (Aug 2023 to present)", True),
        ("# Jordan Dearsley\nHeadline: Co-Founder and CTO, Vapi", True),
        ("# Jordan Dearsley\nWater Resources Student at McElhanney", False),
        ("# Jaden Dearsley\nReposted: Jordan Dearsley, founder of Vapi", False),
        ("# Jordan Dearsley\nLocation: Vapi, Gujarat, India", False),
        ("Founder, CEO at Vapi", False),
    ],
    ids=["exact", "initial", "comma", "namesake", "other person", "vapi the city", "no heading"],
)
def test_profile_must_match_both_name_and_employer(content: str, expected: bool) -> None:
    assert is_profile_of(profile(content), "Jordan Dearsley", ["Vapi"]) is expected


def client(http: httpx.AsyncClient) -> TavilyClient:
    return TavilyClient(http, SecretStr("test"))


async def test_find_linkedin_skips_posts_and_namesakes() -> None:
    results = [
        profile("# Jordan Dearsley\nStudent at UBC", "https://www.linkedin.com/in/other"),
        profile("# Jordan Dearsley\nCEO at Vapi", "https://www.linkedin.com/posts/some-post"),
        profile("# Jordan Dearsley\nCEO at Vapi", "https://ca.linkedin.com/in/JordanDearsley?x=1"),
    ]
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"results": [r.model_dump() for r in results]})

    usage = Usage()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        found = await client(http).find_linkedin("Jordan Dearsley", ["Vapi"], usage)
    assert found == "https://www.linkedin.com/in/jordandearsley"
    assert requests[0]["include_domains"] == ["linkedin.com/in"]
    assert usage.search_calls == 1


async def test_search_retries_server_errors_but_not_a_bad_key(monkeypatch) -> None:
    async def no_wait(_: float) -> None:
        pass

    monkeypatch.setattr(search_module.asyncio, "sleep", no_wait)
    for status, expected_calls in [(500, 3), (401, 1)]:
        calls = []

        def handler(request: httpx.Request, status=status, calls=calls) -> httpx.Response:
            calls.append(request)
            return httpx.Response(status)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            with pytest.raises(SearchError, match=str(status)):
                await client(http).search("q", Usage())
        assert len(calls) == expected_calls
