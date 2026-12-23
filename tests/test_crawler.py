"""Drives real Chromium against a local server that misbehaves in known ways."""

import pytest

from lead_enricher.config import Settings
from lead_enricher.crawler import Crawler, _classify
from lead_enricher.models import PageCategory, PageStatus


async def test_crawl_survives_every_failure_mode(site_server, settings: Settings) -> None:
    async with Crawler(settings) as crawler, crawler.open_site([site_server.url]) as site:
        await site.crawl()
    by_path = {page.record.url.removeprefix(site_server.url): page for page in site.pages}

    assert by_path["/"].record.category is PageCategory.HOME
    assert "Chief Executive Officer</p>" in by_path["/about"].html, "JavaScript content missing"
    assert "Road Runner" in by_path["/about?page=2"].html, "pagination not followed"
    assert "Bugs Bunny" in by_path["/humans"].html, "link text not used for discovery"
    assert by_path["/contact"].record.status is PageStatus.BLOCKED
    assert by_path["/pricing"].record.status is PageStatus.TIMEOUT
    assert by_path["/secret"].record.status is PageStatus.ROBOTS_DISALLOWED
    assert "/secret" not in site_server.hits
    assert not any("elsewhere.test" in url for url in site.links)


async def test_redirect_to_known_page_is_not_a_duplicate(site_server, settings: Settings) -> None:
    async with Crawler(settings) as crawler, crawler.open_site([site_server.url]) as site:
        assert await site.visit(f"{site_server.url}/about")
        assert await site.visit(f"{site_server.url}/company") is None
    assert len(site.pages) == 1


async def test_unreachable_site_is_recorded_and_next_start_url_tried(
    site_server, settings: Settings
) -> None:
    async with (
        Crawler(settings) as crawler,
        crawler.open_site(["http://no-such-host.invalid", site_server.url]) as site,
    ):
        await site.crawl()
    assert site.pages[0].record.status is PageStatus.ERROR
    assert site.pages[1].ok


async def test_time_limit_keeps_pages_already_fetched(site_server, settings: Settings) -> None:
    limited = settings.model_copy(update={"crawl_timeout_s": 3})
    async with Crawler(limited) as crawler, crawler.open_site([site_server.url]) as site:
        await site.crawl()
    assert site.ok_pages
    assert any("Crawl stopped" in warning for warning in site.warnings)


async def test_browser_is_relaunched_after_a_crash(site_server, settings: Settings) -> None:
    async with Crawler(settings) as crawler:
        await (await crawler._get_browser()).close()
        async with crawler.open_site([site_server.url]) as site:
            page = await site.visit(site_server.url)
    assert page and page.ok


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ((200, "text/html", "Acme", "hello"), PageStatus.OK),
        ((200, "text/html", "Just a moment...", "wait"), PageStatus.BLOCKED),
        ((200, "text/html", "404 | Acme", "oops"), PageStatus.NOT_FOUND),
        ((200, "text/html", "Acme", "Access denied " + "long page " * 200), PageStatus.OK),
        ((200, "application/pdf", "", "x"), PageStatus.ERROR),
        ((503, "text/html", "Down", "x"), PageStatus.ERROR),
        ((200, "text/html", "Acme", "  "), PageStatus.ERROR),
    ],
)
def test_classify(args: tuple[int, str, str, str], expected: PageStatus) -> None:
    assert _classify(*args)[0] is expected
