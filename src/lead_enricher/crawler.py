"""Headless-browser crawler. One failing page or site is recorded, never raised."""

import asyncio
import ipaddress
import logging
import re
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from types import TracebackType
from typing import Self
from urllib.parse import urljoin

import httpx
from playwright.async_api import (
    Browser,
    BrowserContext,
    Playwright,
    Response,
    Route,
    async_playwright,
)
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page as BrowserPage
from playwright.async_api import TimeoutError as PlaywrightTimeout
from protego import Protego

from lead_enricher.config import Settings
from lead_enricher.models import PageCategory, PageRecord, PageStatus
from lead_enricher.urls import (
    Link,
    canonicalize,
    categorize,
    guess_links,
    pick_next,
    resolve_links,
    site_host,
)

log = logging.getLogger(__name__)

BOT_NAME = "LeadEnricherBot"
USER_AGENT = f"Mozilla/5.0 (compatible; {BOT_NAME}/1.0)"

_CHALLENGE = re.compile(
    r"just a moment|attention required|access denied|verify(ing)? (that )?you are (a )?human"
    r"|are you a robot|unusual traffic|checking your browser",
    re.I,
)
_SOFT_404 = re.compile(r"\b404\b|page (can.?t be|could not be|not) found", re.I)
_SKIPPED_RESOURCES = {"image", "media", "font"}
_MAX_CRAWL_DELAY_S = 10
_RETRY_DELAY_S = 2.0
_MAX_RETRY_DELAY_S = 20.0
_RENDER_TIMEOUT_S = 15.0
_MAX_SITEMAP_LINKS = 5000

_READ_ANCHORS = """() => [...document.querySelectorAll('a[href]')].map(a => [
    a.getAttribute('href'), a.innerText || a.getAttribute('aria-label') || '', a.rel || ''])"""


@dataclass
class FetchedPage:
    record: PageRecord
    html: str = ""
    title: str = ""
    links: tuple[Link, ...] = ()
    retry_after: str = ""

    @property
    def ok(self) -> bool:
        return self.record.status is PageStatus.OK


class Crawler:
    """Owns one browser, relaunching it if it crashes between sites."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = asyncio.Lock()
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None

    async def __aenter__(self) -> Self:
        self._playwright = await async_playwright().start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._browser:
            await self._browser.close()
        if self._playwright:
            await self._playwright.stop()

    async def _get_browser(self) -> Browser:
        async with self._lock:
            if self._playwright is None:
                raise RuntimeError("Crawler must be used as an async context manager")
            if self._browser is None or not self._browser.is_connected():
                self._browser = await self._playwright.chromium.launch()
            return self._browser

    @asynccontextmanager
    async def open_site(self, start_urls: list[str]) -> AsyncIterator["Site"]:
        browser = await self._get_browser()
        context = await browser.new_context(user_agent=USER_AGENT, locale="en-US")
        await context.route("**/*", _skip_heavy_resources)
        try:
            async with httpx.AsyncClient(
                headers={"User-Agent": USER_AGENT}, timeout=10, follow_redirects=True
            ) as http:
                yield Site(context, http, self._settings, start_urls)
        finally:
            try:
                await context.close()
            except PlaywrightError as exc:
                log.debug("Browser context was already closed: %s", exc)


class Site:
    """Crawl state for one company website."""

    def __init__(
        self,
        context: BrowserContext,
        http: httpx.AsyncClient,
        settings: Settings,
        start_urls: list[str],
    ) -> None:
        self._context = context
        self._http = http
        self._settings = settings
        self._start_urls = start_urls
        self._robots: Protego | None = None
        self._visited: set[str] = set()
        self.pages: list[FetchedPage] = []
        self.links: dict[str, Link] = {}
        self.warnings: list[str] = []

    @property
    def ok_pages(self) -> list[FetchedPage]:
        return [page for page in self.pages if page.ok]

    async def crawl(self) -> None:
        """Visit the homepage, then the most useful subpages, within the time limit."""
        try:
            async with asyncio.timeout(self._settings.crawl_timeout_s):
                await self._crawl()
        except TimeoutError:
            self.warnings.append(
                f"Crawl stopped after {self._settings.crawl_timeout_s:.0f}s; using pages so far"
            )

    async def _crawl(self) -> None:
        home = await self._open_home()
        if home is None:
            return
        self._add_links(await self._sitemap_links(home.record.url))
        self._add_links(guess_links(home.record.url, self.links.values()))
        counts: Counter[PageCategory] = Counter()
        # Failed pages do not use up the page budget, but attempts are still bounded.
        for _ in range(self._settings.max_pages * 2):
            if len(self.ok_pages) >= self._settings.max_pages:
                break
            link = pick_next(self.links.values(), self._visited, counts)
            if link is None:
                break
            page = await self.visit(link.url, link.text)
            if page and page.ok:
                counts[page.record.category] += 1

    async def _open_home(self) -> FetchedPage | None:
        for url in self._start_urls:
            await self._load_robots(url)
            page = await self.visit(url, is_home=True)
            if page and page.ok:
                return page
            if page and page.record.status in (PageStatus.BLOCKED, PageStatus.ROBOTS_DISALLOWED):
                break
        return None

    async def visit(
        self, url: str, link_text: str = "", *, is_home: bool = False
    ) -> FetchedPage | None:
        """Fetch one page. Returns None when it duplicates a page already fetched."""
        url = canonicalize(url)
        self._visited.add(url)
        if self._robots and not self._robots.can_fetch(url, BOT_NAME):
            page = _failed(url, PageStatus.ROBOTS_DISALLOWED, "Disallowed by robots.txt")
        else:
            await self._respect_crawl_delay()
            page = await self._fetch_with_retry(url)

        final_url = canonicalize(page.record.url)
        if final_url != url:
            if any(p.ok and canonicalize(p.record.url) == final_url for p in self.pages):
                log.info("Skipped %s: redirects to %s", url, final_url)
                return None
            self._visited.add(final_url)
            if page.ok and not is_home and site_host(final_url) != site_host(url):
                page = _failed(url, PageStatus.ERROR, f"Redirected off site to {final_url}")
        # Judge a page by where it ended up: /team may redirect to /pricing.
        page.record.category = (
            PageCategory.HOME
            if is_home
            else categorize(final_url, link_text if final_url == url else "")
        )
        self.pages.append(page)
        self._add_links(page.links)
        log.info("%-10s %s", page.record.status, page.record.url)
        return page

    async def _fetch_with_retry(self, url: str) -> FetchedPage:
        page = await self._fetch(url)
        transient = page.record.status in (PageStatus.TIMEOUT, PageStatus.ERROR) and (
            page.record.http_status is None or page.record.http_status >= 500
        )
        if page.record.http_status == 429 or (
            transient and "ERR_NAME_NOT_RESOLVED" not in (page.record.detail or "")
        ):
            asked = float(page.retry_after) if page.retry_after.isdecimal() else 0.0
            await asyncio.sleep(min(max(asked, _RETRY_DELAY_S), _MAX_RETRY_DELAY_S))
            page = await self._fetch(url)
        return page

    async def _fetch(self, url: str) -> FetchedPage:
        try:
            tab = await self._context.new_page()
        except PlaywrightError as exc:
            return _failed(url, PageStatus.ERROR, exc.message)
        try:
            # Reading a page whose script never yields would block forever without a limit.
            async with asyncio.timeout(self._settings.page_timeout_s + _RENDER_TIMEOUT_S):
                response = await tab.goto(
                    url,
                    wait_until="domcontentloaded",
                    timeout=self._settings.page_timeout_s * 1000,
                )
                if not self._settings.allow_private_hosts and await _is_private(response):
                    return _failed(url, PageStatus.ERROR, "Resolves to a private address")
                await _wait_for_content(tab)
                return await _read_page(tab, response)
        except (PlaywrightTimeout, TimeoutError):
            return _failed(url, PageStatus.TIMEOUT, "Page did not load in time")
        except PlaywrightError as exc:
            return _failed(url, PageStatus.ERROR, exc.message.splitlines()[0])
        finally:
            try:
                await tab.close()
            except PlaywrightError as exc:
                log.debug("Tab was already closed: %s", exc)

    def _add_links(self, links: list[Link] | tuple[Link, ...]) -> None:
        for link in links:
            known = self.links.get(link.url)
            if known is None or (link.text and not known.text):
                self.links[link.url] = link

    async def _load_robots(self, url: str) -> None:
        self._robots = None
        text = await self._get_text(urljoin(url, "/robots.txt"))
        if text:
            self._robots = Protego.parse(text)

    async def _respect_crawl_delay(self) -> None:
        delay = self._robots.crawl_delay(BOT_NAME) if self._robots else None
        if delay and self.pages:
            await asyncio.sleep(min(delay, _MAX_CRAWL_DELAY_S))

    async def _sitemap_links(self, home_url: str) -> list[Link]:
        """Page links from sitemap.xml, following at most three nested sitemaps."""
        text = await self._get_text(urljoin(home_url, "/sitemap.xml"))
        urls = _sitemap_urls(text)
        for nested in [u for u in urls if u.endswith(".xml")][:3]:
            if site_host(nested) == site_host(home_url):
                urls += _sitemap_urls(await self._get_text(nested))
        return resolve_links(home_url, [(u, "", "") for u in urls[:_MAX_SITEMAP_LINKS]])

    async def _get_text(self, url: str) -> str:
        try:
            response = await self._http.get(url)
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            log.info("Could not fetch %s: %s", url, type(exc).__name__)
            return ""
        return response.text if response.status_code == 200 else ""


def _failed(url: str, status: PageStatus, detail: str) -> FetchedPage:
    return FetchedPage(
        PageRecord(url=url, category=PageCategory.OTHER, status=status, detail=detail)
    )


def _sitemap_urls(xml: str) -> list[str]:
    return re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", xml)


async def _skip_heavy_resources(route: Route) -> None:
    if route.request.resource_type in _SKIPPED_RESOURCES:
        await route.abort()
    else:
        await route.continue_()


async def _is_private(response: Response | None) -> bool:
    address = await response.server_addr() if response else None
    if not address:
        return False
    return not ipaddress.ip_address(address["ipAddress"].strip("[]")).is_global


async def _wait_for_content(tab: BrowserPage) -> None:
    """Wait until client-side rendering settles: visible text stops growing.

    Network idle is not used because analytics and chat widgets can keep it from ever firing.
    """
    previous = -1
    for step in range(20):
        length: int = await tab.evaluate("document.body ? document.body.innerText.length : 0")
        if length == previous and (length > 200 or step >= 12):
            break
        previous = length
        # Scrolling triggers sections that only render once they come into view.
        await tab.evaluate("window.scrollBy(0, document.documentElement.scrollHeight / 4)")
        await tab.wait_for_timeout(300)


async def _read_page(tab: BrowserPage, response: Response | None) -> FetchedPage:
    title = await tab.title()
    text: str = await tab.evaluate("document.body ? document.body.innerText.slice(0, 3000) : ''")
    code = response.status if response else None
    content_type = response.headers.get("content-type", "") if response else ""
    status, detail = _classify(code, content_type, title, text)
    record = PageRecord(
        url=canonicalize(tab.url),
        category=PageCategory.OTHER,
        status=status,
        http_status=code,
        detail=detail,
    )
    if status is not PageStatus.OK:
        retry_after = response.headers.get("retry-after", "") if response else ""
        return FetchedPage(record, title=title, retry_after=retry_after)
    anchors: list[tuple[str, str, str]] = await tab.evaluate(_READ_ANCHORS)
    links = tuple(resolve_links(tab.url, anchors))
    return FetchedPage(record, html=await tab.content(), title=title, links=links)


def _classify(
    code: int | None, content_type: str, title: str, text: str
) -> tuple[PageStatus, str | None]:
    short = len(text) < 1500
    # Ordinary pages may mention these phrases, so body text counts only on error responses.
    challenge_text = f"{title} {text}" if code and code >= 400 else title
    if code in (401, 403, 429) or (_CHALLENGE.search(challenge_text) and short):
        return PageStatus.BLOCKED, f"Bot protection or access control (HTTP {code})"
    if code in (404, 410) or (_SOFT_404.search(title) and short):
        return PageStatus.NOT_FOUND, None
    if code and code >= 400:
        return PageStatus.ERROR, f"HTTP {code}"
    if content_type and "html" not in content_type:
        return PageStatus.ERROR, f"Not an HTML page ({content_type})"
    if not text.strip():
        return PageStatus.ERROR, "Page rendered no text"
    return PageStatus.OK, None
