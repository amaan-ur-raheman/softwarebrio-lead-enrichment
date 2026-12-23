"""Runs every stage for each domain and guarantees one result per input, whatever fails."""

import asyncio
import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Literal

import httpx

from lead_enricher.agent import Findings, LeadershipAgent, leadership_lines
from lead_enricher.confidence import score
from lead_enricher.config import Settings
from lead_enricher.crawler import Crawler, Site
from lead_enricher.extraction import (
    extract_company,
    extract_people,
    includes_top_leader,
    verified_contacts,
    verified_leaders,
)
from lead_enricher.llm import GroqClient, LLMError
from lead_enricher.models import CompanyProfile, Leader, PageCategory, RunReport
from lead_enricher.preprocess import build_context, collect_evidence
from lead_enricher.search import SearchError, TavilyClient
from lead_enricher.textmatch import tidy
from lead_enricher.urls import normalize_domain, site_host

log = logging.getLogger(__name__)

_FINDING_CHARS = 2000


def start_urls(domain: str) -> list[str]:
    return [f"https://{domain}", f"https://www.{domain}", f"http://{domain}"]


class Enricher:
    def __init__(
        self, crawler: Crawler, llm: GroqClient, search: TavilyClient | None, settings: Settings
    ) -> None:
        self._crawler = crawler
        self._llm = llm
        self._search = search
        self._settings = settings

    async def enrich(self, raw_domain: str) -> CompanyProfile:
        """Never raises: whatever was gathered before a failure is returned with a warning."""
        started = time.monotonic()
        # Command line arguments can hold undecodable bytes, which JSON cannot represent.
        printable = raw_domain.strip().encode("utf-8", "replace").decode()
        profile = CompanyProfile(domain=printable, status="failed")
        try:
            profile.domain = normalize_domain(printable)
            await self._fill(profile)
        except ValueError as exc:
            log.warning("%s: %s", raw_domain, exc)
            profile.warnings.append(str(exc))
        except Exception as exc:
            log.exception("%s failed unexpectedly", raw_domain)
            profile.warnings.append(f"Unexpected {type(exc).__name__}; see the log")
        profile.data_confidence_score, profile.confidence_breakdown = score(profile)
        profile.status = _status(profile)
        profile.duration_seconds = round(time.monotonic() - started, 1)
        return profile

    async def _fill(self, profile: CompanyProfile) -> None:
        async with self._crawler.open_site(start_urls(profile.domain)) as site:
            try:
                await site.crawl()
                await self._analyse(profile, site)
            finally:
                profile.pages = [page.record for page in site.pages]
                profile.warnings += site.warnings
        await self._add_linkedin_urls(profile)

    async def _analyse(self, profile: CompanyProfile, site: Site) -> None:
        pages = site.ok_pages
        if not pages:
            reason = site.pages[-1].record if site.pages else None
            detail = f": {reason.detail or reason.status}" if reason else ""
            profile.warnings.append(f"No page could be read{detail}")
            return
        host = site_host(pages[0].record.url)
        if host != profile.domain:
            profile.warnings.append(f"Site redirects to {host}")

        # Contacts are stored before the LLM runs, so an LLM outage does not lose them.
        evidence = collect_evidence(pages)
        profile.contact_points = verified_contacts([], evidence)
        profile.contact_page_url = next(
            (p.record.url for p in pages if p.record.category is PageCategory.CONTACT), None
        )
        context = build_context(pages, evidence, self._settings.context_token_budget)
        profile.usage.raw_html_tokens_estimate = context.raw_tokens
        profile.usage.llm_context_tokens_estimate = context.context_tokens

        try:
            company = await extract_company(
                self._llm, profile.domain, context.text, evidence, profile.usage
            )
        except LLMError as exc:
            profile.warnings.append(f"LLM extraction failed: {exc}")
            return
        profile.company_name = company.company_name
        sentences = [tidy(part) for part in (company.what_they_do, company.how_it_helps)]
        profile.company_overview = " ".join(_sentence(text) for text in sentences if text) or None
        profile.target_audience = tidy(company.target_audience) or None
        profile.contact_points = verified_contacts(company.contact_emails, evidence)
        profile.leadership = verified_leaders(company.people, evidence, _names(profile))

        if not includes_top_leader(profile.leadership) and self._settings.max_agent_steps:
            await self._look_for_leaders(profile, site)

    async def _look_for_leaders(self, profile: CompanyProfile, site: Site) -> None:
        names = _names(profile)
        agent = LeadershipAgent(self._llm, self._search, site, names[0], profile.usage)
        findings = await agent.run(self._settings.max_agent_steps)
        profile.warnings += findings.warnings
        known = {contact.email for contact in profile.contact_points}
        profile.contact_points += [
            contact
            for contact in verified_contacts([], findings.website)
            if contact.email not in known
        ]
        context = _findings_context(findings)
        if not context:
            return
        try:
            found = await extract_people(
                self._llm, names[0], profile.domain, context, profile.usage
            )
        except LLMError as exc:
            profile.warnings.append(f"Leadership extraction failed: {exc}")
            return
        leaders: dict[str, Leader] = {}
        # The company's own pages take precedence, unless only another source gives a title.
        for leader in [
            *profile.leadership,
            *verified_leaders(found.people, findings.website, names, "website"),
            *verified_leaders(found.people, findings.search, names, "search"),
        ]:
            earlier = leaders.get(leader.name)
            if earlier is None or (leader.title and not earlier.title):
                leaders[leader.name] = leader
        # Founders and chief executives first, so they are first in line for LinkedIn lookups.
        profile.leadership = sorted(
            leaders.values(), key=lambda leader: not includes_top_leader([leader])
        )

    async def _add_linkedin_urls(self, profile: CompanyProfile) -> None:
        missing = [leader for leader in profile.leadership if not leader.linkedin_url]
        if self._search is None or not missing:
            return
        for leader in missing[: self._settings.max_linkedin_lookups]:
            try:
                url = await self._search.find_linkedin(leader.name, _names(profile), profile.usage)
            except SearchError as exc:
                profile.warnings.append(f"LinkedIn lookup stopped: {exc}")
                return
            if url:
                leader.linkedin_url, leader.linkedin_source = url, "search"


async def run(
    domains: list[str],
    settings: Settings,
    on_progress: Callable[[RunReport], None] = lambda _: None,
) -> RunReport:
    """Enrich every domain. `on_progress` gets the results so far each time one finishes."""
    unique = list(dict.fromkeys(domains))
    finished: dict[str, CompanyProfile] = {}
    slots = asyncio.Semaphore(settings.domain_concurrency)

    async with httpx.AsyncClient() as http, Crawler(settings) as crawler:
        search = TavilyClient(http, settings.tavily_api_key) if settings.tavily_api_key else None
        enricher = Enricher(crawler, GroqClient(http, settings), search, settings)

        async def work(domain: str) -> None:
            async with slots:
                log.info("Starting %s", domain)
                finished[domain] = await enricher.enrich(domain)
            try:
                on_progress(_report(unique, finished))
            except OSError as exc:
                log.warning("Could not save progress: %s", exc)

        await asyncio.gather(*(work(domain) for domain in unique))
    return _report(unique, finished)


def _report(order: list[str], finished: dict[str, CompanyProfile]) -> RunReport:
    results = [finished[domain] for domain in order if domain in finished]
    return RunReport(
        generated_at=datetime.now(UTC),
        results=results,
        total_tokens=sum(result.usage.total_tokens for result in results),
        total_estimated_cost_usd=round(sum(r.usage.estimated_cost_usd for r in results), 6),
    )


def _status(profile: CompanyProfile) -> Literal["success", "partial", "failed"]:
    found = [profile.company_overview, profile.contact_points, profile.leadership]
    if all(found):
        return "success"
    return "partial" if any(found) else "failed"


def _names(profile: CompanyProfile) -> list[str]:
    label = profile.domain.split(".")[0]
    return [profile.company_name or label, label]


def _findings_context(findings: Findings) -> str:
    texts = findings.website.texts | findings.search.texts
    sections = [
        f"## {url}\n{lines[:_FINDING_CHARS]}"
        for url, text in texts.items()
        if (lines := leadership_lines(text))
    ]
    return "\n\n".join(sections[:6])


def _sentence(text: str) -> str:
    return text if text.endswith((".", "!", "?")) else f"{text}."
