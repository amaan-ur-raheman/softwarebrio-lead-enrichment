"""Turns rendered HTML into compact LLM context, plus verifiable contact evidence.

Emails and LinkedIn links are harvested from the full page first, because they usually sit in
the footer that is then stripped as boilerplate.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from urllib.parse import unquote, urlsplit

from bs4 import BeautifulSoup, Tag
from markdownify import markdownify

from lead_enricher.crawler import FetchedPage
from lead_enricher.models import PageCategory
from lead_enricher.urls import site_host

_BOILERPLATE = (
    "script, style, noscript, template, svg, img, picture, video, iframe, canvas, select, nav, "
    "footer, [role=navigation], [role=contentinfo]"
)
_OVERLAYS = "[role=dialog], [id*=cookie], [class*=cookie]"
_EMAIL = re.compile(r"[a-z0-9][a-z0-9._%+-]*@(?:[a-z0-9-]+\.)+[a-z]{2,24}", re.I)
_PLACEHOLDER_USERS = {"user", "username", "you", "your", "name", "email", "jane", "john", "test"}
_MAX_EMAIL_WORD = 300
_CHARS_PER_TOKEN = 3.5
# Pages in the order the LLM should see them, with the share of the budget each may use.
_BUDGET_SHARES = [
    (PageCategory.PEOPLE, 0.45),
    (PageCategory.CONTACT, 0.3),
    (PageCategory.HOME, 0.7),
    (PageCategory.PRICING, 1.0),
]


@dataclass
class Evidence:
    """Facts read directly from the site's HTML, each mapped to the page it came from."""

    emails: dict[str, str] = field(default_factory=dict)
    linkedin_profiles: dict[str, str] = field(default_factory=dict)
    texts: dict[str, str] = field(default_factory=dict)
    """Full cleaned text per page URL, used to verify what the LLM returns."""


@dataclass
class PreparedContext:
    text: str
    raw_tokens: int
    context_tokens: int


def estimate_tokens(text: str) -> int:
    """Approximate token count. Billing uses the exact counts the API returns."""
    return round(len(text) / _CHARS_PER_TOKEN)


def collect_evidence(pages: Iterable[FetchedPage]) -> Evidence:
    evidence = Evidence()
    for page in pages:
        url = page.record.url
        soup = BeautifulSoup(page.html, "lxml")
        for email in _find_emails(soup, site_host(url)):
            evidence.emails.setdefault(email, url)
        for anchor in soup.select('a[href*="linkedin.com/in/"]'):
            if profile := canonical_linkedin_profile(str(anchor["href"])):
                evidence.linkedin_profiles.setdefault(profile, url)
        evidence.texts[url] = _to_markdown(soup)
    return evidence


def canonical_linkedin_profile(url: str) -> str | None:
    """Return the canonical personal profile URL, or None if `url` is not one."""
    try:
        parts = urlsplit(url if "://" in url else f"https://{url.lstrip('/')}")
        host = parts.hostname or ""
    except ValueError:
        return None
    match = re.match(r"^/in/([^/?#]+)", parts.path)
    if not match or not (host == "linkedin.com" or host.endswith(".linkedin.com")):
        return None
    return f"https://www.linkedin.com/in/{unquote(match[1]).lower()}"


def build_context(
    pages: Iterable[FetchedPage], evidence: Evidence, token_budget: int
) -> PreparedContext:
    """Pack the most useful cleaned text into the token budget, best pages first."""
    pages = list(pages)
    sections: list[str] = []
    seen: set[str] = set()
    remaining = token_budget
    for category, share in _BUDGET_SHARES:
        group = [page for page in pages if page.record.category is category]
        allowance = int(remaining * share)
        for page in group:
            body = _without_repeats(evidence.texts[page.record.url], seen)
            section = _truncate(f"## {category.upper()} PAGE {page.record.url}\n{body}", allowance)
            used = estimate_tokens(section)
            allowance -= used
            remaining -= used
            if section:
                sections.append(section)
                # Recorded after truncation: a line that was cut may still come from another page.
                seen.update(section.splitlines())
    text = "\n\n".join(sections)
    raw = sum(estimate_tokens(page.html) for page in pages)
    return PreparedContext(text, raw_tokens=raw, context_tokens=estimate_tokens(text))


def _find_emails(soup: BeautifulSoup, host: str) -> list[str]:
    linked = [unquote(str(a["href"])[7:].split("?")[0]) for a in soup.select('a[href^="mailto:"]')]
    text = " ".join(s for s in soup.find_all(string=True) if s.parent and s.parent.name != "script")
    found = {email.strip().lower() for email in linked if _EMAIL.fullmatch(email.strip())}
    # Addresses in running text are often code samples, so they must belong to the company.
    # Matching word by word keeps the pattern from backtracking over long unbroken strings.
    words = (word for word in text.split() if "@" in word and len(word) <= _MAX_EMAIL_WORD)
    found |= {e.lower() for word in words for e in _EMAIL.findall(word) if _same_brand(e, host)}
    return sorted(email for email in found if not _is_placeholder(email))


def _same_brand(email: str, host: str) -> bool:
    domain = email.rsplit("@", 1)[1].lower()
    return domain == host or domain.endswith(f".{host}") or host.endswith(f".{domain}")


def _is_placeholder(email: str) -> bool:
    user, domain = email.split("@", 1)
    return user in _PLACEHOLDER_USERS or domain.startswith("example.")


def _to_markdown(soup: BeautifulSoup) -> str:
    """Convert a page to markdown. Modifies `soup`."""
    for node in soup.select(_BOILERPLATE):
        # A match nested in an already removed node has nothing left to remove.
        if not node.decomposed and node.name not in ("html", "body", "main"):
            node.decompose()
    page_length = len(soup.get_text())
    for node in soup.select(_OVERLAYS):
        # Some sites put a "cookie" class on the wrapper around the whole page.
        if not node.decomposed and len(node.get_text()) < page_length / 2:
            node.decompose()
    for node in soup.find_all(["a", "b", "em", "i", "small", "span", "strong", "time"]):
        # CSS often separates a name from a role with no space in the HTML: "Ana RuizCEO".
        if isinstance(node.next_sibling, Tag) and len(node.get_text(strip=True)) > 1:
            node.insert_after(" ")
    for anchor in soup.find_all("a"):
        _simplify_link(anchor)
    markdown: str = markdownify(
        str(soup.body or soup),
        heading_style="ATX",
        bullets="-",
        escape_underscores=False,
        escape_asterisks=False,
    )
    lines = (re.sub(r"[ \t\xa0]+", " ", line).strip() for line in markdown.splitlines())
    return "\n".join(line for line in lines if re.search(r"\w", line))


def _simplify_link(anchor: Tag) -> None:
    """Keep link text; keep the URL only when it is a personal LinkedIn profile."""
    profile = canonical_linkedin_profile(str(anchor.get("href", "")))
    if profile:
        label = anchor.get_text(" ", strip=True) or str(anchor.get("aria-label") or "")
        anchor.replace_with(f" {label} ({profile}) ")
    else:
        anchor.unwrap()


def _without_repeats(text: str, seen: set[str]) -> str:
    """Remove long lines already sent. Short ones stay: "CEO" may follow several names."""
    fresh = {line for line in text.splitlines() if len(line) >= 40} - seen
    kept = []
    for line in text.splitlines():
        if len(line) >= 40:
            if line not in fresh:
                continue
            fresh.discard(line)
        kept.append(line)
    return "\n".join(kept)


def _truncate(text: str, token_budget: int) -> str:
    limit = int(token_budget * _CHARS_PER_TOKEN)
    if len(text) <= limit:
        return text
    return text[:limit].rpartition("\n")[0]
