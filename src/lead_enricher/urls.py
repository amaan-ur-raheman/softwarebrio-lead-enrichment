"""URL normalisation and ranking of the links worth crawling."""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

from lead_enricher.models import PageCategory

_DOMAIN = re.compile(r"^(?=.{4,253}$)([a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z][a-z0-9-]{1,62}$")
_TRACKING = re.compile(r"^(utm_.+|ref|gclid|fbclid|ctx|source|hs.+)$", re.I)
_ASSET = re.compile(
    r"\.(pdf|png|jpe?g|svg|gif|webp|zip|mp4|ico|css|js|xml|json|txt|dmg|exe)$", re.I
)
_NEXT = re.compile(r"^(next( page)?|older|load more|view more)\W*$", re.I)

_SLUGS: dict[PageCategory, re.Pattern[str]] = {
    PageCategory.PEOPLE: re.compile(
        r"^(about(-.+)?|(our-|the-|meet-the-)?(team|company|story|people|leadership|founders)"
        r"|leadership-team|management(-team)?|executive-team|who-we-are)$"
    ),
    PageCategory.CONTACT: re.compile(r"^(contact(-.+)?|get-in-touch|talk-to-us)$"),
    PageCategory.PRICING: re.compile(r"^(pricing|plans)$"),
    PageCategory.LEGAL: re.compile(r"^(privacy(-policy)?|terms(-.+)?|legal|imprint|impressum)$"),
}
# Sections that may hold a matching page one level down, e.g. /company/about or /legal/privacy.
_PARENTS = {"company", "about", "about-us", "legal", "corporate", "en", "en-us"}

_BASE_SCORE = {
    PageCategory.PEOPLE: 100,
    PageCategory.CONTACT: 80,
    PageCategory.PRICING: 60,
    PageCategory.LEGAL: 40,
}
_QUOTA = {
    PageCategory.PEOPLE: 4,
    PageCategory.CONTACT: 2,
    PageCategory.PRICING: 1,
    PageCategory.LEGAL: 2,
}
_GUESSES = {
    PageCategory.PEOPLE: ["/about", "/company", "/team", "/about-us"],
    PageCategory.CONTACT: ["/contact", "/contact-us"],
    PageCategory.PRICING: ["/pricing"],
}


@dataclass(frozen=True)
class Link:
    url: str
    text: str = ""
    is_next: bool = False
    """True for a link to the following page of a paginated list."""


def normalize_domain(raw: str) -> str:
    """Return a bare lowercase domain, or raise ValueError if `raw` is not one."""
    value = raw.strip().lower()
    host = urlsplit(value if "://" in value else f"//{value}").hostname or ""
    try:
        host = host.encode("idna").decode("ascii")
    except UnicodeError as exc:
        raise ValueError(f"{raw!r} is not a valid domain") from exc
    host = host.removeprefix("www.").rstrip(".")
    if not _DOMAIN.match(host):
        raise ValueError(f"{raw!r} is not a valid domain")
    return host


def site_host(url: str) -> str:
    """Host without "www.", or an empty string when the URL is malformed."""
    try:
        return (urlsplit(url).hostname or "").removeprefix("www.")
    except ValueError:
        return ""


def canonicalize(url: str) -> str:
    """Drop the parts of a URL that do not change the page, so duplicates compare equal."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return url
    query = urlencode([(k, v) for k, v in parse_qsl(parts.query) if not _TRACKING.match(k)])
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, query, ""))


def resolve_links(base_url: str, anchors: Iterable[tuple[str, str, str]]) -> list[Link]:
    """Turn raw (href, text, rel) anchors into unique same-host page links."""
    links: dict[str, Link] = {}
    for href, text, rel in anchors:
        try:
            url = canonicalize(urljoin(base_url, href.strip()))
            parts = urlsplit(url)
        except ValueError:
            continue
        if parts.scheme not in ("http", "https") or _ASSET.search(parts.path):
            continue
        if site_host(url) == site_host(base_url):
            label = " ".join(text.split())[:80]
            is_next = "next" in rel.split() or bool(_NEXT.match(label))
            links.setdefault(url, Link(url, label, is_next))
    return list(links.values())


def categorize(url: str, text: str = "") -> PageCategory:
    segments = [s for s in urlsplit(url).path.lower().split("/") if s]
    if not segments:
        return PageCategory.HOME
    if len(segments) <= 3 and all(s in _PARENTS for s in segments[:-1]):
        for candidate in (segments[-1], "-".join(text.lower().split())):
            for category, pattern in _SLUGS.items():
                if pattern.match(candidate):
                    return category
    return PageCategory.OTHER


def pick_next(
    links: Iterable[Link], visited: set[str], counts: dict[PageCategory, int]
) -> Link | None:
    """Return the most useful unvisited link whose category still has room."""

    def score(link: Link) -> int:
        base = _BASE_SCORE.get(categorize(link.url, link.text), 0)
        return base - 5 * link.url.count("/") + (25 if link.is_next else 0)

    eligible = [
        link
        for link in links
        if link.url not in visited
        and counts.get(category := categorize(link.url, link.text), 0) < _QUOTA.get(category, 0)
    ]
    return max(eligible, key=score, default=None)


def guess_links(base_url: str, links: Iterable[Link]) -> list[Link]:
    """Conventional paths, only for the categories the site itself did not link to."""
    found = {categorize(link.url, link.text) for link in links}
    return [
        Link(canonicalize(urljoin(base_url, path)))
        for category, paths in _GUESSES.items()
        if category not in found
        for path in paths
    ]
