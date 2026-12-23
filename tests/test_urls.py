import pytest

from lead_enricher.models import PageCategory
from lead_enricher.urls import (
    Link,
    canonicalize,
    categorize,
    guess_links,
    normalize_domain,
    pick_next,
    resolve_links,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("postman.com", "postman.com"),
        (" HTTPS://www.Postman.com/about?x=1 ", "postman.com"),
        ("sub.example.co.uk:443", "sub.example.co.uk"),
        ("münchen.de", "xn--mnchen-3ya.de"),
    ],
)
def test_normalize_domain(raw: str, expected: str) -> None:
    assert normalize_domain(raw) == expected


@pytest.mark.parametrize("raw", ["", "localhost", "127.0.0.1", "not a domain", "a..com", "http://"])
def test_normalize_domain_rejects_non_domains(raw: str) -> None:
    with pytest.raises(ValueError, match="not a valid domain"):
        normalize_domain(raw)


@pytest.mark.parametrize(
    ("path", "text", "expected"),
    [
        ("", "", PageCategory.HOME),
        ("/about", "", PageCategory.PEOPLE),
        ("/company/about-postman", "", PageCategory.PEOPLE),
        ("/en/team", "", PageCategory.PEOPLE),
        ("/humans", "Our people", PageCategory.PEOPLE),
        ("/contact-us", "", PageCategory.CONTACT),
        ("/legal/privacy-policy", "", PageCategory.LEGAL),
        ("/blog/about", "", PageCategory.OTHER),
        ("/ja/about", "", PageCategory.OTHER),
        ("/company/careers", "", PageCategory.OTHER),
        ("/customers/team", "", PageCategory.OTHER),
    ],
)
def test_categorize(path: str, text: str, expected: PageCategory) -> None:
    assert categorize(f"https://acme.test{path}", text) is expected


def test_canonicalize_keeps_pagination_but_drops_tracking() -> None:
    assert (
        canonicalize("https://Acme.test/team/?page=2&utm_source=x#top")
        == "https://acme.test/team?page=2"
    )


def test_resolve_links_keeps_unique_same_site_pages() -> None:
    anchors = [
        ("/about", "About", ""),
        ("https://www.acme.test/about#team", "Dup on www", ""),
        ("mailto:a@acme.test", "", ""),
        ("https://other.test/about", "", ""),
        ("/deck.pdf", "", ""),
        ("http://[bad", "", ""),
    ]
    links = resolve_links("https://acme.test/", anchors)
    assert [link.url for link in links] == [
        "https://acme.test/about",
        "https://www.acme.test/about",
    ]


def test_next_page_is_recognised_by_rel_or_label() -> None:
    anchors = [
        ("/a", "", "next"),
        ("/b", "Next →", ""),
        ("/c", "Next.js guide", ""),
        ("/d", "", ""),
    ]
    links = resolve_links("https://acme.test/", anchors)
    assert [link.is_next for link in links] == [True, True, False, False]


def test_pick_next_prefers_people_then_respects_quota() -> None:
    links = [Link("https://a.test/pricing"), Link("https://a.test/team")]
    first = pick_next(links, set(), {})
    assert first and first.url.endswith("/team")
    second = pick_next(links, set(), {PageCategory.PEOPLE: 4})
    assert second and second.url.endswith("/pricing")
    assert pick_next(links, {link.url for link in links}, {}) is None


def test_guesses_only_fill_missing_categories() -> None:
    guesses = guess_links("https://a.test/", [Link("https://a.test/team")])
    assert {categorize(link.url) for link in guesses} == {
        PageCategory.CONTACT,
        PageCategory.PRICING,
    }
