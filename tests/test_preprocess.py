import time

import pytest

from lead_enricher.crawler import FetchedPage
from lead_enricher.models import PageCategory, PageRecord, PageStatus
from lead_enricher.preprocess import (
    build_context,
    canonical_linkedin_profile,
    collect_evidence,
    estimate_tokens,
)

HOME = "https://acme.test/"


def make_page(html: str, url: str = HOME, category: PageCategory = PageCategory.HOME):
    return FetchedPage(PageRecord(url=url, category=category, status=PageStatus.OK), html=html)


def test_boilerplate_is_stripped_but_footer_contacts_survive_as_evidence() -> None:
    page = make_page("""<body><nav>Products Docs</nav><script>var secret = 1</script>
        <style>.a{}</style><svg><text>icon</text></svg><main><h1>Rockets</h1>
        <p>For <a href="/x">hobbyists</a>.</p></main>
        <footer>Imprint <a href="mailto:Sales@Acme.test?subject=Hi">Mail</a></footer></body>""")
    evidence = collect_evidence([page])
    assert evidence.texts[HOME] == "# Rockets\nFor hobbyists."
    assert evidence.emails == {"sales@acme.test": HOME}


def test_only_real_company_emails_are_kept() -> None:
    page = make_page("""<p>Write to help@acme.test. or eu@mail.acme.test</p>
        <code>user@acme.test jane@customer.test you@example.com logo@2x.png</code>
        <a href="mailto:press@agency.test">Press</a><a href="mailto:">Share</a>""")
    assert set(collect_evidence([page]).emails) == {
        "help@acme.test",
        "eu@mail.acme.test",
        "press@agency.test",
    }


def test_linkedin_profile_link_is_kept_next_to_the_name() -> None:
    page = make_page("""<div><h3>Wile Coyote</h3><p>CEO</p>
        <a href="https://uk.linkedin.com/in/Wile-C/?trk=x" aria-label="LinkedIn"><svg></svg></a>
        </div><a href="https://www.linkedin.com/company/acme">Follow</a>""")
    evidence = collect_evidence([page])
    assert set(evidence.linkedin_profiles) == {"https://www.linkedin.com/in/wile-c"}
    assert "Wile Coyote\nCEO\nLinkedIn (https://www.linkedin.com/in/wile-c)" in (
        evidence.texts[HOME].replace("### ", "")
    )


@pytest.mark.parametrize(
    "url",
    [
        "https://linkedin.com/company/acme",
        "https://evil.test/in/wile",
        "https://linkedin.com.evil.test/in/wile",
        "",
    ],
)
def test_non_profile_urls_are_rejected(url: str) -> None:
    assert canonical_linkedin_profile(url) is None


def test_context_respects_budget_and_puts_people_first() -> None:
    home = make_page("<p>" + "</p><p>".join(f"Home fact number {i}" for i in range(2000)) + "</p>")
    team = make_page("<p>Wile Coyote, CEO</p>", f"{HOME}team", PageCategory.PEOPLE)
    legal = make_page("<p>Lengthy legal text</p>", f"{HOME}privacy", PageCategory.LEGAL)
    pages = [home, legal, team]
    context = build_context(pages, collect_evidence(pages), 1000)
    assert context.text.index("Wile Coyote") < context.text.index("Home fact")
    assert "Lengthy legal" not in context.text
    assert estimate_tokens(context.text) <= 1000 < context.raw_tokens


def test_repeated_blocks_are_sent_once_but_repeated_titles_stay() -> None:
    banner = "Join thousands of teams who already launch rockets with us"
    one = make_page(f"<p>{banner}</p><p>Wile</p><p>CTO</p>", f"{HOME}a", PageCategory.PEOPLE)
    two = make_page(f"<p>{banner}</p><p>Bugs</p><p>CTO</p>", f"{HOME}b", PageCategory.PEOPLE)
    text = build_context([one, two], collect_evidence([one, two]), 1000).text
    assert text.count(banner) == 1
    assert text.count("CTO") == 2


def test_malformed_links_are_ignored() -> None:
    page = make_page("""<a href="mailto:hello@acme.test">x</a><a href="http://[your-ip]/">y</a>""")
    assert set(collect_evidence([page]).emails) == {"hello@acme.test"}


@pytest.mark.parametrize(
    "wrapper", ['<form id="aspnetForm">{}</form>', '<div class="has-cookie-banner">{}</div>']
)
def test_wrappers_around_the_whole_page_are_not_boilerplate(wrapper: str) -> None:
    page = make_page(wrapper.format("<p>Wile Coyote, CEO</p>"))
    assert collect_evidence([page]).texts[HOME] == "Wile Coyote, CEO"


def test_small_cookie_banner_is_removed() -> None:
    page = make_page("<p>We build rockets.</p><div id='cookie-bar'>Accept</div>")
    assert collect_evidence([page]).texts[HOME] == "We build rockets."


def test_long_unbroken_text_is_scanned_quickly() -> None:
    started = time.perf_counter()
    collect_evidence([make_page(f"<p>{'a' * 200_000} hi@acme.test</p>")])
    assert time.perf_counter() - started < 2


def test_line_cut_from_one_page_can_still_come_from_another() -> None:
    founder = "Wile Coyote is the founder and chief executive of Acme"
    filler = "".join(f"<p>Company history paragraph number {i}</p>" for i in range(300))
    team = make_page(f"{filler}<p>{founder}</p>", f"{HOME}about", PageCategory.PEOPLE)
    home = make_page(f"<p>{founder}</p>")
    assert founder in build_context([team, home], collect_evidence([team, home]), 1000).text


def test_underscore_in_profile_url_is_not_escaped() -> None:
    page = make_page('<a href="https://linkedin.com/in/jane_roe">Jane Roe</a>')
    assert "linkedin.com/in/jane_roe)" in collect_evidence([page]).texts[HOME]


def test_adjacent_elements_are_not_glued_together() -> None:
    page = make_page(
        "<div><span>Ana Ruiz</span><span>CEO</span></div><p><b>A</b>cme <i>Inc</i>.</p>"
    )
    text = collect_evidence([page]).texts[HOME]
    assert "Ana Ruiz CEO" in text
    assert "**A**cme *Inc*." in text
