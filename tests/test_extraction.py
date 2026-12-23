import pytest

from lead_enricher.confidence import score
from lead_enricher.extraction import (
    ExtractedEmail,
    ExtractedPerson,
    includes_top_leader,
    verified_contacts,
    verified_leaders,
)
from lead_enricher.models import CompanyProfile, ContactPoint, Leader
from lead_enricher.preprocess import Evidence

TEAM = "https://acme.test/team"
EVIDENCE = Evidence(
    emails={"sales@acme.test": TEAM},
    linkedin_profiles={"https://www.linkedin.com/in/wile": TEAM},
    texts={
        TEAM: "### José Coyote\nCEO & Co-Founder (https://www.linkedin.com/in/wile)\n"
        + "Our rockets fly far. " * 30
        + "Solomon Hykes\nDocker Cofounder\nBugs Bunny"
    },
)


def person(name: str, **overrides: object) -> ExtractedPerson:
    fields: dict[str, object] = {
        "title": None,
        "is_founder": False,
        "employer": "Acme",
        "relationship": "founder_or_employee",
        "linkedin_url": None,
    }
    return ExtractedPerson.model_validate({"name": name, **fields, **overrides})


def leaders(*people: ExtractedPerson) -> list[Leader]:
    return verified_leaders(list(people), EVIDENCE, ["Acme Inc", "acme"])


def test_verified_leader_keeps_title_and_listed_profile() -> None:
    [leader] = leaders(
        person("Jose Coyote", title="CEO & Co-Founder", linkedin_url="linkedin.com/in/Wile/")
    )
    assert leader.title == "CEO & Co-Founder"
    assert leader.linkedin_url == "https://www.linkedin.com/in/wile"
    assert leader.source_url == TEAM


@pytest.mark.parametrize(
    "candidate",
    [
        person("Invented Person"),
        person("Bugs"),
        person("Solomon Hykes", employer="Docker"),
        person("Solomon Hykes", relationship="investor"),
        person("Solomon Hykes", employer=""),
    ],
    ids=["not in text", "single name", "other employer", "investor", "no employer"],
)
def test_unsupported_people_are_dropped(candidate: ExtractedPerson) -> None:
    assert leaders(candidate) == []


def test_invented_title_and_url_are_removed_but_person_stays() -> None:
    [leader] = leaders(
        person("Bugs Bunny", title="CEO", linkedin_url="https://linkedin.com/in/bugs-bunny")
    )
    assert leader.title is None, "that title belongs to someone else on the page"
    assert leader.linkedin_url is None


def test_profile_of_another_person_on_the_page_is_not_attached() -> None:
    [leader] = leaders(person("Bugs Bunny", linkedin_url="https://linkedin.com/in/wile"))
    assert leader.linkedin_url is None


@pytest.mark.parametrize(
    ("employer", "kept"),
    [
        ("Acme, Inc.", True),
        ("ACME", True),
        ("Acme Ventures", False),
        ("Acmeville Bank", False),
        ("A", False),
    ],
)
def test_employer_must_be_the_company_itself(employer: str, kept: bool) -> None:
    assert bool(leaders(person("Bugs Bunny", employer=employer))) is kept


def test_neighbours_title_is_not_borrowed() -> None:
    evidence = Evidence(texts={TEAM: "Jane Roe\nDesigner\nJohn Doe\nCEO"})
    people = [person("Jane Roe", title="CEO"), person("John Doe", title="CEO")]
    jane, john = verified_leaders(people, evidence, ["Acme"])
    assert (jane.title, john.title) == (None, "CEO")


def test_search_result_must_connect_the_person_to_the_company() -> None:
    evidence = Evidence(
        texts={"https://a.test": "Pat Lee, CEO of Globex", "https://b.test": "Ana Ruiz, Acme CEO"}
    )
    people = [person("Pat Lee", title="CEO"), person("Ana Ruiz", title="CEO")]
    found = verified_leaders(people, evidence, ["Acme"], "search")
    assert [leader.name for leader in found] == ["Ana Ruiz"]


def test_cites_the_page_that_supports_the_title() -> None:
    evidence = Evidence(texts={"https://a.test": "By Ana Ruiz", "https://b.test": "Ana Ruiz, CTO"})
    [leader] = verified_leaders([person("Ana Ruiz", title="CTO")], evidence, ["Acme"])
    assert leader.source_url == "https://b.test"


def test_co_founders_described_in_prose_keep_the_founder_title() -> None:
    text = (
        "Ana Ruiz, Acme's CEO and co-founder, built a tool. Ana recruited two colleagues, Bo Li "
        "and Cy Oz, to help her create Acme. The three founders still lead the company."
    )
    people = [person("Ana Ruiz", title="CEO and co-founder"), person("Bo Li", is_founder=True)]
    people.append(person("Cy Oz", is_founder=True))
    found = verified_leaders(people, Evidence(texts={TEAM: text}), ["Acme"])
    assert [leader.title for leader in found] == ["CEO and co-founder", "Founder", "Founder"]


def test_agent_is_needed_until_a_founder_or_chief_executive_is_known() -> None:
    def leader(title: str | None) -> Leader:
        return Leader(name="A B", title=title, source="website", source_url=TEAM)

    assert not includes_top_leader([leader("General Counsel"), leader(None)])
    assert includes_top_leader([leader("General Counsel"), leader("Co-Founder & CTO")])


def test_duplicate_people_are_merged() -> None:
    assert len(leaders(person("Bugs Bunny"), person("BUGS BUNNY"))) == 1


def test_contacts_come_from_the_site_not_the_model() -> None:
    contacts = verified_contacts(
        [
            ExtractedEmail(email="Sales@acme.test", purpose="sales"),
            ExtractedEmail(email="made-up@acme.test", purpose="press"),
        ],
        EVIDENCE,
    )
    assert contacts == [ContactPoint(email="sales@acme.test", purpose="sales", source_url=TEAM)]


def test_confidence_reflects_completeness_and_source() -> None:
    empty = CompanyProfile(domain="acme.test", status="failed")
    assert score(empty)[0] == 0.0

    def full(source: str) -> CompanyProfile:
        leader = Leader(
            name="A B",
            title="CEO",
            source=source,
            source_url=TEAM,
            linkedin_url="https://www.linkedin.com/in/ab",
            linkedin_source=source,
        )
        return CompanyProfile(
            domain="acme.test",
            status="success",
            company_overview="x",
            target_audience="y",
            contact_points=[ContactPoint(email="a@acme.test", purpose=None, source_url=TEAM)],
            leadership=[leader] * 3,
        )

    assert score(full("website"))[0] == 1.0
    assert score(full("search"))[0] == pytest.approx(0.88)
