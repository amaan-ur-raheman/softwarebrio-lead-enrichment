import pytest

from lead_enricher.confidence import score
from lead_enricher.extraction import (
    ExtractedEmail,
    ExtractedPerson,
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
    [("Acme, Inc.", True), ("ACME", True), ("Acmeville Bank", False), ("A", False)],
)
def test_employer_is_compared_by_whole_words(employer: str, kept: bool) -> None:
    assert bool(leaders(person("Bugs Bunny", employer=employer))) is kept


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
