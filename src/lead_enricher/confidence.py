"""Data confidence score, computed from verified output rather than the model's opinion."""

from lead_enricher.models import CompanyProfile

_WEIGHTS = {
    "overview": 0.25,
    "target_audience": 0.15,
    "contacts": 0.20,
    "leadership": 0.25,
    "linkedin": 0.15,
}
# People and profiles found through search are less certain than the company's own site.
_SEARCH_DISCOUNT = 0.7
_FULL_LEADERSHIP = 3


def score(profile: CompanyProfile) -> tuple[float, dict[str, float]]:
    """Return the overall score and each part's completeness, all between 0 and 1."""

    def trust(source: str | None) -> float:
        return {"website": 1.0, "search": _SEARCH_DISCOUNT}.get(source or "", 0.0)

    leaders = profile.leadership
    parts = {
        "overview": 1.0 if profile.company_overview else 0.0,
        "target_audience": 1.0 if profile.target_audience else 0.0,
        "contacts": 1.0 if profile.contact_points else 0.5 if profile.contact_page_url else 0.0,
        "leadership": min(
            1.0,
            sum(trust(p.source) * (1.0 if p.title else 0.5) for p in leaders) / _FULL_LEADERSHIP,
        ),
        "linkedin": (
            sum(trust(p.linkedin_source) for p in leaders) / len(leaders) if leaders else 0.0
        ),
    }
    total = sum(_WEIGHTS[name] * value for name, value in parts.items())
    return round(total, 2), {name: round(value, 2) for name, value in parts.items()}
