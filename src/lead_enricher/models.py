"""Public output schema. The narrower schemas sent to the LLM live in `extraction.py`."""

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class PageStatus(StrEnum):
    OK = "ok"
    NOT_FOUND = "not_found"
    BLOCKED = "blocked"
    TIMEOUT = "timeout"
    ROBOTS_DISALLOWED = "robots_disallowed"
    ERROR = "error"


class PageCategory(StrEnum):
    HOME = "home"
    PEOPLE = "people"
    CONTACT = "contact"
    PRICING = "pricing"
    LEGAL = "legal"
    OTHER = "other"


Source = Literal["website", "search"]


class ContactPoint(BaseModel):
    email: str
    purpose: str | None = Field(description="What the address is for, e.g. sales or support")
    source_url: str


class Leader(BaseModel):
    name: str
    title: str | None
    linkedin_url: str | None = None
    source: Source = Field(description="Where the person was found")
    source_url: str
    linkedin_source: Source | None = None


class PageRecord(BaseModel):
    url: str
    category: PageCategory
    status: PageStatus
    http_status: int | None = None
    detail: str | None = None


class ModelUsage(BaseModel):
    model: str
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0


class Usage(BaseModel):
    llm: list[ModelUsage] = []
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    search_calls: int = 0
    raw_html_tokens_estimate: int = 0
    llm_context_tokens_estimate: int = 0


class CompanyProfile(BaseModel):
    domain: str
    status: Literal["success", "partial", "failed"]
    company_name: str | None = None
    company_overview: str | None = None
    target_audience: str | None = None
    contact_points: list[ContactPoint] = []
    contact_page_url: str | None = None
    leadership: list[Leader] = []
    data_confidence_score: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence_breakdown: dict[str, float] = {}
    pages: list[PageRecord] = []
    usage: Usage = Usage()
    warnings: list[str] = []
    duration_seconds: float = 0.0


class RunReport(BaseModel):
    generated_at: datetime
    results: list[CompanyProfile]
    total_tokens: int
    total_estimated_cost_usd: float
