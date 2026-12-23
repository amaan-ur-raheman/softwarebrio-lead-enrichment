"""Runtime settings, read from the environment or a local .env file."""

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_ignore_empty=True, extra="ignore")

    groq_api_key: SecretStr
    tavily_api_key: SecretStr | None = None

    # Tried in order: each model has its own Groq quota, so the next one still works
    # when the first is exhausted.
    extraction_models: list[str] = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
    navigation_models: list[str] = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]

    # Prompt plus completion must stay under Groq's 8,000 tokens per minute.
    context_token_budget: int = Field(default=4000, ge=500)
    max_completion_tokens: int = Field(default=2500, ge=500)
    llm_timeout_s: float = 60
    max_rate_limit_wait_s: float = 90

    max_pages: int = Field(default=8, ge=1, le=30)
    page_timeout_s: float = 20
    crawl_timeout_s: float = 150
    domain_concurrency: int = Field(default=2, ge=1, le=10)
    # Off by default so a public site cannot redirect the crawler to an internal address.
    allow_private_hosts: bool = False
    max_agent_steps: int = Field(default=5, ge=0, le=10)
    max_linkedin_lookups: int = Field(default=5, ge=0)
