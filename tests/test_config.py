import pytest
from pydantic import ValidationError

from lead_enricher.config import Settings


def test_missing_groq_key_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValidationError, match="groq_api_key"):
        Settings(_env_file=None)


def test_blank_optional_key_means_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "secret-value")
    monkeypatch.setenv("TAVILY_API_KEY", "")
    settings = Settings(_env_file=None)
    assert settings.tavily_api_key is None
    assert "secret-value" not in repr(settings)


def test_default_request_fits_groq_per_minute_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "x")
    settings = Settings(_env_file=None)
    # Leaves 1,000 tokens for instructions and the JSON schema.
    assert settings.context_token_budget + settings.max_completion_tokens <= 7000
