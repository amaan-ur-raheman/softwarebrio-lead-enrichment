import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from lead_enricher import cli
from lead_enricher.models import CompanyProfile, RunReport


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)  # keeps the developer's own .env out of the tests
    monkeypatch.setenv("GROQ_API_KEY", "test")


def invoke(monkeypatch: pytest.MonkeyPatch, status: Any, *args: str) -> int:
    async def fake_run(domains: list[str], settings: Any, on_progress: Any) -> RunReport:
        report = RunReport(
            generated_at=datetime.now(UTC),
            results=[CompanyProfile(domain=domain, status=status) for domain in domains],
            total_tokens=0,
            total_estimated_cost_usd=0,
        )
        on_progress(report)
        return report

    monkeypatch.setattr(cli, "run", fake_run)
    monkeypatch.setattr("sys.argv", ["lead-enricher", *args])
    return cli.main()


def test_writes_report_and_prints_summary(monkeypatch, tmp_path, capsys) -> None:
    code = invoke(monkeypatch, "success", "a.test", "b.test", "-o", "out/result.json")
    assert code == 0
    saved = json.loads((tmp_path / "out/result.json").read_text())
    assert [result["domain"] for result in saved["results"]] == ["a.test", "b.test"]
    assert [path.name for path in (tmp_path / "out").iterdir()] == ["result.json"]
    assert "a.test  success" in capsys.readouterr().out


def test_output_that_is_a_directory_fails_before_spending_anything(monkeypatch, capsys) -> None:
    assert invoke(monkeypatch, "success", "a.test", "-o", ".") == 2
    assert "Cannot write output" in capsys.readouterr().err


def test_exit_code_reports_total_failure(monkeypatch) -> None:
    assert invoke(monkeypatch, "failed", "a.test") == 1


def test_missing_key_explains_how_to_fix_it(monkeypatch, capsys) -> None:
    monkeypatch.delenv("GROQ_API_KEY")
    assert invoke(monkeypatch, "success", "a.test") == 2
    error = capsys.readouterr().err
    assert "GROQ_API_KEY" in error
    assert ".env.example" in error
