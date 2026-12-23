"""Command line entry point."""

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

from pydantic import ValidationError

from lead_enricher.config import Settings
from lead_enricher.models import RunReport
from lead_enricher.pipeline import run


def main() -> int:
    args = _parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        settings = Settings()
    except ValidationError as exc:
        for error in exc.errors():
            name = str(error["loc"][0]).upper()
            print(f"Configuration error: {name}: {error['msg']}", file=sys.stderr)
        print("Copy .env.example to .env and fill it in.", file=sys.stderr)
        return 2

    output: Path = args.output
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.is_dir():
            raise IsADirectoryError(f"{output} is a directory")
    except OSError as exc:
        print(f"Cannot write output: {exc}", file=sys.stderr)
        return 2
    # Saved after every domain, so an interrupted run keeps its finished results.
    try:
        report = asyncio.run(run(args.domains, settings, lambda r: _save(r, output)))
    except KeyboardInterrupt:
        print(f"\nInterrupted. Finished results are in {output}", file=sys.stderr)
        return 130
    print(_summary(report))
    try:
        _save(report, output)
    except OSError as exc:
        print(f"\nCannot write output: {exc}", file=sys.stderr)
        return 1
    print(f"\nWrote {output}")
    return 0 if any(result.status != "failed" for result in report.results) else 1


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="lead-enricher",
        description="Turn company domains into structured, source-checked company profiles.",
    )
    parser.add_argument("domains", nargs="+", metavar="DOMAIN", help="e.g. postman.com vapi.ai")
    parser.add_argument("-o", "--output", type=Path, default=Path("output.json"))
    parser.add_argument("-v", "--verbose", action="store_true", help="log every step")
    return parser.parse_args()


def _save(report: RunReport, path: Path) -> None:
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _summary(report: RunReport) -> str:
    rows = [("DOMAIN", "STATUS", "SCORE", "EMAILS", "LEADERS", "TOKENS", "COST (EST.)", "TIME")]
    rows += [
        (
            result.domain,
            result.status,
            f"{result.data_confidence_score:.2f}",
            str(len(result.contact_points)),
            str(len(result.leadership)),
            f"{result.usage.total_tokens:,}",
            f"${result.usage.estimated_cost_usd:.4f}",
            f"{result.duration_seconds:.0f}s",
        )
        for result in report.results
    ]
    widths = [max(len(row[column]) for row in rows) for column in range(len(rows[0]))]
    lines = [
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        for row in rows
    ]
    total = f"Total: {report.total_tokens:,} tokens, ${report.total_estimated_cost_usd:.4f}"
    return "\n".join([*lines, "", total])


if __name__ == "__main__":
    sys.exit(main())
