"""Text normalisation shared by the checks that compare LLM output with source text."""

import re
import unicodedata


def tidy(text: str) -> str:
    """Collapse whitespace and replace the non-breaking hyphens some models emit."""
    return " ".join(text.replace("\u2011", "-").split())


def normalize_text(text: str) -> str:
    """Lowercase words separated by single spaces, without accents or punctuation."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    without_accents = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(re.findall(r"\w+", without_accents))
