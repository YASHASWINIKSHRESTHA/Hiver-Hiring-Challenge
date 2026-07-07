"""
Central configuration for the Hiver AI Reply Suggestion Engine.

All tunables (model choice, retrieval depth, hallucination thresholds) live
here so the trade-offs described in the README map to one obvious place in
code, instead of being scattered as magic numbers.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
REPORTS_DIR = ROOT_DIR / "reports"
ASSETS_DIR = ROOT_DIR / "assets"

load_dotenv(ROOT_DIR / ".env")


def _get_api_key() -> str | None:
    # Support both spellings: the project's own .env used OPEN_AI_API_KEY,
    # the more common convention is OPENAI_API_KEY. We accept either so the
    # app "just works" regardless of which one is set.
    return os.getenv("OPENAI_API_KEY") or os.getenv("OPEN_AI_API_KEY")


def _get_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _get_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    openai_api_key: str | None
    generation_model: str
    judge_model: str
    embedding_model: str
    generation_temperature: float
    retrieval_top_k: int
    hallucination_max_retries: int
    hallucination_groundedness_threshold: float

    @property
    def api_key_configured(self) -> bool:
        return bool(self.openai_api_key) and not self.openai_api_key.startswith("sk-REPLACE")


SETTINGS = Settings(
    openai_api_key=_get_api_key(),
    generation_model=os.getenv("GENERATION_MODEL", "gpt-4o-mini"),
    judge_model=os.getenv("JUDGE_MODEL", "gpt-4o-mini"),
    embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
    generation_temperature=_get_float("GENERATION_TEMPERATURE", 0.4),
    retrieval_top_k=_get_int("RETRIEVAL_TOP_K", 4),
    hallucination_max_retries=_get_int("HALLUCINATION_MAX_RETRIES", 2),
    hallucination_groundedness_threshold=_get_float("HALLUCINATION_GROUNDEDNESS_THRESHOLD", 0.75),
)

# Brand palette pulled from the Hiver logo, reused by app.py so all custom
# CSS pulls from one source of truth instead of hard-coded hex codes.
BRAND = {
    "bg": "#050505",
    "bg_soft": "#111111",
    "surface": "#161616",
    "border": "#2a2a2a",
    "gold": "#F5C518",
    "gold_soft": "#FFE27A",
    "text": "#F5F5F5",
    "text_muted": "#A0A0A0",
    "success": "#4ADE80",
    "warning": "#F59E0B",
    "danger": "#F87171",
}
