"""Typed data structures shared across the retrieval, generation, and
evaluation modules. Keeping these as dataclasses (instead of passing raw
dicts around) means a typo in a field name fails fast instead of silently
producing a KeyError three modules downstream.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class EmailRecord:
    """One historical (incoming email -> sent reply) pair from the dataset."""

    id: str
    category: str
    subject: str
    incoming_email: str
    sent_reply: str
    customer_name: str
    agent_name: str
    sentiment: str
    tags: list[str] = field(default_factory=list)

    def as_context_block(self) -> str:
        return (
            f"--- Past ticket ({self.category}) ---\n"
            f"Customer email:\n{self.incoming_email}\n\n"
            f"Agent's reply that was actually sent:\n{self.sent_reply}\n"
        )


@dataclass
class PolicyFact:
    """A single grounded company-policy statement used to keep the model
    from inventing SLAs, refund windows, pricing, etc.
    """

    id: str
    topic: str
    statement: str

    def as_context_block(self) -> str:
        return f"--- Policy fact [{self.id}] ({self.topic}) ---\n{self.statement}\n"


@dataclass
class RetrievalResult:
    email_matches: list[tuple[EmailRecord, float]]
    policy_matches: list[tuple[PolicyFact, float]]


@dataclass
class GenerationResult:
    reply_text: str
    citations: list[str]
    retrieval: RetrievalResult
    attempts: int
    prompt_used: str
    raw_model_output: str


@dataclass
class HallucinationReport:
    groundedness_score: float  # 0..1, higher = more grounded / less hallucinated
    unsupported_entities: list[str]
    unsupported_claims: list[str]
    verdict: str  # "grounded" | "risky" | "hallucinated"
    judge_reasoning: str
    passed: bool


@dataclass
class RubricScores:
    relevance: float
    tone: float
    completeness: float
    actionability: float
    groundedness: float
    reasoning: dict[str, str] = field(default_factory=dict)


@dataclass
class EvaluationResult:
    email_id: str
    semantic_similarity: float | None
    rubric: RubricScores
    hallucination: HallucinationReport
    composite_score: float
    label: str  # "excellent" | "good" | "needs_review" | "poor"
    breakdown: dict[str, Any] = field(default_factory=dict)
