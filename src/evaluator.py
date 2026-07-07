"""
Accuracy / quality evaluation system — the core of this project.

WHAT "ACCURATE" MEANS HERE (see README "Measuring accuracy" for the full
argument): exact-match against the historical reply is the wrong bar for a
generative task — two replies can use completely different words and both
be excellent, or share most words and both be wrong. So we score five
independent dimensions instead of one:

  1. groundedness   — does the reply avoid inventing facts? (from the
                       hallucination guardrail; safety-critical, weighted
                       highest)
  2. relevance       — does it actually address what the customer asked?
  3. completeness    — does it cover every sub-question/ask in the email?
  4. actionability   — does the customer know what happens next?
  5. tone            — professional, empathetic, on-brand?

Each is scored 0-5 by an LLM judge (except groundedness, which is reused
from src/hallucination.py — we don't re-derive it here, so there is one
source of truth for "is this grounded"). The five are combined into one
composite score with fixed, documented weights.

We ALSO compute semantic similarity to the actual historical reply
whenever a reference reply is available (offline batch evaluation only —
not available for a brand-new incoming email in the live app, since by
definition no one has replied to it yet). This is reported as a secondary,
diagnostic signal, not blended into the composite score: two replies can
be equally good with low lexical/semantic overlap (e.g. one offers a
refund, the other offers store credit, both valid), so treating similarity
to ONE historical reply as ground truth would punish legitimate variation.
See src/calibration.py for how we checked this whole scheme actually
tracks human judgment rather than just producing a number.
"""
from __future__ import annotations

import json

import numpy as np
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity

from src.config import SETTINGS
from src.embeddings import embed_texts
from src.hallucination import HallucinationReport, evaluate_hallucination_raw
from src.schema import EvaluationResult, RubricScores

# Sub-weights among the four *quality* dimensions (relevance, completeness,
# actionability, tone) — everything except groundedness. These sum to 1.0
# and produce a single "quality_score".
QUALITY_WEIGHTS = {
    "relevance": 0.35,
    "completeness": 0.25,
    "actionability": 0.20,
    "tone": 0.20,
}

# Composite formula: composite = groundedness_score * quality_score
# (multiplicative gate, not a weighted sum).
#
# We deliberately do NOT use a flat weighted sum of all five dimensions.
# Early testing (see reports/calibration_report.json, GOLD-10) showed why:
# a fluent, relevant, clearly-actionable reply that invents a launch date
# still scored ~0.8 under a linear blend, because good scores on the other
# four dimensions "bought back" a bad groundedness score. That is exactly
# backwards for a support tool — a confident fabrication is worse than an
# honest, clumsy answer, not "80% as good". Multiplying by groundedness
# means a fully hallucinated reply (groundedness=0) scores 0 no matter how
# well-written it is, and a partially-grounded reply is capped by its
# groundedness score rather than able to average its way past it.

RUBRIC_SYSTEM_PROMPT = """You are an exacting QA reviewer for a customer support team. You \
score a draft reply against the customer's email on four dimensions, each 0-5 (integers or \
half-points allowed):

- relevance: Does the reply address what the customer actually asked/needed? 0 = ignores it \
entirely, 5 = addresses it precisely.
- completeness: If the email contains multiple questions or asks, does the reply cover all \
of them? 0 = misses most, 5 = covers everything asked.
- actionability: Does the customer clearly know what happens next (or what they should do \
next)? 0 = no clear outcome or next step, 5 = fully clear.
- tone: Is the reply professional, empathetic where appropriate, and appropriately concise \
(not curt, not bloated with filler)? 0 = rude/robotic/inappropriate, 5 = excellent.

Do NOT score factual correctness or hallucination here — that is scored separately. Score \
purely on the four dimensions above.

Respond ONLY with a JSON object of this exact shape:
{
  "relevance": <float 0-5>,
  "completeness": <float 0-5>,
  "actionability": <float 0-5>,
  "tone": <float 0-5>,
  "reasoning": {
    "relevance": "<one short sentence>",
    "completeness": "<one short sentence>",
    "actionability": "<one short sentence>",
    "tone": "<one short sentence>"
  }
}
"""

RUBRIC_USER_TEMPLATE = """CUSTOMER EMAIL:
{incoming_email}

DRAFT REPLY:
{reply_text}

Return the JSON object now.
"""


def _client() -> OpenAI:
    if not SETTINGS.api_key_configured:
        raise RuntimeError(
            "No OpenAI API key configured. Copy .env.example to .env and set OPENAI_API_KEY."
        )
    return OpenAI(api_key=SETTINGS.openai_api_key)


def score_rubric(incoming_email: str, reply_text: str) -> RubricScores:
    client = _client()
    response = client.chat.completions.create(
        model=SETTINGS.judge_model,
        temperature=0.0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": RUBRIC_SYSTEM_PROMPT},
            {"role": "user", "content": RUBRIC_USER_TEMPLATE.format(incoming_email=incoming_email, reply_text=reply_text)},
        ],
    )
    raw = response.choices[0].message.content
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = {"relevance": 2.5, "completeness": 2.5, "actionability": 2.5, "tone": 2.5, "reasoning": {}}

    return RubricScores(
        relevance=float(parsed.get("relevance", 2.5)),
        tone=float(parsed.get("tone", 2.5)),
        completeness=float(parsed.get("completeness", 2.5)),
        actionability=float(parsed.get("actionability", 2.5)),
        groundedness=0.0,  # filled in by caller from the hallucination report
        reasoning=parsed.get("reasoning", {}),
    )


def semantic_similarity(reply_text: str, reference_reply: str) -> float:
    vectors = embed_texts([reply_text, reference_reply], model=SETTINGS.embedding_model)
    sim = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]
    return float(np.clip(sim, 0.0, 1.0))


def _label_for(composite: float, hallucination_verdict: str) -> str:
    # Safety override: a hallucinated reply is never labeled "good" or
    # better, regardless of how well it scores on the other four
    # dimensions — fluent-but-fabricated must visibly fail review.
    if hallucination_verdict == "hallucinated":
        return "poor"
    if composite >= 0.85:
        return "excellent"
    if composite >= 0.70:
        return "good"
    if composite >= 0.50:
        return "needs_review"
    return "poor"


def compute_quality_score(rubric: RubricScores) -> float:
    normalized = {
        "relevance": rubric.relevance / 5.0,
        "completeness": rubric.completeness / 5.0,
        "actionability": rubric.actionability / 5.0,
        "tone": rubric.tone / 5.0,
    }
    quality = sum(QUALITY_WEIGHTS[k] * v for k, v in normalized.items())
    return float(np.clip(quality, 0.0, 1.0))


def compute_composite(rubric: RubricScores, hallucination: HallucinationReport) -> float:
    quality_score = compute_quality_score(rubric)
    composite = hallucination.groundedness_score * quality_score
    return round(float(np.clip(composite, 0.0, 1.0)), 3)


def evaluate_response(
    email_id: str,
    incoming_email: str,
    reply_text: str,
    hallucination: HallucinationReport,
    reference_reply: str | None = None,
) -> EvaluationResult:
    rubric = score_rubric(incoming_email, reply_text)
    rubric.groundedness = hallucination.groundedness_score

    quality_score = compute_quality_score(rubric)
    composite = compute_composite(rubric, hallucination)
    label = _label_for(composite, hallucination.verdict)

    sim = semantic_similarity(reply_text, reference_reply) if reference_reply else None

    return EvaluationResult(
        email_id=email_id,
        semantic_similarity=sim,
        rubric=rubric,
        hallucination=hallucination,
        composite_score=composite,
        label=label,
        breakdown={
            "formula": "composite = groundedness_score x quality_score",
            "quality_weights": QUALITY_WEIGHTS,
            "quality_score": round(quality_score, 3),
            "groundedness_score": round(hallucination.groundedness_score, 3),
            "normalized_scores": {
                "relevance": round(rubric.relevance / 5.0, 3),
                "completeness": round(rubric.completeness / 5.0, 3),
                "actionability": round(rubric.actionability / 5.0, 3),
                "tone": round(rubric.tone / 5.0, 3),
                "groundedness": round(hallucination.groundedness_score, 3),
            },
        },
    )


def evaluate_standalone(email_id: str, incoming_email: str, reply_text: str, source_text: str, reference_reply: str | None = None) -> EvaluationResult:
    """Evaluate a (email, reply) pair that wasn't produced by our own
    generation pipeline (no RetrievalResult available) — used by the
    calibration script and by batch evaluation over the historical
    dataset. `source_text` is whatever grounding material should be
    checked against (e.g. incoming_email + full policy KB).
    """
    hallucination = evaluate_hallucination_raw(reply_text, source_text)
    return evaluate_response(email_id, incoming_email, reply_text, hallucination, reference_reply)
