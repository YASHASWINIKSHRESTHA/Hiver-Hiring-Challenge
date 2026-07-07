"""
Hallucination guardrail system.

This is the answer to "how do we make sure the suggested reply doesn't
invent things". We deliberately use TWO independent checks instead of one,
because either one alone has a known failure mode:

  A. Deterministic entity-grounding check (regex, no LLM involved).
     Extracts hard facts from the generated reply — dollar amounts, day/hour
     counts, order/ticket IDs, dates, percentages — and verifies each one
     appears in the source material (the incoming email + the retrieved
     past tickets + the retrieved policy facts). This check CANNOT itself
     hallucinate (it's pure string matching), so it's a reliable floor.
     Its blind spot: it only catches *entities*, not fabricated qualitative
     claims ("we'll definitely fix this today") or invented processes.

  B. LLM-as-judge groundedness check. A second model call is shown the
     same source material and the generated reply and asked to identify
     any claim not supported by that material. This catches qualitative /
     process hallucinations the regex check can't. Its blind spot: it's an
     LLM checking an LLM, so it can itself be wrong — which is exactly why
     we don't rely on it alone, and why src/calibration.py separately
     validates it against hand-labeled examples.

The two scores are combined into one groundedness score. If it falls below
HALLUCINATION_GROUNDEDNESS_THRESHOLD, `generate_with_guardrail` automatically
regenerates the reply with the specific flagged issues fed back into the
prompt as hard constraints (a self-correction loop), up to
HALLUCINATION_MAX_RETRIES times. If it still fails, the reply is returned
but flagged `needs_human_review=True` — it is never silently shipped as if
it were safe.
"""
from __future__ import annotations

import json
import re

from openai import OpenAI

from src.config import SETTINGS
from src.generator import build_prompt, call_chat
from src.retrieval import RetrievalIndex, get_index
from src.schema import GenerationResult, HallucinationReport

# --- A. Deterministic entity extraction -------------------------------------------------

ENTITY_PATTERNS = {
    "money": re.compile(r"\$\s?\d+(?:\.\d{2})?"),
    "percent": re.compile(r"\b\d{1,3}\s?%"),
    "day_count": re.compile(r"\b\d{1,3}[- ](?:business )?days?\b", re.IGNORECASE),
    "hour_count": re.compile(r"\b\d{1,3}[- ]?(?:business )?hours?\b", re.IGNORECASE),
    "order_id": re.compile(r"#HV-\d{4,6}"),
    "ticket_id": re.compile(r"\bTCK-\d{3,6}\b"),
    "tracking_number": re.compile(r"\b1Z[0-9A-Z]{16}\b"),
    "error_code": re.compile(r"\bERR_[A-Z]+_\d{3}\b"),
    "date": re.compile(
        r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)"
        r"\s+\d{1,2}(?:st|nd|rd|th)?\b",
        re.IGNORECASE,
    ),
}


def extract_entities(text: str) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for label, pattern in ENTITY_PATTERNS.items():
        matches = pattern.findall(text)
        if matches:
            found[label] = sorted(set(m.strip() for m in matches))
    return found


def _normalize(s: str) -> str:
    # Hyphens vs spaces ("30-day" vs "30 days") and singular/plural units
    # are the same fact stated two ways, not a mismatch — normalize both
    # away before substring comparison so the entity check doesn't produce
    # false positives on cosmetic phrasing differences.
    s = re.sub(r"-", " ", s.strip().lower())
    s = re.sub(r"\b(days?|hours?)\b", lambda m: m.group(1).rstrip("s"), s)
    return re.sub(r"\s+", " ", s)


def check_entity_grounding(reply_text: str, source_text: str) -> tuple[float | None, list[str]]:
    """Returns (grounded_ratio 0..1 or None, list of unsupported entity strings).

    None means "no checkable entities were found in the reply" — this is
    deliberately NOT the same as a perfect 1.0 score. A reply with zero
    regex-matchable entities gives this check nothing to verify (e.g. a
    hallucinated *date-by-weekday* claim like "next Tuesday" or a made-up
    UI location like "Settings > Appearance" — neither matches our entity
    patterns), so treating "nothing to check" as "fully grounded" would
    let exactly those qualitative fabrications silently pass this half of
    the check. The caller falls back to the LLM judge alone in that case
    instead of blending in a vacuous 1.0.
    """
    reply_entities = extract_entities(reply_text)
    normalized_source = _normalize(source_text)

    all_entities: list[str] = [e for group in reply_entities.values() for e in group]
    if not all_entities:
        return None, []

    unsupported = [e for e in all_entities if _normalize(e) not in normalized_source]
    grounded_ratio = 1.0 - (len(unsupported) / len(all_entities))
    return grounded_ratio, unsupported


# --- B. LLM-as-judge groundedness check --------------------------------------------------

JUDGE_SYSTEM_PROMPT = """You are a strict fact-checking auditor for a customer support team. \
You are given SOURCE MATERIAL (the customer's email, similar past tickets, and policy facts) \
and a DRAFT REPLY written by an AI assistant. Your only job is to find claims in the DRAFT \
REPLY that are NOT supported by the SOURCE MATERIAL — e.g. invented dates, amounts, promises, \
processes, or policy terms that don't appear anywhere in the source.

Do not penalize the reply for tone, style, grammar, or brevity — only for unsupported factual \
claims or promises. General courtesy phrases ("happy to help", "let me know if you have \
questions") are never unsupported claims. Do NOT flag the agent confirming they performed the \
exact action the customer explicitly asked for (e.g. "I've cancelled your plan" when the \
customer asked to cancel, or "I've processed your refund" when policy permits the refund) — \
that is the agent describing their own action, not an unverifiable factual claim. ONLY flag it \
if the confirmation includes a specific unverifiable detail (an amount, date, ID, or promised \
outcome) that is not itself grounded in the source material.

Respond ONLY with a JSON object of this exact shape:
{
  "groundedness_score": <float 0.0-1.0, 1.0 = fully grounded, 0.0 = entirely fabricated>,
  "unsupported_claims": [<short quotes or paraphrases of specific unsupported claims, empty list if none>],
  "verdict": "<one of: grounded, risky, hallucinated>",
  "reasoning": "<one or two sentences explaining the score>"
}
"""

JUDGE_USER_TEMPLATE = """SOURCE MATERIAL:
{source_text}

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


def check_llm_groundedness(reply_text: str, source_text: str) -> dict:
    client = _client()
    response = client.chat.completions.create(
        model=SETTINGS.judge_model,
        temperature=0.0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": JUDGE_USER_TEMPLATE.format(source_text=source_text, reply_text=reply_text)},
        ],
    )
    raw = response.choices[0].message.content
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        # Fail closed: if the judge itself returns malformed output, treat
        # it as maximally uncertain rather than silently passing.
        parsed = {
            "groundedness_score": 0.5,
            "unsupported_claims": ["<judge output could not be parsed>"],
            "verdict": "risky",
            "reasoning": "The groundedness judge returned unparseable output; defaulting to a cautious mid-score.",
        }
    return parsed


# --- Combine A + B ------------------------------------------------------------------------

ENTITY_WEIGHT = 0.5
JUDGE_WEIGHT = 0.5


def build_source_text(generation: GenerationResult, incoming_email: str) -> str:
    parts = [incoming_email]
    for record, _ in generation.retrieval.email_matches:
        parts.append(record.sent_reply)
        parts.append(record.incoming_email)
    for policy, _ in generation.retrieval.policy_matches:
        parts.append(f"[{policy.id}] {policy.statement}")
    return "\n".join(parts)


def evaluate_hallucination_raw(reply_text: str, source_text: str) -> HallucinationReport:
    """Core check, decoupled from GenerationResult so it can also be used
    to score arbitrary (email, candidate_reply, source_text) triples — e.g.
    the hand-labeled calibration set in src/calibration.py, which has no
    RetrievalResult of its own.
    """
    entity_ratio, unsupported_entities = check_entity_grounding(reply_text, source_text)
    judge = check_llm_groundedness(reply_text, source_text)
    judge_score = float(judge.get("groundedness_score", 0.5))
    judge_verdict = judge.get("verdict", "risky")

    # If the regex check found nothing to verify, don't let a vacuous 1.0
    # dilute the judge's score (see check_entity_grounding docstring) —
    # fall back to the judge alone. Otherwise blend the two independent
    # signals equally.
    if entity_ratio is None:
        combined = judge_score
    else:
        combined = ENTITY_WEIGHT * entity_ratio + JUDGE_WEIGHT * judge_score

    threshold = SETTINGS.hallucination_groundedness_threshold

    # Verdict is primarily the judge's own categorical call (it reasons
    # over full claims, not just regex-matchable entities) with the
    # deterministic entity check acting as a veto: if entities were found
    # unsupported, we never report "grounded" even if the judge missed it.
    if unsupported_entities:
        verdict = "hallucinated" if judge_score < 0.6 else "risky"
    else:
        verdict = judge_verdict if judge_verdict in {"grounded", "risky", "hallucinated"} else "risky"

    passed = verdict == "grounded" and combined >= threshold

    return HallucinationReport(
        groundedness_score=round(combined, 3),
        unsupported_entities=unsupported_entities,
        unsupported_claims=judge.get("unsupported_claims", []),
        verdict=verdict,
        judge_reasoning=judge.get("reasoning", ""),
        passed=passed,
    )


def evaluate_hallucination(generation: GenerationResult, incoming_email: str) -> HallucinationReport:
    """Convenience wrapper for the live generation pipeline: builds the
    source text from the GenerationResult's own retrieval context.
    """
    source_text = build_source_text(generation, incoming_email)
    return evaluate_hallucination_raw(generation.reply_text, source_text)


# --- Self-correction loop ------------------------------------------------------------------


def _build_retry_constraints(report: HallucinationReport) -> str:
    lines = [
        "IMPORTANT — your previous draft failed a fact-checking review. You MUST fix the "
        "following before responding again:",
    ]
    if report.unsupported_entities:
        joined = ", ".join(report.unsupported_entities)
        lines.append(
            f"- These specific values are NOT supported by the source material and must be "
            f"removed or replaced with non-specific language: {joined}."
        )
    if report.unsupported_claims:
        for claim in report.unsupported_claims:
            lines.append(f"- This claim is not supported and must be removed or softened: \"{claim}\".")
    lines.append(
        "Only state facts and numbers that literally appear in the CUSTOMER EMAIL, the "
        "SIMILAR PAST TICKETS, or the RELEVANT POLICY FACTS given to you below."
    )
    return "\n".join(lines) + "\n\n"


def generate_with_guardrail(
    incoming_email: str,
    agent_name: str = "Aditi",
    index: RetrievalIndex | None = None,
    max_retries: int | None = None,
    exclude_ids: set[str] | None = None,
) -> tuple[GenerationResult, HallucinationReport, bool]:
    """Full guarded generation pipeline: generate -> check -> (retry on
    failure, up to max_retries) -> return.

    Returns (generation, hallucination_report, needs_human_review). The
    third value is True only if every attempt (including retries) still
    failed the groundedness threshold — callers (e.g. the Streamlit UI)
    must surface this prominently rather than presenting the reply as safe.

    exclude_ids: forwarded to RetrievalIndex.retrieve — required for
    honest leave-one-out batch evaluation (see scripts/evaluate_all.py).
    """
    index = index or get_index()
    max_retries = SETTINGS.hallucination_max_retries if max_retries is None else max_retries

    extra_constraints = ""
    generation: GenerationResult | None = None
    report: HallucinationReport | None = None

    for attempt in range(1, max_retries + 2):  # first attempt + up to max_retries
        retrieval = index.retrieve(incoming_email, exclude_ids=exclude_ids)
        system, user = build_prompt(incoming_email, agent_name, retrieval, extra_constraints)
        raw_output = call_chat(system, user, SETTINGS.generation_temperature)
        citations = [p.id for p, _ in retrieval.policy_matches if p.id in raw_output]

        generation = GenerationResult(
            reply_text=raw_output,
            citations=citations,
            retrieval=retrieval,
            attempts=attempt,
            prompt_used=user,
            raw_model_output=raw_output,
        )
        report = evaluate_hallucination(generation, incoming_email)

        if report.passed:
            return generation, report, False

        extra_constraints = _build_retry_constraints(report)

    # Exhausted retries — surface honestly instead of pretending it's fine.
    return generation, report, True
