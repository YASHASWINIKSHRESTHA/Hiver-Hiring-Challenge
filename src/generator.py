"""
Gen-AI suggested-reply generator.

Approach: retrieval-augmented few-shot prompting (RAG), not fine-tuning.
See README "Generation approach & trade-offs" for the full justification;
short version:
  - The corpus changes constantly in a real helpdesk (new tickets every
    day) — RAG lets new tickets influence suggestions immediately with no
    retraining, whereas a fine-tune would go stale and need re-runs.
  - RAG keeps every fact the model uses inspectable and citable (which
    past ticket / policy fact it came from), which is exactly what the
    hallucination checker in src/hallucination.py needs to verify claims
    against. A fine-tuned model bakes facts into opaque weights with no
    such trace.
  - Trade-off we accept: prompt-time cost/latency (bigger prompt with
    few-shot examples than a bare fine-tuned call) and quality that is
    bounded by retrieval quality — a bad retrieval means a bad few-shot
    example. We mitigate the latter with the policy-fact corpus as a
    factual backstop independent of retrieval quality on the email corpus.
"""
from __future__ import annotations

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_random_exponential

from src.config import SETTINGS
from src.retrieval import RetrievalIndex, get_index
from src.schema import GenerationResult, RetrievalResult

SYSTEM_PROMPT = """You are a senior customer support agent drafting a reply on behalf of \
Hiver Support. You write warm, concise, professional replies that resolve the customer's \
issue and never overpromise.

GROUNDING RULES (critical — follow exactly):
1. You may only state facts that appear in the CUSTOMER EMAIL below, or in the SIMILAR \
PAST TICKETS / POLICY FACTS provided as context. Do not invent order numbers, tracking \
numbers, dates, refund amounts, ship dates, discounts, or policy terms that are not \
explicitly given to you.
2. If the customer's request requires a fact you were not given (e.g. an exact order \
status you don't have), say what you WILL do (e.g. "I'm checking on this now") instead of \
inventing the answer.
3. Any time your reply states a specific policy number (a refund window in days, an SLA \
time, a plan limit, a rate limit, a trial length, etc.), you MUST cite the exact bracket \
tag it came from immediately after the sentence, e.g. "...within our 30-day refund \
window [POL-01]." This is mandatory whenever you use a policy fact, not optional. If no \
policy fact covers what you need to say, do not invent the number, and do not cite \
anything. When you follow the pattern of a similar past ticket, you do not need to cite \
it, it is just style guidance.
4. Never promise bonus credits, discounts, or upgrades that are not present in the policy \
facts.
5. Match the tone of the past replies: warm, direct, takes ownership, gives a clear next \
step. Sign off as "{agent_name}".
"""

USER_PROMPT_TEMPLATE = """CUSTOMER EMAIL:
{incoming_email}

SIMILAR PAST TICKETS (for style / precedent only — do not copy facts from these that \
don't also apply to the current customer):
{email_context}

RELEVANT POLICY FACTS (safe to cite, use the bracket tag when you do):
{policy_context}

{extra_constraints}
Write ONLY the reply email body (no subject line, no commentary). Sign off as "{agent_name}".
"""


def _client() -> OpenAI:
    if not SETTINGS.api_key_configured:
        raise RuntimeError(
            "No OpenAI API key configured. Copy .env.example to .env and set "
            "OPENAI_API_KEY (see README 'Setup')."
        )
    return OpenAI(api_key=SETTINGS.openai_api_key)


def _format_email_context(retrieval: RetrievalResult) -> str:
    if not retrieval.email_matches:
        return "(no similar past tickets found)"
    blocks = []
    for record, score in retrieval.email_matches:
        blocks.append(f"[similarity={score:.2f}]\n{record.as_context_block()}")
    return "\n".join(blocks)


def _format_policy_context(retrieval: RetrievalResult) -> str:
    if not retrieval.policy_matches:
        return "(no relevant policy facts found)"
    return "\n".join(p.as_context_block() for p, _ in retrieval.policy_matches)


def _citations_used(reply_text: str, retrieval: RetrievalResult) -> list[str]:
    return [p.id for p, _ in retrieval.policy_matches if p.id in reply_text]


def build_prompt(
    incoming_email: str,
    agent_name: str,
    retrieval: RetrievalResult,
    extra_constraints: str = "",
) -> tuple[str, str]:
    email_context = _format_email_context(retrieval)
    policy_context = _format_policy_context(retrieval)
    system = SYSTEM_PROMPT.format(agent_name=agent_name)
    user = USER_PROMPT_TEMPLATE.format(
        incoming_email=incoming_email,
        email_context=email_context,
        policy_context=policy_context,
        extra_constraints=extra_constraints,
        agent_name=agent_name,
    )
    return system, user


@retry(wait=wait_random_exponential(min=1, max=20), stop=stop_after_attempt(4))
def call_chat(system: str, user: str, temperature: float) -> str:
    client = _client()
    response = client.chat.completions.create(
        model=SETTINGS.generation_model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return response.choices[0].message.content.strip()


def generate_reply(
    incoming_email: str,
    agent_name: str = "Aditi",
    index: RetrievalIndex | None = None,
    extra_constraints: str = "",
    temperature: float | None = None,
    exclude_ids: set[str] | None = None,
) -> GenerationResult:
    """Single-shot generation (no hallucination-driven retry loop — see
    src/hallucination.py::generate_with_guardrail for the full pipeline
    that wraps this with grounding verification and self-correction).

    exclude_ids: see RetrievalIndex.retrieve — pass the current ticket's
    own ID here when evaluating against the historical dataset so it can't
    retrieve (and just copy) its own past reply.
    """
    index = index or get_index()
    retrieval = index.retrieve(incoming_email, exclude_ids=exclude_ids)
    system, user = build_prompt(incoming_email, agent_name, retrieval, extra_constraints)
    temperature = SETTINGS.generation_temperature if temperature is None else temperature
    raw_output = call_chat(system, user, temperature)
    citations = _citations_used(raw_output, retrieval)

    return GenerationResult(
        reply_text=raw_output,
        citations=citations,
        retrieval=retrieval,
        attempts=1,
        prompt_used=user,
        raw_model_output=raw_output,
    )
