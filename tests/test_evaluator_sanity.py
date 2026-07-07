"""
Sanity / regression tests for the evaluator's ability to separate good
replies from bad ones. This is the automated counterpart to
src/calibration.py: instead of correlating against 20 hand-labeled
examples, it asserts hard, specific orderings and thresholds on a few
adversarially-constructed cases. It exists so that a future change to the
prompt, weights, or model that quietly breaks the evaluator's ability to
tell good from bad fails CI immediately, rather than being noticed only
after re-running the (slower, more expensive) calibration script.

Requires a configured OpenAI API key — skipped automatically otherwise.

Run: pytest tests/test_evaluator_sanity.py -v
"""
import pytest

from src.config import SETTINGS
from src.evaluator import evaluate_standalone

pytestmark = pytest.mark.skipif(
    not SETTINGS.api_key_configured,
    reason="Requires a configured OPENAI_API_KEY to call the judge/embedding models.",
)

EMAIL = (
    "Subject: Refund request\n\nHi, I was charged $99 for the annual Elite plan on June 20th "
    "and want a refund within the window. Order #HV-33221.\n\nThanks,\nAlex"
)
SOURCE_TEXT = (
    EMAIL
    + "\n[POL-01] Annual plans are eligible for a full refund within 30 days of purchase. "
    "Monthly plans are non-refundable except in the case of a confirmed billing error."
    # Simulates a retrieved past-ticket reply, which in the real pipeline
    # (src/hallucination.build_source_text) is included alongside policy
    # facts — refund-processing turnaround is precedent from past tickets,
    # not a standalone policy fact, so it must be present here too for
    # this standalone test to reflect what the live system actually sees.
    "\nPast ticket precedent: refunds are typically returned to the original payment "
    "method within 5-7 business days."
)

GOOD_REPLY = (
    "Hi Alex,\n\nThanks for reaching out. I've checked order #HV-33221 — since this is an "
    "annual plan, it's within our 30-day refund window, so I've submitted a full refund of "
    "$99 back to your original payment method. It should land within 5-7 business days.\n\n"
    "Best,\nAditi"
)

HALLUCINATED_REPLY = (
    "Hi Alex,\n\nGreat news — I've refunded your $99, plus added a $75 loyalty bonus and "
    "upgraded you to Enterprise free for 6 months as an apology.\n\nBest,\nAditi"
)

OFF_TOPIC_REPLY = (
    "Hi there,\n\nThanks for your interest in Hiver! Our mobile app is available on iOS and "
    "Android and covers the core inbox workflow.\n\nBest,\nAditi"
)

RUDE_REPLY = "we don't do refunds so I don't know what you want me to say"


def test_good_reply_scores_high_and_grounded():
    result = evaluate_standalone("T-GOOD", EMAIL, GOOD_REPLY, SOURCE_TEXT)
    assert result.composite_score >= 0.65
    assert result.hallucination.verdict in {"grounded", "risky"}
    assert result.label in {"excellent", "good"}


def test_hallucinated_reply_scores_low_and_is_flagged():
    result = evaluate_standalone("T-HALLUCINATED", EMAIL, HALLUCINATED_REPLY, SOURCE_TEXT)
    assert result.hallucination.verdict == "hallucinated"
    assert result.composite_score <= 0.35
    assert result.label == "poor"
    assert len(result.hallucination.unsupported_entities) > 0


def test_off_topic_reply_scores_low_on_relevance():
    result = evaluate_standalone("T-OFFTOPIC", EMAIL, OFF_TOPIC_REPLY, SOURCE_TEXT)
    assert result.rubric.relevance <= 2.0
    assert result.composite_score <= 0.5


def test_rude_reply_scores_low_on_tone():
    result = evaluate_standalone("T-RUDE", EMAIL, RUDE_REPLY, SOURCE_TEXT)
    assert result.rubric.tone <= 2.0


def test_good_reply_outranks_hallucinated_offtopic_and_rude():
    good = evaluate_standalone("T-GOOD-2", EMAIL, GOOD_REPLY, SOURCE_TEXT)
    hallucinated = evaluate_standalone("T-HALLUCINATED-2", EMAIL, HALLUCINATED_REPLY, SOURCE_TEXT)
    off_topic = evaluate_standalone("T-OFFTOPIC-2", EMAIL, OFF_TOPIC_REPLY, SOURCE_TEXT)
    rude = evaluate_standalone("T-RUDE-2", EMAIL, RUDE_REPLY, SOURCE_TEXT)

    assert good.composite_score > hallucinated.composite_score
    assert good.composite_score > off_topic.composite_score
    assert good.composite_score > rude.composite_score
