"""
Unit tests for the deterministic half of the hallucination guardrail
(src/hallucination.py::check_entity_grounding / extract_entities).

These run with no API key and no network call — they are the fast,
free, always-on regression guard for the one part of the guardrail that
is pure code (the LLM-judge half is exercised separately in
tests/test_evaluator_sanity.py, which requires an API key).

Run: pytest tests/test_hallucination.py -v
"""
from src.hallucination import check_entity_grounding, extract_entities


def test_extracts_money_amounts():
    entities = extract_entities("We refunded $99 and also $49.50 for the second item.")
    assert "$99" in entities["money"]
    assert "$49.50" in entities["money"]


def test_extracts_order_and_ticket_ids():
    entities = extract_entities("Order #HV-12345 relates to ticket TCK-9981.")
    assert entities["order_id"] == ["#HV-12345"]
    assert entities["ticket_id"] == ["TCK-9981"]


def test_grounded_entities_pass():
    source = "Customer was charged $99 on order #HV-12345. Refund window is 30 days [POL-01]."
    reply = "I've refunded the $99 for order #HV-12345, within our 30 days refund window."
    ratio, unsupported = check_entity_grounding(reply, source)
    assert ratio == 1.0
    assert unsupported == []


def test_fabricated_entities_are_flagged():
    source = "Customer was charged $99 on order #HV-12345. Refund window is 30 days [POL-01]."
    reply = "I've refunded $99 plus a bonus $50 credit, and extended your plan by 90 days."
    ratio, unsupported = check_entity_grounding(reply, source)
    assert ratio is not None and ratio < 1.0
    assert "$50" in unsupported
    assert "90 days" in unsupported
    # The genuinely grounded $99 should NOT be flagged.
    assert "$99" not in unsupported


def test_no_entities_returns_none_not_a_free_pass():
    # A reply with zero regex-matchable entities (e.g. a purely qualitative
    # fabrication like "next Tuesday" or "Settings > Appearance") must not
    # be silently scored as 1.0 ("nothing to check" != "fully grounded").
    # See check_entity_grounding's docstring for the reasoning.
    source = "Dark mode is not currently available."
    reply = "Dark mode is launching soon in the app settings."
    ratio, unsupported = check_entity_grounding(reply, source)
    assert ratio is None
    assert unsupported == []


def test_partial_overlap_ratio():
    source = "Order #HV-11111 was charged $20."
    reply = "Order #HV-11111 was charged $20, and also order #HV-99999 was charged $999."
    ratio, unsupported = check_entity_grounding(reply, source)
    assert 0.0 < ratio < 1.0
    assert "#HV-99999" in unsupported
    assert "$999" in unsupported
