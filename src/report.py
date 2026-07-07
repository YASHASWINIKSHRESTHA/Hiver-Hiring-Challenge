"""Aggregation helpers that turn a list of per-response EvaluationResult
objects into one overall system report — the "overall system score" half
of the deliverable, as distinct from the per-response scores.
"""
from __future__ import annotations

from collections import Counter
from statistics import mean, median

from src.schema import EvaluationResult


def result_to_dict(result: EvaluationResult) -> dict:
    return {
        "email_id": result.email_id,
        "composite_score": result.composite_score,
        "label": result.label,
        "semantic_similarity": result.semantic_similarity,
        "rubric": {
            "relevance": result.rubric.relevance,
            "completeness": result.rubric.completeness,
            "actionability": result.rubric.actionability,
            "tone": result.rubric.tone,
            "groundedness": result.rubric.groundedness,
            "reasoning": result.rubric.reasoning,
        },
        "hallucination": {
            "groundedness_score": result.hallucination.groundedness_score,
            "verdict": result.hallucination.verdict,
            "unsupported_entities": result.hallucination.unsupported_entities,
            "unsupported_claims": result.hallucination.unsupported_claims,
            "judge_reasoning": result.hallucination.judge_reasoning,
            "passed": result.hallucination.passed,
        },
        "breakdown": result.breakdown,
    }


def build_aggregate_report(results: list[EvaluationResult], categories: dict[str, str] | None = None, meta: dict | None = None) -> dict:
    """categories: optional {email_id: category} map for per-category breakdown."""
    categories = categories or {}
    n = len(results)
    if n == 0:
        return {"n": 0}

    composites = [r.composite_score for r in results]
    label_counts = Counter(r.label for r in results)
    verdict_counts = Counter(r.hallucination.verdict for r in results)
    sims = [r.semantic_similarity for r in results if r.semantic_similarity is not None]

    by_category: dict[str, list[float]] = {}
    for r in results:
        cat = categories.get(r.email_id, "uncategorized")
        by_category.setdefault(cat, []).append(r.composite_score)

    report = {
        "meta": meta or {},
        "n": n,
        "overall_score": round(mean(composites), 3),
        "median_score": round(median(composites), 3),
        "min_score": round(min(composites), 3),
        "max_score": round(max(composites), 3),
        "label_distribution": dict(label_counts),
        "hallucination_verdict_distribution": dict(verdict_counts),
        "hallucination_rate": round(
            (verdict_counts.get("hallucinated", 0) + verdict_counts.get("risky", 0)) / n, 3
        ),
        "mean_semantic_similarity": round(mean(sims), 3) if sims else None,
        "mean_score_by_category": {
            cat: round(mean(scores), 3) for cat, scores in sorted(by_category.items())
        },
        "per_response": [result_to_dict(r) for r in results],
    }
    return report
