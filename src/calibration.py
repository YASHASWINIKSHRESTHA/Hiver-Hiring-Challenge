"""
Validates that our automated evaluator (src/evaluator.py) actually tracks
human judgment, instead of just producing a plausible-looking number.

Method: run the evaluator over data/gold_eval_set.jsonl — a hand-labeled
set of (email, candidate_reply, human_score) triples spanning excellent,
good, hallucinated, rude, off-topic, incomplete, and poor replies (see
data/build_gold_set.py for the authoring rationale and an honesty note
about who wrote the labels). We then report:

  1. Pearson correlation  — does the automated score move linearly with
     the human score?
  2. Spearman correlation — does it at least rank replies in the same
     order as a human would, even if not linearly?
  3. Mean composite score per quality_tier — a blunter, more intuitive
     sanity check: hallucinated/poor/off_topic/rude tiers should score
     far below excellent/good, with no overlap in the middle of the
     distribution.
  4. Hallucination recall — of the replies hand-labeled "hallucinated",
     what fraction did our groundedness check (verdict != "grounded")
     actually flag? This isolates the guardrail's own accuracy from the
     rest of the rubric.

This is intentionally a small, fully inspectable set rather than a large
crowd-sourced one — see README for the honest limitation this implies
(single-author labels, N=20) and why we treat it as a sanity check /
regression guard rather than a publishable psychometric validation.
"""
from __future__ import annotations

import json
from pathlib import Path

from scipy.stats import pearsonr, spearmanr

from data.policy_kb import POLICY_FACTS
from src.config import DATA_DIR, REPORTS_DIR
from src.evaluator import evaluate_standalone

GOLD_PATH = DATA_DIR / "gold_eval_set.jsonl"
REPORT_PATH = REPORTS_DIR / "calibration_report.json"


def _full_policy_text() -> str:
    return "\n".join(f"[{p['id']}] {p['statement']}" for p in POLICY_FACTS)


def load_gold_set() -> list[dict]:
    records = []
    with GOLD_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def run_calibration(verbose: bool = True) -> dict:
    gold = load_gold_set()
    policy_text = _full_policy_text()

    rows = []
    for record in gold:
        source_text = record["incoming_email"] + "\n" + policy_text
        result = evaluate_standalone(
            email_id=record["id"],
            incoming_email=record["incoming_email"],
            reply_text=record["candidate_reply"],
            source_text=source_text,
        )
        human_score = record["human_score"] / 100.0
        rows.append(
            {
                "id": record["id"],
                "category": record["category"],
                "quality_tier": record["quality_tier"],
                "human_score": human_score,
                "auto_composite_score": result.composite_score,
                "auto_label": result.label,
                "hallucination_verdict": result.hallucination.verdict,
                "groundedness_score": result.hallucination.groundedness_score,
            }
        )
        if verbose:
            print(
                f"{record['id']:<8} tier={record['quality_tier']:<13} "
                f"human={human_score:.2f} auto={result.composite_score:.2f} "
                f"verdict={result.hallucination.verdict}"
            )

    human_scores = [r["human_score"] for r in rows]
    auto_scores = [r["auto_composite_score"] for r in rows]

    pearson_r, pearson_p = pearsonr(human_scores, auto_scores)
    spearman_r, spearman_p = spearmanr(human_scores, auto_scores)

    tier_means: dict[str, float] = {}
    for tier in sorted(set(r["quality_tier"] for r in rows)):
        vals = [r["auto_composite_score"] for r in rows if r["quality_tier"] == tier]
        tier_means[tier] = round(sum(vals) / len(vals), 3)

    hallucinated_rows = [r for r in rows if r["quality_tier"] == "hallucinated"]
    flagged = [r for r in hallucinated_rows if r["hallucination_verdict"] != "grounded"]
    hallucination_recall = round(len(flagged) / len(hallucinated_rows), 3) if hallucinated_rows else None

    report = {
        "n": len(rows),
        "pearson_r": round(float(pearson_r), 3),
        "pearson_p": round(float(pearson_p), 4),
        "spearman_r": round(float(spearman_r), 3),
        "spearman_p": round(float(spearman_p), 4),
        "mean_composite_by_tier": tier_means,
        "hallucination_recall": hallucination_recall,
        "rows": rows,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    if verbose:
        print("\n--- Calibration summary ---")
        print(f"Pearson r  = {report['pearson_r']}  (p={report['pearson_p']})")
        print(f"Spearman r = {report['spearman_r']}  (p={report['spearman_p']})")
        print(f"Hallucination recall = {report['hallucination_recall']}")
        print("Mean composite score by human-labeled tier:")
        for tier, mean in tier_means.items():
            print(f"  {tier:<14} {mean}")
        print(f"\nSaved full report to {REPORT_PATH}")

    return report


if __name__ == "__main__":
    run_calibration()
