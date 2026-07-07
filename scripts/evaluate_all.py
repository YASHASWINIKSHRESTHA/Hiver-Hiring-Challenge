"""
Batch evaluation over a held-out sample of the historical dataset.

For each sampled ticket we DELETE the historical reply from what the model
sees, generate a fresh suggested reply with the full guarded RAG pipeline
(src/hallucination.generate_with_guardrail), then score it with the
evaluator — including semantic similarity against the reply that was
actually sent, which is only available in this offline batch setting (see
src/evaluator.py docstring for why that's not part of the live app).

This produces the "overall system score" report consumed by the Streamlit
"Evaluation Report" page and committed to reports/system_report.json so
the dashboard has real numbers without requiring a fresh (costly) run.

Run:  python -m scripts.evaluate_all --n 20
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import REPORTS_DIR
from src.evaluator import evaluate_response
from src.hallucination import generate_with_guardrail
from src.report import build_aggregate_report
from src.retrieval import get_index, load_email_records

REPORT_PATH = REPORTS_DIR / "system_report.json"


def main(n: int, seed: int) -> None:
    all_records = load_email_records()
    rng = random.Random(seed)
    sample = rng.sample(all_records, min(n, len(all_records)))

    index = get_index()
    results = []
    categories = {}

    for i, record in enumerate(sample, start=1):
        print(f"[{i}/{len(sample)}] {record.id} ({record.category}) ...", end=" ", flush=True)
        t0 = time.time()

        # Leave-one-out: a ticket in the RAG corpus must not be allowed to
        # retrieve (and simply copy) its own historical reply — see
        # RetrievalIndex.retrieve's exclude_ids docstring.
        generation, hallucination_report, _needs_review = generate_with_guardrail(
            record.incoming_email, agent_name=record.agent_name, index=index, exclude_ids={record.id}
        )
        result = evaluate_response(
            email_id=record.id,
            incoming_email=record.incoming_email,
            reply_text=generation.reply_text,
            hallucination=hallucination_report,
            reference_reply=record.sent_reply,
        )
        results.append(result)
        categories[record.id] = record.category
        print(f"score={result.composite_score:.2f} label={result.label} ({time.time()-t0:.1f}s)")

    report = build_aggregate_report(
        results,
        categories=categories,
        meta={"n_sampled": len(sample), "seed": seed, "source": "data/emails_dataset.jsonl (held-out sample)"},
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n--- System report ---")
    print(f"Overall score: {report['overall_score']}  (median {report['median_score']})")
    print(f"Label distribution: {report['label_distribution']}")
    print(f"Hallucination rate (risky+hallucinated): {report['hallucination_rate']}")
    print(f"Mean semantic similarity to actual sent reply: {report['mean_semantic_similarity']}")
    print(f"Saved to {REPORT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=20, help="Number of tickets to sample and evaluate")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    main(args.n, args.seed)
