# Hiver AI Reply Suggestion Engine



A generative-AI system that reads an incoming support email, drafts a suggested reply grounded in a corpus of past tickets and company policy, automatically fact-checks that draft against its own sources, and scores it on five dimensions with a validated composite accuracy metric.

Built around three deliverables: **(1)** a dataset, **(2)** a RAG-based Gen-AI reply generator with a self-correcting hallucination guardrail, **(3)** an evaluation system whose metric is independently calibrated against hand-labeled examples, not just asserted to be correct.

# DEPLOYMENT LINK :

https://hiver-hiring-challenge-yashaswinikulshrestha.streamlit.app/

```
streamlit run app.py
```

---



## Table of contents

1. [Quickstart](#quickstart)
2. [The dataset — what it is and why](#1-the-dataset)
3. [Generation approach — RAG + prompting, and why not fine-tuning](#2-generation-approach)
4. [Hallucination mitigation](#3-hallucination-mitigation)
5. [Measuring accuracy — the core of this project](#4-measuring-accuracy)
6. [Results — real numbers, not projections](#5-results)
7. [Repository structure](#6-repository-structure)
8. [Honest limitations](#7-honest-limitations)
9. [How AI tools were used to build this](#8-how-ai-tools-were-used)

---

## Quickstart

**Requirements:** Python 3.10+, an OpenAI API key.

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure your API key
cp .env.example .env
# then open .env and paste your key into OPENAI_API_KEY

# 3. (Optional — the repo already ships with a generated dataset)
python data/build_dataset.py       # regenerates data/emails_dataset.jsonl
python data/build_gold_set.py      # regenerates data/gold_eval_set.jsonl

# 4. Run the app
streamlit run app.py

# 5. Run the evaluation / validation suite
pytest tests/ -v                       # fast, mostly free unit + sanity tests
python -m src.calibration              # validates the metric against hand-labeled examples
python -m scripts.evaluate_all --n 20  # produces the overall system score report
```

`data/`, `reports/`, and the two report JSON files are already committed so the **Evaluation Report** page in the app has real numbers to show immediately, without requiring a fresh (paid) run. Regenerating them is one command each, shown above.

The app reads either `OPENAI_API_KEY` or `OPEN_AI_API_KEY` from `.env` (both spellings are supported).

---

## 1. The dataset

**What it is:** 120 synthetic customer-support email/reply pairs (`data/emails_dataset.jsonl`), 16 fictional company-policy facts (`data/policy_kb.py`), and 20 hand-labeled calibration examples (`data/gold_eval_set.jsonl`) — all built by `data/build_dataset.py` and `data/build_gold_set.py`.

**Where it came from:** It's authored, not scraped. A templated generator (fixed random seed, fully reproducible) fills 8 support-category templates — billing/refunds, technical bugs, account access, shipping, feature requests, cancellations, complaints/escalations, general inquiries — with randomized customer names, order/ticket IDs, dates, and amounts, producing 120 realistic tickets and the replies an agent following our (fictional) support playbook would actually send.

**Why synthetic instead of a real support mailbox:**
- We have no access to a real, proprietary customer-support inbox, and scraping one — even a public dataset — raises consent and privacy questions we'd rather not inherit for a take-home project.
- A templated generator lets us **guarantee coverage**: every category, every entity type (dollar amounts, dates, order IDs), and every sentiment appears a known number of times. That matters a lot here, because the hallucination checker and evaluator need entities and policy claims to test against — a scraped dataset would be lopsided and much harder to validate a metric against.
- Every record is inspectable and reproducible (`python data/build_dataset.py` regenerates byte-identical output from the fixed seed). Nothing is an opaque black box.

**Why it's representative (and where it isn't):** The categories, tone, and policy structure mirror a real B2B SaaS helpdesk (Hiver's own product domain is a Gmail-based shared inbox, so this dataset — fictionally — imagines Hiver as the *vendor* being supported, i.e. "Hiver Support" tickets about a fictional "Hiver Shared Inbox" product). It captures the *shape* of real support traffic well: short emails, mixed sentiment, a handful of recurring intents. It does **not** capture the long tail of real-world phrasing weirdness, typos, multi-issue emails, or attachments — a templated corpus is more uniform than reality by construction. This is a deliberate trade-off for a project whose deliverable is "does the accuracy system work," not "is this dataset production-scale."

The **gold calibration set** (`data/gold_eval_set.jsonl`, 20 examples) is separate and more important than it looks: it's hand-authored to deliberately span the full quality spectrum — excellent, good, hallucinated, rude, off-topic, incomplete — specifically so we can check whether the automated evaluator actually agrees with human judgment (see [§4](#4-measuring-accuracy)). It is **never** used as retrieval context or training data — leaking it into the generation pipeline would make the validation meaningless.

**Honesty note:** the `human_score` / `human_notes` fields in the gold set are authored by the project author acting as a domain-informed rater, not sourced from independent crowd annotators. That's a real limitation of a solo take-home project, and it's why §4 treats the calibration numbers as a *sanity/regression check*, not a publishable psychometric validation.

---

## 2. Generation approach

**Approach: retrieval-augmented few-shot prompting (RAG), not fine-tuning.**

For an incoming email, `src/retrieval.py` embeds it (`text-embedding-3-small`) and retrieves the top-K most similar past tickets plus the most relevant policy facts by cosine similarity. `src/generator.py` then prompts a chat model (`gpt-4o-mini` by default) with:
- the incoming email,
- the retrieved past tickets (style/precedent — "here's how we handled something similar"),
- the retrieved policy facts (the *only* facts it's allowed to cite specific numbers from, with mandatory bracket citations like `[POL-01]`),
- and hard grounding rules telling it never to invent order numbers, dates, amounts, or promises.

**Why RAG over fine-tuning:**

| | RAG + prompting (chosen) | Fine-tuning |
|---|---|---|
| New tickets/policy changes | Available immediately — no retraining | Requires re-running a training job |
| Traceability of facts | Every fact is a specific retrieved snippet — directly checkable | Facts are baked into opaque weights, no trace |
| Cost to iterate | Change a prompt or the corpus, done | Re-train, re-evaluate, redeploy |
| Latency/cost per call | Higher (bigger prompt, few-shot examples) | Lower (short prompt) |
| Ceiling on quality | Bounded by retrieval quality | Bounded by training data quality |

The traceability point is the decisive one for this project: the hallucination checker in `src/hallucination.py` needs to verify *"does this claim trace back to something retrieved?"* — that question is answerable for RAG and basically unanswerable for a fine-tuned model, where a fact could be coming from the base model's pretraining, the fine-tuning set, or nowhere at all.

**Trade-off we accept:** bigger prompts cost more per call and quality is bounded by retrieval — if the top-K retrieved tickets are a poor match, the few-shot precedent is weaker. We mitigate this with the separate policy-fact corpus, which acts as a factual backstop independent of how good the email-similarity retrieval happens to be for a given ticket.

---

## 3. Hallucination mitigation

This was explicit priority #1 for this project, so it gets its own section.

### Two independent checks, because either one alone has a known blind spot

**A. Deterministic entity-grounding check** (`src/hallucination.py::check_entity_grounding`) — pure regex, no LLM call. Extracts dollar amounts, day/hour counts, order IDs, ticket IDs, tracking numbers, error codes, and dates from the *generated reply*, and verifies each one appears in the source material (the incoming email + retrieved tickets + retrieved policy facts). This check **cannot itself hallucinate** — it's string matching — so it's a reliable floor. Its blind spot: it only catches entities matching a known pattern, not qualitative fabrications ("dark mode is launching next Tuesday" has no digit for the regex to catch).

Important detail: if a reply contains **zero** regex-matchable entities, we return `None` (not a perfect score) and fall back to the LLM judge alone — treating "nothing to check" as "fully grounded" would silently let exactly the qualitative fabrications the regex can't see pass through as if verified. This was an actual bug we caught and fixed during development (see the git history / commit messages).

**B. LLM-as-judge groundedness check** (`check_llm_groundedness`) — a second model call is shown the same source material and the draft reply, and asked to name any claim not supported by that material, returning a structured `{groundedness_score, unsupported_claims, verdict, reasoning}`. This catches qualitative and process fabrications the regex can't. Its blind spot: it's an LLM checking an LLM, so it can be wrong in either direction — which is exactly why it's never trusted alone, and why we independently validate it against hand-labeled examples in §4 instead of assuming it works.

The two are combined into one `groundedness_score`, and the deterministic check acts as a **veto**: if it finds an unsupported entity, the verdict can never be reported as "grounded," even if the judge missed it.

### Self-correction loop

`generate_with_guardrail` (`src/hallucination.py`) wraps generation in a loop: generate → check → if it fails the groundedness threshold, **automatically regenerate** with the specific flagged entities/claims fed back into the prompt as hard constraints ("these specific values are not supported and must be removed") → retry up to `HALLUCINATION_MAX_RETRIES` (default 2) times.

If every attempt still fails, the reply is returned but flagged **`needs_human_review = True`** — the Streamlit UI surfaces this as a hard red banner. A hallucinated reply is never silently presented as if it were safe. This is the concrete "function that takes care of it" the brief asked for.

### It actually works — verified, not asserted

```python
# A deliberately fabricated reply (bonus credit, free upgrade, fake tracking number
# that were never offered/generated):
groundedness_score: 0.125   verdict: "hallucinated"
unsupported_entities: ['$50', '90 days', '1Z999AA10123456784']
unsupported_claims: ['plus a bonus $50 loyalty credit', 'upgraded you to Enterprise
                      for free for 90 days', 'Your tracking number is 1Z999AA...']
```
See `tests/test_hallucination.py` (deterministic, free, no API key needed) and `tests/test_evaluator_sanity.py` (needs an API key) for the automated version of this check, and `src/calibration.py` for hallucination-recall measured against hand-labeled examples (§5: **100% recall** on the gold set's 5 hallucinated examples).

---

## 4. Measuring accuracy

This is the part the brief weighs heaviest, so here's the full reasoning, not just the formula.

### What "accurate" means for a generated reply

Exact-match against the historical reply is the wrong bar for a generative task: two replies can use completely different words and both be excellent (one offers a refund, a different but equally valid one offers a fix + apology), or share most words and both be wrong. So instead of one exact-match score, we score **five independent dimensions**:

| Dimension | What it asks | How it's scored |
|---|---|---|
| **Groundedness** | Does the reply avoid inventing facts? | Reused directly from the hallucination guardrail (§3) — one source of truth |
| **Relevance** | Does it address what the customer actually asked? | LLM judge, 0–5 |
| **Completeness** | Does it cover every sub-question in the email? | LLM judge, 0–5 |
| **Actionability** | Does the customer know what happens next? | LLM judge, 0–5 |
| **Tone** | Professional, empathetic, on-brand? | LLM judge, 0–5 |

### The composite formula — and why it's multiplicative, not a weighted sum

```
quality_score = 0.35·relevance + 0.25·completeness + 0.20·actionability + 0.20·tone   (each normalized 0–1)
composite     = groundedness_score × quality_score
```

We deliberately **do not** use a flat weighted sum across all five dimensions. Early testing showed exactly why that's wrong: a fluent, relevant, clearly-actionable reply that invented a specific feature-launch date ("Dark mode is launching next Tuesday... Settings > Appearance") still scored **~0.80** under a linear blend, because high scores on the other four dimensions "bought back" a groundedness score of 0. That's backwards for a support tool — a confident fabrication is *worse* than an honest, clumsy answer, not "80% as good."

Multiplying by `groundedness_score` fixes this structurally: a fully hallucinated reply (groundedness = 0) scores **0** regardless of how well-written it is, and every reply is capped by its own groundedness — it cannot average its way past a factual failure. After this fix, the same fabricated reply scored **0.00**. This progression (linear sum → observed failure → redesigned formula → re-validated) is deliberately left visible in the code comments in `src/evaluator.py`, because it's the actual reasoning trail, not a tidied-up final answer.

### How we validated the metric — not just asserted it

`src/calibration.py` runs the evaluator over the 20 hand-labeled gold examples (§1) and reports:

- **Pearson correlation** between the automated composite score and the human score — measures whether the two move together linearly.
- **Spearman correlation** — measures rank agreement, more robust to the judge being non-linear.
- **Mean composite score per human-labeled quality tier** — the blunter, more intuitive check: do hallucinated/rude/off-topic examples score far below excellent/good ones, with no overlap?
- **Hallucination recall** — of the examples a human labeled "hallucinated," what fraction did the groundedness check actually flag as `risky` or `hallucinated`?

We also added `tests/test_evaluator_sanity.py` — an automated regression guard, separate from the correlation check, that asserts hard orderings (a known-good reply must outscore a known-hallucinated, known-off-topic, and known-rude reply) so a future prompt/weight change that quietly breaks the evaluator's ability to discriminate fails CI immediately, instead of being noticed only after re-running the slower calibration script.

**Real results from this repo** (`reports/calibration_report.json`, reproducible via `python -m src.calibration`):

- Pearson r = **0.964**, Spearman r = **0.73** (both p < 0.001, n=20)
- Hallucination recall = **100%** (5/5 hand-labeled hallucinated examples correctly flagged)
- Mean composite score by tier: excellent **0.88**, good **0.93**, incomplete 0.32, off-topic 0.10, poor 0.12, rude 0.00, **hallucinated 0.05**

The gap between Pearson (0.96) and Spearman (0.73) is itself an honest finding, not hidden: a few genuinely excellent replies got the `risky` verdict from the judge because it was (initially, and still slightly) conservative about the agent *confirming an action was taken* ("I've cancelled your plan") when the source material only states the action is *policy-permitted*, not that this specific execution happened. We tightened the judge prompt to stop treating routine action-confirmations as unsupported claims, which raised Pearson from 0.89 → 0.96, but chose not to eliminate this caution entirely — for a support tool, being slightly over-cautious about "I already did X" claims (which an LLM genuinely cannot verify against a real backend) is a safer failure mode than under-cautious.

### Reporting: per-response and overall

- **Per-response**: `EvaluationResult` (composite score, label, all five sub-scores with LLM reasoning per dimension, hallucination verdict with flagged entities/claims) — shown live in the "Compose & Suggest" page for every generated reply, and in the "Evaluation Report" page's raw table.
- **Overall system score**: `scripts/evaluate_all.py` samples N historical tickets, regenerates a reply for each with the full guarded pipeline, evaluates it (including semantic similarity to the reply that was *actually* sent — a signal only available in this offline batch setting, since a brand-new live email has no ground-truth reply yet), and aggregates into `reports/system_report.json`: overall/median/min/max score, label distribution, hallucination rate, mean score by category. Rendered in the "Evaluation Report" page.

**A leakage bug we caught and fixed:** the first version of the batch evaluator let a ticket retrieve *its own* historical reply as the top "similar past ticket" (similarity ≈ 0.98, since it's a literal match), and the model understandably just copied it — inflating every score (100% "excellent," 0% hallucination rate, suspiciously perfect). We fixed this with leave-one-out retrieval (`RetrievalIndex.retrieve(..., exclude_ids={ticket.id})`) so a ticket being evaluated can never retrieve itself. The honest post-fix numbers are in §5 below, and they're visibly less perfect — which is the point.

---

## 5. Results

Reproducible via `python -m src.calibration` and `python -m scripts.evaluate_all --n 24`.

**Metric validation (`reports/calibration_report.json`, n=20 hand-labeled examples):**
- Pearson r = 0.964, Spearman r = 0.73
- Hallucination recall = 100%
- Clean tier separation: excellent/good ≈ 0.88–0.93, hallucinated/rude/poor/off-topic ≈ 0.00–0.12

**System report (`reports/system_report.json`, n=24 held-out tickets, leave-one-out retrieval):**
- Overall score = **0.935** (median 0.95, range 0.50–1.00)
- Label distribution: 22 excellent, 1 good, 1 poor
- Hallucination rate (risky + hallucinated verdicts) = **16.7%**
- Mean semantic similarity to the actually-sent reply = 0.94
- Weakest category: `shipping_order_status` (0.50 mean) — the judge flagged the model confirming it had "flagged an order for replacement" as an unverifiable action claim, the same conservative behavior noted in §4.

We're showing the *post-leave-one-out-fix* numbers, not the artificially perfect pre-fix ones, on purpose.

---

## 6. Repository structure

```
data/
  build_dataset.py       # generates emails_dataset.jsonl (120 tickets, reproducible)
  build_gold_set.py      # generates gold_eval_set.jsonl (20 hand-labeled calibration examples)
  policy_kb.py            # 16 fictional company-policy facts (the RAG "facts" corpus)
  emails_dataset.jsonl    # generated output (committed)
  gold_eval_set.jsonl     # generated output (committed)
src/
  config.py               # settings, model names, brand palette
  schema.py                # typed dataclasses shared across modules
  embeddings.py            # OpenAI embeddings + on-disk cache
  retrieval.py              # cosine-similarity RAG index over tickets + policy facts
  generator.py              # prompt construction + grounded reply generation
  hallucination.py          # entity check + LLM judge + self-correction loop
  evaluator.py               # 5-dimension rubric + composite score + labeling
  calibration.py             # validates the evaluator against the gold set
  report.py                   # aggregates per-response results into a system report
scripts/
  evaluate_all.py            # batch-evaluates a held-out sample, writes system_report.json
tests/
  test_hallucination.py       # fast, free, no API key — deterministic entity check
  test_evaluator_sanity.py    # needs an API key — good/bad ordering regression guard
reports/
  calibration_report.json     # committed output of src/calibration.py
  system_report.json          # committed output of scripts/evaluate_all.py
app.py                        # Streamlit UI (Compose & Suggest / Dataset Explorer / Evaluation Report / How It Works)
assets/                       # brand CSS + logo/background images
```

---

## 7. Honest limitations

- **Dataset is synthetic**, not real customer data (§1) — guarantees coverage, doesn't capture real-world phrasing noise.
- **Gold calibration set is single-author labeled** (n=20), not crowd-sourced — treated as a sanity/regression check, not a publishable psychometric validation. A production version of this should use ≥3 independent raters and report inter-rater agreement.
- **The LLM judge can be wrong.** We mitigate this with an independent deterministic check that acts as a veto, and by measuring judge-vs-human agreement (§4) rather than assuming it — but residual judge conservatism (flagging routine action-confirmations) is visible in the results and called out rather than hidden.
- **Retrieval quality bounds generation quality.** If the RAG corpus doesn't contain a good precedent for a novel ticket type, the few-shot context is weaker and the policy-fact backstop only covers facts we anticipated putting in the KB.
- **Batch evaluation is on a held-out *sample*, not the full historical set**, for cost/time reasons — `scripts/evaluate_all.py --n` is adjustable.

---

## 8. How AI tools were used

This entire repository — dataset generator, RAG pipeline, hallucination guardrail, evaluator, calibration script, Streamlit UI/CSS, and this README — was built collaboratively with **Claude Code** (Anthropic's agentic CLI) in one session. Concretely, Claude Code:

- Proposed and implemented the overall architecture (RAG + guardrail + multi-dimension evaluator) and wrote all source files.
- Authored the synthetic dataset generator and the hand-labeled gold calibration set.
- Ran the actual evaluation/calibration scripts against a live OpenAI API key, read the real output, and used it to find and fix two genuine bugs before writing this README: (1) the linear-weighted composite formula letting fluent hallucinations "buy back" score, discovered by inspecting a real calibration run, not by reasoning in the abstract; (2) retrieval data leakage in the batch evaluator (a ticket retrieving its own historical reply), discovered by noticing the pre-fix system report was suspiciously perfect (100% excellent, 0% hallucination) and investigating why.
- Wrote and ran the pytest suite and the Streamlit headless `AppTest` checks used to verify all four UI pages render without exceptions before calling the build done.

All numbers in §4 and §5 are copy-pasted from actual command output in this session, not estimated or written first and back-filled — the calibration and system reports committed in `reports/` are the same runs quoted in this README.
