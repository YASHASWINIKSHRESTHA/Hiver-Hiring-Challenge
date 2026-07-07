"""
RAG retrieval layer.

Grounds the generator in two corpora:
  1. Past email/reply pairs (data/emails_dataset.jsonl) -> teaches STYLE
     and gives few-shot precedent for how similar tickets were resolved.
  2. Policy facts (data/policy_kb.py) -> teaches FACTS (refund windows,
     SLAs, plan limits) the model is allowed to cite.

Splitting these two corpora matters for the hallucination story: a claim
in the generated reply is only "grounded" if it traces back to (a) the
incoming email itself, (b) a retrieved past reply, or (c) a retrieved
policy fact. See src/hallucination.py.
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from data.policy_kb import POLICY_FACTS
from src.config import DATA_DIR, SETTINGS
from src.embeddings import EmbeddingCache, embed_query, embed_texts
from src.schema import EmailRecord, PolicyFact, RetrievalResult

EMAILS_PATH = DATA_DIR / "emails_dataset.jsonl"


def load_email_records() -> list[EmailRecord]:
    records = []
    with EMAILS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            records.append(
                EmailRecord(
                    id=d["id"],
                    category=d["category"],
                    subject=d["subject"],
                    incoming_email=d["incoming_email"],
                    sent_reply=d["sent_reply"],
                    customer_name=d["customer_name"],
                    agent_name=d["agent_name"],
                    sentiment=d["sentiment"],
                    tags=d.get("tags", []),
                )
            )
    return records


def load_policy_facts() -> list[PolicyFact]:
    return [PolicyFact(id=p["id"], topic=p["topic"], statement=p["statement"]) for p in POLICY_FACTS]


class RetrievalIndex:
    """In-memory vector index over the two corpora. Small enough (~140
    vectors) that a full cosine-similarity scan is simpler and fast enough
    — no need for an approximate-nearest-neighbour library at this scale.
    """

    def __init__(self):
        self.emails = load_email_records()
        self.policies = load_policy_facts()
        self._email_vectors: np.ndarray | None = None
        self._policy_vectors: np.ndarray | None = None

    def build(self, cache: EmbeddingCache | None = None) -> "RetrievalIndex":
        cache = cache or EmbeddingCache()
        email_texts = [f"{e.subject}\n{e.incoming_email}" for e in self.emails]
        policy_texts = [f"{p.topic}: {p.statement}" for p in self.policies]
        self._email_vectors = embed_texts(email_texts, model=SETTINGS.embedding_model, cache=cache)
        self._policy_vectors = embed_texts(policy_texts, model=SETTINGS.embedding_model, cache=cache)
        cache.save()
        return self

    def retrieve(
        self,
        query: str,
        top_k_emails: int | None = None,
        top_k_policies: int = 3,
        exclude_ids: set[str] | None = None,
    ) -> RetrievalResult:
        """exclude_ids: email record IDs to exclude from matches. Required
        for leave-one-out batch evaluation — without it, evaluating a
        ticket that is itself part of the RAG corpus retrieves its own
        historical reply as the top "similar past ticket", and the model
        just copies it, silently inflating every downstream score. See
        scripts/evaluate_all.py.
        """
        if self._email_vectors is None or self._policy_vectors is None:
            raise RuntimeError("RetrievalIndex.build() must be called before retrieve().")

        top_k_emails = top_k_emails or SETTINGS.retrieval_top_k
        query_vec = embed_query(query, model=SETTINGS.embedding_model).reshape(1, -1)

        email_sims = cosine_similarity(query_vec, self._email_vectors)[0]
        policy_sims = cosine_similarity(query_vec, self._policy_vectors)[0]

        if exclude_ids:
            for i, record in enumerate(self.emails):
                if record.id in exclude_ids:
                    email_sims[i] = -1.0

        email_order = np.argsort(-email_sims)[:top_k_emails]
        policy_order = np.argsort(-policy_sims)[:top_k_policies]

        email_matches = [(self.emails[i], float(email_sims[i])) for i in email_order if email_sims[i] > -1.0]
        policy_matches = [(self.policies[i], float(policy_sims[i])) for i in policy_order]

        return RetrievalResult(email_matches=email_matches, policy_matches=policy_matches)


@lru_cache(maxsize=1)
def get_index() -> RetrievalIndex:
    """Process-wide singleton so Streamlit reruns don't rebuild/re-embed
    the whole corpus on every interaction."""
    return RetrievalIndex().build()
