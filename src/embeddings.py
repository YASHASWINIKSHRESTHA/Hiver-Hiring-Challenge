"""
Thin wrapper around the OpenAI embeddings endpoint with a persistent local
cache.

Why cache: the RAG corpus (120 past tickets + 16 policy facts) is static
between dataset rebuilds, so re-embedding it on every Streamlit rerun would
be slow and burn API credits for no benefit. We hash (model, text) -> vector
and persist to disk; only genuinely new/changed text triggers an API call.
"""
from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import numpy as np
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_random_exponential

from src.config import DATA_DIR, SETTINGS

CACHE_PATH = DATA_DIR / "embeddings_cache.pkl"


def _client() -> OpenAI:
    if not SETTINGS.api_key_configured:
        raise RuntimeError(
            "No OpenAI API key configured. Copy .env.example to .env and set "
            "OPENAI_API_KEY (see README 'Setup')."
        )
    return OpenAI(api_key=SETTINGS.openai_api_key)


def _cache_key(model: str, text: str) -> str:
    return hashlib.sha256(f"{model}::{text}".encode("utf-8")).hexdigest()


class EmbeddingCache:
    def __init__(self, path: Path = CACHE_PATH):
        self.path = path
        self._store: dict[str, list[float]] = {}
        if self.path.exists():
            with self.path.open("rb") as f:
                self._store = pickle.load(f)

    def get(self, model: str, text: str) -> list[float] | None:
        return self._store.get(_cache_key(model, text))

    def set(self, model: str, text: str, vector: list[float]) -> None:
        self._store[_cache_key(model, text)] = vector

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("wb") as f:
            pickle.dump(self._store, f)


@retry(wait=wait_random_exponential(min=1, max=20), stop=stop_after_attempt(5))
def _embed_batch_raw(texts: list[str], model: str) -> list[list[float]]:
    client = _client()
    response = client.embeddings.create(model=model, input=texts)
    return [item.embedding for item in response.data]


def embed_texts(texts: list[str], model: str | None = None, cache: EmbeddingCache | None = None) -> np.ndarray:
    """Embed a list of texts, using and updating the on-disk cache."""
    model = model or SETTINGS.embedding_model
    owns_cache = cache is None
    cache = cache or EmbeddingCache()

    vectors: list[list[float] | None] = [cache.get(model, t) for t in texts]
    missing_idx = [i for i, v in enumerate(vectors) if v is None]

    if missing_idx:
        missing_texts = [texts[i] for i in missing_idx]
        # Batch in chunks to stay well under request size limits.
        chunk_size = 96
        for start in range(0, len(missing_texts), chunk_size):
            chunk = missing_texts[start : start + chunk_size]
            embedded = _embed_batch_raw(chunk, model)
            for j, vec in enumerate(embedded):
                idx = missing_idx[start + j]
                vectors[idx] = vec
                cache.set(model, texts[idx], vec)
        if owns_cache:
            cache.save()

    return np.array(vectors, dtype=np.float32)


def embed_query(text: str, model: str | None = None) -> np.ndarray:
    return embed_texts([text], model=model)[0]
