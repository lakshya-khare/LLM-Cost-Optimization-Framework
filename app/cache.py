from dataclasses import dataclass

import faiss
import numpy as np

from app.pruning import extract_entities, get_embedder


@dataclass
class CacheEntry:
    question: str
    context_hash: str
    entities: set[str]
    answer: str
    model_name: str


class FAISSSemanticCache:
    """Vector semantic cache using FAISS IndexFlatIP + context hash + entity guard."""

    def __init__(self, threshold: float = 0.90, dim: int = 384) -> None:
        self.threshold = threshold
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self._entries: list[CacheEntry] = []

    def clear(self) -> None:
        self.index = faiss.IndexFlatIP(self.dim)
        self._entries.clear()

    def size(self) -> int:
        return len(self._entries)

    def _embed(self, text: str) -> np.ndarray:
        vec = get_embedder().encode([text], normalize_embeddings=True)
        return np.array(vec, dtype="float32")

    def get(self, question: str, context_hash: str) -> tuple[CacheEntry, float] | None:
        if self.index.ntotal == 0:
            return None

        q_entities = extract_entities(question)
        k = min(5, self.index.ntotal)
        scores, ids = self.index.search(self._embed(question), k)

        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue
            if float(score) < self.threshold:
                break
            entry = self._entries[int(idx)]
            if entry.context_hash == context_hash and entry.entities == q_entities:
                return entry, round(float(score), 4)

        return None

    def get_partial(
        self, question: str, context_hash: str, min_similarity: float = 0.62
    ) -> tuple[CacheEntry, float] | None:
        """Find a semantically related prior Q&A when a full cache hit is blocked."""
        if self.index.ntotal == 0:
            return None

        k = min(5, self.index.ntotal)
        scores, ids = self.index.search(self._embed(question), k)
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue
            if float(score) < min_similarity:
                break
            entry = self._entries[int(idx)]
            if entry.context_hash == context_hash:
                return entry, round(float(score), 4)
        return None

    def put(self, question: str, context_hash: str, answer: str, model_name: str) -> None:
        self.index.add(self._embed(question))
        self._entries.append(
            CacheEntry(
                question=question,
                context_hash=context_hash,
                entities=extract_entities(question),
                answer=answer,
                model_name=model_name,
            )
        )
