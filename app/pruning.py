import re
from functools import lru_cache
from typing import Any

import numpy as np

from app.metrics import normalize_text

_STARTER_STOPWORDS = {
    "Who", "What", "When", "Where", "Which", "Why", "How",
    "The", "A", "An", "In", "On", "At", "To", "For", "Of",
    "Is", "Are", "Was", "Were", "Do", "Does", "Did", "Can", "Could",
}


def extract_entities(text: str) -> set[str]:
    """Extract capitalized entity tokens (ignoring common sentence starters) and numbers."""
    words = text.split()
    caps = set()
    for idx, w in enumerate(words):
        clean = w.strip("?.,!\"'():;")
        if not clean or not clean[0].isupper():
            continue
        if idx == 0 and clean in _STARTER_STOPWORDS:
            continue
        caps.add(clean)
    nums = set(re.findall(r"\d+(?:\.\d+)?", text))
    return caps | nums


def split_sentences(text: str) -> list[str]:
    """Split context text into non-empty sentences."""
    if not text.strip():
        return []
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p.strip()]


@lru_cache(maxsize=1)
def get_embedder():
    """Lazy-load all-MiniLM-L6-v2 once per process."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("all-MiniLM-L6-v2")


def sentence_scores(query_text: str, sentences: list[str]) -> np.ndarray:
    """Compute cosine similarity between query_text and each sentence."""
    if not sentences:
        return np.array([], dtype="float32")
    emb = get_embedder()
    q_vec = emb.encode([query_text], normalize_embeddings=True)
    s_vecs = emb.encode(sentences, normalize_embeddings=True)
    return (s_vecs @ q_vec.T).ravel()


def _lexical_scores(query_text: str, sentences: list[str]) -> np.ndarray:
    q_tokens = set(normalize_text(query_text).split())
    q_entities = extract_entities(query_text)
    scores = []
    for sent in sentences:
        s_tokens = set(normalize_text(sent).split())
        overlap = len(s_tokens & q_tokens) / max(1, len(q_tokens))
        ent_overlap = len(extract_entities(sent) & q_entities) * 0.35
        scores.append(overlap + ent_overlap)
    return np.array(scores, dtype="float32")


def prune_context(
    question: str,
    context: str,
    keep_ratio: float = 0.5,
    hops: int = 2,
    use_embeddings: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Question-aware 2-hop sentence pruning.

    Pass 1 ranks sentences by similarity to the question.
    Pass 2 re-scores using (question + top sentence) to pull in multi-hop bridging facts.
    """
    sentences = split_sentences(context)
    if len(sentences) <= 2 or keep_ratio >= 0.99:
        return context, {
            "raw_sentences": len(sentences),
            "kept_sentences": len(sentences),
            "pruned_ratio": 1.0,
            "pruner_backend": "none",
        }

    backend = "minilm-2hop"
    try:
        scores = sentence_scores(question, sentences) if use_embeddings else _lexical_scores(question, sentences)
    except Exception:
        scores = _lexical_scores(question, sentences)
        backend = "lexical-2hop"

    k = max(2, round(len(sentences) * keep_ratio))
    ranked = np.argsort(-scores).tolist()
    chosen = set(ranked[:k])

    if hops >= 2 and len(chosen) < len(sentences):
        best_sentence = sentences[int(np.argmax(scores))]
        hop2_query = f"{question} {best_sentence}"
        scores_2 = (
            sentence_scores(hop2_query, sentences)
            if backend == "minilm-2hop"
            else _lexical_scores(hop2_query, sentences)
        )
        ranked_2 = [i for i in np.argsort(-scores_2).tolist() if i not in chosen]
        chosen |= set(ranked_2[: max(1, k // 2)])

    kept_text = " ".join(sentences[i] for i in sorted(chosen))
    return kept_text, {
        "raw_sentences": len(sentences),
        "kept_sentences": len(chosen),
        "pruned_ratio": round(len(chosen) / len(sentences), 3),
        "pruner_backend": backend,
    }
