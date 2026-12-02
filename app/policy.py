from pathlib import Path
from typing import Any

import joblib
import numpy as np

from app.pruning import get_embedder, sentence_scores, split_sentences

WH_WORDS = ["who", "what", "when", "where", "which", "why", "how"]
CONFIG_NAMES = [
    "cheap_0.3",
    "cheap_0.5",
    "cheap_1.0",
    "strong_0.3",
    "strong_0.5",
    "strong_1.0",
]
DEFAULT_POLICY_PATH = Path(__file__).resolve().parent.parent / "results" / "policy.joblib"


def extract_features(question: str, sentences: list[str]) -> np.ndarray:
    """Extract pre-LLM query & context features for the learned policy."""
    q_lower = question.lower().strip()
    if sentences:
        sc = sentence_scores(question, sentences)
        sc_sorted = np.sort(sc)
        sc_max = float(sc.max())
        sc_margin = float(sc_max - sc_sorted[-2]) if len(sc_sorted) >= 2 else 0.0
        sc_mean = float(sc.mean())
        total_words = sum(len(s.split()) for s in sentences)
    else:
        sc_max, sc_margin, sc_mean, total_words = 0.0, 0.0, 0.0, 0

    hand = [
        len(question.split()),
        len(sentences),
        total_words,
        sc_max,
        sc_margin,
        sc_mean,
        int(" and " in q_lower),
    ]
    hand.extend(int(q_lower.startswith(w)) for w in WH_WORDS)

    q_emb = get_embedder().encode([question], normalize_embeddings=True)[0]
    return np.concatenate([np.array(hand, dtype="float32"), q_emb])


class LearnedPolicy:
    """Selects the cheapest (model, keep_ratio) config with P(success) >= tau."""

    def __init__(self, policy_path: Path | str = DEFAULT_POLICY_PATH, tau: float = 0.8) -> None:
        self.policy_path = Path(policy_path)
        self.tau = tau
        self._bundle: dict[str, Any] | None = None
        if self.policy_path.exists():
            self._bundle = joblib.load(self.policy_path)

    @property
    def is_trained(self) -> bool:
        return self._bundle is not None

    def reload(self) -> bool:
        if self.policy_path.exists():
            self._bundle = joblib.load(self.policy_path)
            return True
        return False

    def choose_config(self, question: str, context: str) -> tuple[str, float | None]:
        """Return (config_name, predicted_p_success) or fallback 'strong_1.0'."""
        if not self._bundle:
            return "strong_1.0", None

        sentences = split_sentences(context)
        x = extract_features(question, sentences)
        models = self._bundle["models"]
        order = self._bundle["order"]

        for cfg in order:
            clf = models[cfg]
            probs = clf.predict_proba([x])[0]
            p_success = float(probs[1]) if len(probs) > 1 else float(probs[0])
            if p_success >= self.tau:
                return cfg, round(p_success, 4)

        return "strong_1.0", None
