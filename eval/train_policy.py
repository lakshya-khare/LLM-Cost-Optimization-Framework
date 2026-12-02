import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier

from app.policy import CONFIG_NAMES, extract_features

BASE_DIR = Path(__file__).resolve().parent.parent


def boot_ci(values: list[float], n_boot: int = 2000, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    arr = np.array(values, dtype="float64")
    means = [float(rng.choice(arr, size=len(arr), replace=True).mean()) for _ in range(n_boot)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def evaluate_policy_on_split(
    models: dict[str, Any],
    order: list[str],
    X: np.ndarray,
    rows: list[dict[str, Any]],
    tau: float,
) -> dict[str, Any]:
    f1s, tokens, costs = [], [], []
    chosen_counts: dict[str, int] = {}

    for x, row in zip(X, rows):
        picked = "strong_1.0"
        for cfg in order:
            probs = models[cfg].predict_proba([x])[0]
            p_succ = float(probs[1]) if len(probs) > 1 else float(probs[0])
            if p_succ >= tau:
                picked = cfg
                break
        chosen_counts[picked] = chosen_counts.get(picked, 0) + 1
        f1s.append(row[picked]["f1"])
        tokens.append(row[picked]["total_tokens"])
        costs.append(row[picked]["cost"])

    return {
        "tau": tau,
        "mean_f1": round(float(np.mean(f1s)), 4),
        "f1_ci": boot_ci(f1s),
        "mean_tokens": round(float(np.mean(tokens)), 2),
        "tokens_ci": boot_ci(tokens),
        "mean_cost": round(float(np.mean(costs)), 8),
        "chosen_counts": chosen_counts,
    }


def main() -> None:
    grid_path = BASE_DIR / "results" / "grid.json"
    grid = json.loads(grid_path.read_text(encoding="utf-8"))
    n = len(grid)
    if n < 10:
        raise RuntimeError(f"Need at least 10 rows in grid.json, found {n}")

    # 60% train, 15% validation, 25% test (for 400 -> 240 / 60 / 100)
    n_train = max(4, int(n * 0.60))
    n_val = max(2, int(n * 0.15))
    train_rows = grid[:n_train]
    val_rows = grid[n_train : n_train + n_val]
    test_rows = grid[n_train + n_val :]

    print("Extracting features...")
    X_train = np.vstack([extract_features(r["question"], r["sentences"]) for r in train_rows])
    X_val = np.vstack([extract_features(r["question"], r["sentences"]) for r in val_rows])
    X_test = np.vstack([extract_features(r["question"], r["sentences"]) for r in test_rows])

    models: dict[str, Any] = {}
    for cfg in CONFIG_NAMES:
        y = [int(r[cfg]["f1"] >= 0.5) for r in train_rows]
        clf = (
            GradientBoostingClassifier(random_state=42)
            if len(set(y)) > 1
            else DummyClassifier(strategy="most_frequent")
        )
        models[cfg] = clf.fit(X_train, y)

    # Order configs cheapest-first by mean total tokens (works even when price=0)
    mean_tokens = {c: float(np.mean([r[c]["total_tokens"] for r in train_rows])) for c in CONFIG_NAMES}
    order = sorted(CONFIG_NAMES, key=mean_tokens.get)  # type: ignore[arg-type]

    policy_path = BASE_DIR / "results" / "policy.joblib"
    joblib.dump({"models": models, "order": order}, policy_path)
    print(f"Saved trained policy to {policy_path} (order: {order})")

    # Sweep tau on validation
    val_curve = []
    for tau in np.round(np.arange(0.45, 0.96, 0.05), 2):
        val_curve.append(evaluate_policy_on_split(models, order, X_val, val_rows, float(tau)))

    base_val_f1 = float(np.mean([r["strong_1.0"]["f1"] for r in val_rows]))
    # Pick lowest-token tau retaining >= 93% of baseline F1 (or highest F1 if none)
    eligible = [v for v in val_curve if v["mean_f1"] >= 0.93 * base_val_f1]
    best_val = min(eligible, key=lambda v: v["mean_tokens"]) if eligible else max(val_curve, key=lambda v: v["mean_f1"])

    test_res = evaluate_policy_on_split(models, order, X_test, test_rows, best_val["tau"])
    fixed_test = {
        cfg: {
            "mean_f1": round(float(np.mean([r[cfg]["f1"] for r in test_rows])), 4),
            "mean_tokens": round(float(np.mean([r[cfg]["total_tokens"] for r in test_rows])), 2),
        }
        for cfg in CONFIG_NAMES
    }

    summary = {
        "best_tau": best_val["tau"],
        "val_curve": val_curve,
        "test_policy": test_res,
        "test_fixed_configs": fixed_test,
    }
    eval_out = BASE_DIR / "results" / "policy_eval.json"
    eval_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Best tau={best_val['tau']} | Test F1={test_res['mean_f1']} | Test Tokens={test_res['mean_tokens']}")


if __name__ == "__main__":
    main()
