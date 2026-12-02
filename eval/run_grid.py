import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from app.db import Database
from app.llm_client import call_chat_completion
from app.metrics import token_f1
from app.pruning import prune_context

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "results" / "llm_cache"
CONFIGS = [(m, r) for m in ("cheap", "strong") for r in (0.3, 0.5, 1.0)]


def cached_ask(model_cfg: dict[str, Any], question: str, context: str, sleep_sec: float = 0.0) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    prompt = (
        "Answer the question using the context. Reply with only the answer, a few words at most.\n\n"
        f"Context: {context}\n\nQuestion: {question}\nAnswer:"
    )
    key = hashlib.md5(f"{model_cfg['model_id']}|{prompt}".encode("utf-8")).hexdigest()
    cache_path = CACHE_DIR / f"{key}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    res = call_chat_completion(
        model_cfg=model_cfg,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=48,
    )
    cache_path.write_text(json.dumps(res), encoding="utf-8")
    if sleep_sec > 0:
        time.sleep(sleep_sec)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute 6-config results grid.")
    parser.add_argument("--limit", type=int, default=400, help="Max questions to run.")
    parser.add_argument("--sleep", type=float, default=0.3, help="Delay after uncached API calls.")
    args = parser.parse_args()

    db = Database()
    models = db.list_models(include_secret=True)
    if not models:
        raise RuntimeError("No saved models in SQLite. Add Primary and Cheap models in Settings first.")

    strong = next((m for m in models if m["is_default"]), models[0])
    cheap = next((m for m in models if m["role"] == "cheap" and m["id"] != strong["id"]), strong)

    eval_path = BASE_DIR / "data" / "eval_set.json"
    data = json.loads(eval_path.read_text(encoding="utf-8"))[: args.limit]
    grid = []

    for idx, ex in enumerate(data, 1):
        full_ctx = " ".join(ex["sentences"])
        row: dict[str, Any] = {"id": ex["id"], "question": ex["question"], "sentences": ex["sentences"]}
        for tier, ratio in CONFIGS:
            model_cfg = cheap if tier == "cheap" else strong
            if ratio >= 0.99:
                ctx = full_ctx
            else:
                ctx, _ = prune_context(ex["question"], full_ctx, keep_ratio=ratio, hops=2)
            out = cached_ask(model_cfg, ex["question"], ctx, sleep_sec=args.sleep)
            row[f"{tier}_{ratio}"] = {
                "f1": token_f1(out["answer"], ex["answer"]),
                "cost": out["cost_usd"],
                "in_tokens": out["prompt_tokens"],
                "out_tokens": out["completion_tokens"],
                "total_tokens": out["total_tokens"],
                "latency_ms": out["latency_ms"],
            }
        grid.append(row)
        if idx % 20 == 0 or idx == len(data):
            print(f"Processed {idx}/{len(data)} questions")

    out_path = BASE_DIR / "results" / "grid.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(grid, indent=2), encoding="utf-8")
    print(f"Saved grid to {out_path}")


if __name__ == "__main__":
    main()
