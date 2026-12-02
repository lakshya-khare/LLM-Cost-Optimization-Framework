import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare HotpotQA evaluation split.")
    parser.add_argument("--count", type=int, default=400, help="Number of questions to sample.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("hotpot_qa", "distractor", split="validation")
    random.seed(args.seed)
    indices = random.sample(range(len(ds)), min(args.count, len(ds)))

    rows = []
    for idx in indices:
        ex = ds[idx]
        sents = [s.strip() for para in ex["context"]["sentences"] for s in para if s.strip()]
        rows.append(
            {
                "id": idx,
                "question": ex["question"],
                "sentences": sents,
                "answer": ex["answer"],
            }
        )

    out_path = DATA_DIR / "eval_set.json"
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Saved {len(rows)} questions to {out_path}")


if __name__ == "__main__":
    main()
