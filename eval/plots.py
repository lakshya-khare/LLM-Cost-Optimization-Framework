import json
from pathlib import Path

import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent


def main() -> None:
    eval_path = BASE_DIR / "results" / "policy_eval.json"
    if not eval_path.exists():
        raise RuntimeError("Run eval/train_policy.py first to generate results/policy_eval.json")

    data = json.loads(eval_path.read_text(encoding="utf-8"))
    plots_dir = BASE_DIR / "results" / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Tokens vs F1 Frontier Plot
    plt.figure(figsize=(8, 5))
    fixed = data["test_fixed_configs"]
    for cfg, stats in fixed.items():
        plt.scatter(stats["mean_tokens"], stats["mean_f1"], s=70, label=cfg)
        plt.annotate(cfg, (stats["mean_tokens"], stats["mean_f1"]), xytext=(5, 4), textcoords="offset points", fontsize=8)

    curve = data["val_curve"]
    xs = [c["mean_tokens"] for c in curve]
    ys = [c["mean_f1"] for c in curve]
    plt.plot(xs, ys, marker="o", linewidth=2, color="#0A84FF", label="Learned Policy (tau sweep)")

    tp = data["test_policy"]
    plt.scatter([tp["mean_tokens"]], [tp["mean_f1"]], s=140, marker="*", color="#30D158", zorder=5, label=f"Selected Policy (tau={data['best_tau']})")

    plt.title("Tokens vs. Answer Quality (F1) Frontier")
    plt.xlabel("Mean Total Tokens per Query")
    plt.ylabel("Mean Token F1")
    plt.grid(True, alpha=0.25)
    plt.legend(fontsize=8)
    plt.tight_layout()
    out_file = plots_dir / "frontier.png"
    plt.savefig(out_file, dpi=160)
    print(f"Saved {out_file}")


if __name__ == "__main__":
    main()
