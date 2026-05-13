from __future__ import annotations

import csv
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = PROJECT_ROOT / "experiments" / "results"
CONFIG_DIR = PROJECT_ROOT / "experiments" / "configs"
METRICS = [
    "accuracy",
    "macro_f1",
    "weighted_f1",
    "roc_auc",
    "pr_auc",
    "at_risk_recall",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pattern", default="BL*.json")
    parser.add_argument("--output", default="baseline_binary_summary.csv")
    return parser.parse_args()


def mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0


def main() -> None:
    args = parse_args()
    summary_path = RESULT_DIR / args.output
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for result_path in sorted(RESULT_DIR.glob(args.pattern)):
        result = json.loads(result_path.read_text(encoding="utf-8"))
        config = json.loads((CONFIG_DIR / f"{result['experiment_id']}.json").read_text(encoding="utf-8"))
        grouped[(config["model"], config["window"])].append(
            {
                "experiment_id": result["experiment_id"],
                "seed": config["seed"],
                "valid": result["metrics"]["valid"],
                "test": result["metrics"]["test"],
            }
        )

    rows = []
    order = {"week04": 4, "week08": 8, "week12": 12, "week16": 16, "full": 999}
    for (model, window), runs in sorted(grouped.items(), key=lambda x: (x[0][0], order[x[0][1]])):
        row = {
            "model": model,
            "window": window,
            "n_seeds": len(runs),
            "experiment_ids": ";".join(r["experiment_id"] for r in runs),
        }
        for split in ["valid", "test"]:
            for metric in METRICS:
                values = [r[split][metric] for r in runs if metric in r[split]]
                mean, std = mean_std(values)
                row[f"{split}_{metric}_mean"] = mean
                row[f"{split}_{metric}_std"] = std
        rows.append(row)

    if summary_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing summary: {summary_path}")
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {summary_path}")
    for row in rows:
        print(
            f"{row['model']:13s} {row['window']:6s} "
            f"test_macro_f1={row['test_macro_f1_mean']:.4f}±{row['test_macro_f1_std']:.4f} "
            f"test_auc={row['test_roc_auc_mean']:.4f}±{row['test_roc_auc_std']:.4f} "
            f"risk_recall={row['test_at_risk_recall_mean']:.4f}±{row['test_at_risk_recall_std']:.4f}"
        )


if __name__ == "__main__":
    main()
