from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CALIBRATION_DIR = PROJECT_ROOT / "experiments" / "results" / "calibration"
RESULT_DIR = PROJECT_ROOT / "experiments" / "results"

METRICS = [
    "nll",
    "brier",
    "binary_ece",
    "macro_f1",
    "roc_auc",
    "pr_auc",
    "at_risk_recall",
    "top_10pct_precision",
    "top_10pct_recall",
    "top_20pct_precision",
    "top_20pct_recall",
    "mean_entropy",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pattern", default="*_calibration.json")
    parser.add_argument("--output", default="calibration_summary.csv")
    return parser.parse_args()


def model_label(payload: dict) -> str:
    if payload["source_task"] == "binary_active_at_cutoff_curriculum":
        return f"curriculum_{payload['model']}"
    return payload["model"]


def mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0


def main() -> None:
    args = parse_args()
    out_path = RESULT_DIR / args.output
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite summary: {out_path}")

    grouped = defaultdict(list)
    for path in sorted(CALIBRATION_DIR.glob(args.pattern)):
        payload = json.loads(path.read_text(encoding="utf-8"))
        grouped[(model_label(payload), payload["window"])].append(payload)

    order = {"week04": 4, "week08": 8, "week12": 12, "week16": 16}
    rows = []
    for (model, window), items in sorted(grouped.items(), key=lambda x: (x[0][0], order.get(x[0][1], 999))):
        row = {
            "model": model,
            "window": window,
            "n_seeds": len(items),
            "experiment_ids": ";".join(item["experiment_id"] for item in items),
        }
        temperatures = [item["temperature"] for item in items]
        row["temperature_mean"], row["temperature_std"] = mean_std(temperatures)
        for metric in METRICS:
            uncal_values = [item["test"]["uncalibrated"][metric] for item in items]
            cal_values = [item["test"]["temperature_scaled"][metric] for item in items]
            uncal_mean, uncal_std = mean_std(uncal_values)
            cal_mean, cal_std = mean_std(cal_values)
            diff_mean, diff_std = mean_std([c - u for c, u in zip(cal_values, uncal_values)])
            row[f"uncal_{metric}_mean"] = uncal_mean
            row[f"uncal_{metric}_std"] = uncal_std
            row[f"cal_{metric}_mean"] = cal_mean
            row[f"cal_{metric}_std"] = cal_std
            row[f"diff_{metric}_mean"] = diff_mean
            row[f"diff_{metric}_std"] = diff_std
        rows.append(row)

    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {out_path}")
    for row in rows:
        print(
            f"{row['model']:15s} {row['window']:6s} "
            f"ECE {row['uncal_binary_ece_mean']:.4f}->{row['cal_binary_ece_mean']:.4f} "
            f"diff={row['diff_binary_ece_mean']:+.4f}; "
            f"Brier {row['uncal_brier_mean']:.4f}->{row['cal_brier_mean']:.4f}; "
            f"NLL {row['uncal_nll_mean']:.4f}->{row['cal_nll_mean']:.4f}; "
            f"Top10P {row['cal_top_10pct_precision_mean']:.4f}"
        )


if __name__ == "__main__":
    main()

