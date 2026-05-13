from __future__ import annotations

import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "experiments" / "configs"
RESULT_DIR = PROJECT_ROOT / "experiments" / "results"
PAPER_DIR = PROJECT_ROOT / "docs" / "paper_assets"

METRICS = ["macro_f1", "roc_auc", "at_risk_recall", "pr_auc", "weighted_f1", "accuracy"]
WINDOW_ORDER = {"week04": 4, "week08": 8, "week12": 12, "week16": 16}
MODEL_ORDER = {
    "LR": 1,
    "RF": 2,
    "HGB": 3,
    "LSTM": 4,
    "TCN": 5,
    "Transformer": 6,
    "GRU": 7,
    "CTRP-GRU": 8,
}


def model_label(experiment_id: str, config: dict) -> str | None:
    if experiment_id.startswith("ACTR"):
        if config["model"] == "logreg":
            return "LR"
        if config["model"] == "random_forest":
            return "RF"
    if experiment_id.startswith("HGB"):
        return "HGB"
    if experiment_id.startswith("GRU"):
        return "GRU"
    if experiment_id.startswith("LSTM"):
        return "LSTM"
    if experiment_id.startswith("TCN"):
        return "TCN"
    if experiment_id.startswith("TRF"):
        return "Transformer"
    if experiment_id.startswith("CURR") and "smoke" not in experiment_id:
        return "CTRP-GRU"
    return None


def mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return float(arr.mean()), std


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator, n_boot: int = 20000) -> tuple[float, float]:
    if len(values) == 0:
        return float("nan"), float("nan")
    draws = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def sign_flip_pvalue(diffs: np.ndarray) -> float:
    if len(diffs) == 0:
        return float("nan")
    observed = abs(float(diffs.mean()))
    count = 0
    total = 0
    for signs in itertools.product([-1.0, 1.0], repeat=len(diffs)):
        signed_mean = abs(float((diffs * np.asarray(signs)).mean()))
        if signed_mean >= observed - 1e-12:
            count += 1
        total += 1
    return float(count / total)


def write_csv(path: Path, rows: list[dict]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    if not rows:
        raise ValueError(f"No rows to write for {path}")
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(rows: list[dict], columns: list[str]) -> str:
    lines = []
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("| " + " | ".join(["---"] * len(columns)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(col, "")) for col in columns) + " |")
    return "\n".join(lines) + "\n"


def collect_rows() -> list[dict]:
    rows = []
    for result_path in sorted(RESULT_DIR.glob("*.json")):
        result = json.loads(result_path.read_text(encoding="utf-8"))
        experiment_id = result.get("experiment_id")
        if not experiment_id or "metrics" not in result or "test" not in result["metrics"]:
            continue
        config_path = CONFIG_DIR / f"{experiment_id}.json"
        if not config_path.exists():
            continue
        config = json.loads(config_path.read_text(encoding="utf-8"))
        label = model_label(experiment_id, config)
        if label is None:
            continue
        window = config.get("window", config.get("target_window"))
        if window not in WINDOW_ORDER:
            continue
        test = result["metrics"]["test"]
        row = {
            "experiment_id": experiment_id,
            "model": label,
            "window": window,
            "seed": int(config["seed"]),
        }
        for metric in METRICS:
            row[metric] = float(test[metric])
        rows.append(row)
    return rows


def make_summary(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["model"], row["window"])].append(row)
    out = []
    for (model, window), runs in sorted(
        grouped.items(), key=lambda item: (WINDOW_ORDER[item[0][1]], MODEL_ORDER[item[0][0]])
    ):
        item = {"model": model, "window": window, "n_seeds": len(runs)}
        for metric in METRICS:
            mean, std = mean_std([r[metric] for r in runs])
            item[f"{metric}_mean"] = mean
            item[f"{metric}_std"] = std
        out.append(item)
    return out


def paired_comparisons(rows: list[dict]) -> list[dict]:
    by_key = {(r["model"], r["window"], r["seed"]): r for r in rows}
    comparisons = []
    for window in ["week04", "week08", "week12", "week16"]:
        comparisons.extend(
            [
                ("HGB", "RF", window),
                ("GRU", "RF", window),
                ("GRU", "HGB", window),
                ("GRU", "LSTM", window),
                ("GRU", "TCN", window),
                ("GRU", "Transformer", window),
            ]
        )
    for window in ["week04", "week08", "week12"]:
        comparisons.extend(
            [
                ("CTRP-GRU", "GRU", window),
                ("CTRP-GRU", "HGB", window),
                ("CTRP-GRU", "TCN", window),
                ("CTRP-GRU", "Transformer", window),
            ]
        )

    rng = np.random.default_rng(20260511)
    out = []
    seen = set()
    for model_a, model_b, window in comparisons:
        key = (model_a, model_b, window)
        if key in seen:
            continue
        seen.add(key)
        seeds = sorted(
            {
                seed
                for _, w, seed in by_key
                if w == window and (model_a, window, seed) in by_key and (model_b, window, seed) in by_key
            }
        )
        if not seeds:
            continue
        for metric in ["macro_f1", "roc_auc", "at_risk_recall"]:
            diffs = np.asarray(
                [
                    by_key[(model_a, window, seed)][metric] - by_key[(model_b, window, seed)][metric]
                    for seed in seeds
                ],
                dtype=float,
            )
            ci_low, ci_high = bootstrap_ci(diffs, rng)
            out.append(
                {
                    "model_a": model_a,
                    "model_b": model_b,
                    "comparison": f"{model_a} - {model_b}",
                    "window": window,
                    "metric": metric,
                    "n_pairs": len(seeds),
                    "seeds": ";".join(str(s) for s in seeds),
                    "mean_diff": float(diffs.mean()),
                    "std_diff": float(diffs.std(ddof=1)) if len(diffs) > 1 else 0.0,
                    "bootstrap_ci_low": ci_low,
                    "bootstrap_ci_high": ci_high,
                    "sign_flip_pvalue": sign_flip_pvalue(diffs),
                    "positive_pairs": int((diffs > 0).sum()),
                    "negative_pairs": int((diffs < 0).sum()),
                    "zero_pairs": int((diffs == 0).sum()),
                    "interpretation": (
                        "A better" if diffs.mean() > 0 else "B better" if diffs.mean() < 0 else "tie"
                    ),
                }
            )
    return out


def main() -> None:
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    rows = collect_rows()
    summary = make_summary(rows)
    paired = paired_comparisons(rows)

    write_csv(RESULT_DIR / "robustness_model_seed_metrics.csv", rows)
    write_csv(RESULT_DIR / "robustness_model_summary.csv", summary)
    write_csv(RESULT_DIR / "robustness_paired_comparisons.csv", paired)

    selected = [
        r
        for r in paired
        if (
            r["metric"] == "macro_f1"
            and (
                (r["model_a"], r["model_b"], r["window"])
                in {
                    ("CTRP-GRU", "GRU", "week04"),
                    ("CTRP-GRU", "HGB", "week04"),
                    ("CTRP-GRU", "TCN", "week04"),
                    ("CTRP-GRU", "Transformer", "week04"),
                    ("GRU", "HGB", "week08"),
                    ("GRU", "HGB", "week12"),
                    ("GRU", "HGB", "week16"),
                    ("GRU", "TCN", "week08"),
                    ("GRU", "Transformer", "week12"),
                }
            )
        )
    ]
    compact_rows = []
    for r in selected:
        compact_rows.append(
            {
                "Comparison": r["comparison"],
                "Window": r["window"],
                "Metric": r["metric"],
                "Mean diff": f"{r['mean_diff']:.4f}",
                "95% seed-bootstrap CI": f"[{r['bootstrap_ci_low']:.4f}, {r['bootstrap_ci_high']:.4f}]",
                "Sign-flip p": f"{r['sign_flip_pvalue']:.3f}",
                "Pairs": f"+{r['positive_pairs']}/-{r['negative_pairs']}/={r['zero_pairs']}",
            }
        )
    table_md = markdown_table(
        compact_rows,
        ["Comparison", "Window", "Metric", "Mean diff", "95% seed-bootstrap CI", "Sign-flip p", "Pairs"],
    )
    table_csv_path = PAPER_DIR / "table_robustness_paired.csv"
    table_md_path = PAPER_DIR / "table_robustness_paired.md"
    write_csv(table_csv_path, compact_rows)
    if table_md_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {table_md_path}")
    table_md_path.write_text(table_md, encoding="utf-8")

    print(f"Collected model-seed rows: {len(rows)}")
    print(f"Wrote robustness summaries to {RESULT_DIR}")
    print(f"Wrote paper robustness table to {table_md_path}")
    print(table_md)


if __name__ == "__main__":
    main()
