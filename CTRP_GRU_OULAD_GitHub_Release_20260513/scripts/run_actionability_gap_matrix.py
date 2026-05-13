from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from smoke_actionability_gap import active_mask_at_cutoff, top_budget_metrics
from train_baseline import build_split, make_features, make_pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULT_DIR = PROJECT_ROOT / "experiments" / "results"
ASSET_DIR = PROJECT_ROOT / "docs" / "paper_assets"
LOG_DIR = PROJECT_ROOT / "experiments" / "logs"

SEEDS = [100, 42, 2026]
WINDOWS = ["week04", "week08", "week12", "week16"]
MODEL = "hist_gradient_boosting"
TOP_FRACTION = 0.10


def save_markdown_table(df: pd.DataFrame, path: Path) -> None:
    columns = list(df.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in df.iterrows():
        values = []
        for col in columns:
            value = row[col]
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_one(window: str, seed: int) -> dict[str, float | int | str]:
    df = pd.read_csv(PROCESSED_DIR / f"features_{window}.csv")
    active_mask = active_mask_at_cutoff(df, window)
    y = df["at_risk"].astype(int).to_numpy()
    x, categorical_cols, numeric_cols = make_features(df)
    train_idx, _, test_idx = build_split(df, seed, 10)

    pipeline = make_pipeline(MODEL, seed, categorical_cols, numeric_cols)
    pipeline.fit(x.iloc[train_idx], y[train_idx])
    scores = pipeline.predict_proba(x.iloc[test_idx])[:, 1]

    y_test = y[test_idx]
    active_test = active_mask.iloc[test_idx].to_numpy()
    budget = int(np.ceil(TOP_FRACTION * active_test.sum()))
    unrestricted = top_budget_metrics(y_test, active_test, scores, budget, active_constrained=False)
    active_constrained = top_budget_metrics(y_test, active_test, scores, budget, active_constrained=True)
    return {
        "model": MODEL,
        "window": window,
        "seed": seed,
        "test_rows_all_enrolled": int(len(test_idx)),
        "test_rows_active_at_cutoff": int(active_test.sum()),
        "test_inactive_at_cutoff": int((~active_test).sum()),
        "budget_top_10pct_active": budget,
        "unrestricted_reachability_rate": unrestricted["reachability_rate"],
        "unrestricted_inactive_slots": unrestricted["inactive_slots"],
        "unrestricted_actionable_precision": unrestricted["actionable_precision"],
        "active_constrained_reachability_rate": active_constrained["reachability_rate"],
        "active_constrained_inactive_slots": active_constrained["inactive_slots"],
        "active_constrained_actionable_precision": active_constrained["actionable_precision"],
        "actionable_precision_gain": float(
            active_constrained["actionable_precision"] - unrestricted["actionable_precision"]
        ),
        "inactive_slot_reduction": int(
            unrestricted["inactive_slots"] - active_constrained["inactive_slots"]
        ),
    }


def main() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    per_seed_path = RESULT_DIR / "actionability_gap_hgb_per_seed.csv"
    summary_path = RESULT_DIR / "actionability_gap_hgb_summary.csv"
    asset_csv_path = ASSET_DIR / "table_actionability_gap_hgb.csv"
    asset_md_path = ASSET_DIR / "table_actionability_gap_hgb.md"
    log_path = LOG_DIR / "ACTIONGAP001_hgb_actionability_gap_20260512.log"
    for path in [per_seed_path, summary_path, asset_csv_path, asset_md_path, log_path]:
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing file: {path}")

    rows = [run_one(window, seed) for window in WINDOWS for seed in SEEDS]
    per_seed = pd.DataFrame(rows)
    summary = (
        per_seed.groupby(["model", "window"], as_index=False)
        .agg(
            test_rows_all_enrolled_mean=("test_rows_all_enrolled", "mean"),
            test_rows_active_at_cutoff_mean=("test_rows_active_at_cutoff", "mean"),
            test_inactive_at_cutoff_mean=("test_inactive_at_cutoff", "mean"),
            budget_top_10pct_active_mean=("budget_top_10pct_active", "mean"),
            unrestricted_reachability_rate_mean=("unrestricted_reachability_rate", "mean"),
            unrestricted_inactive_slots_mean=("unrestricted_inactive_slots", "mean"),
            unrestricted_actionable_precision_mean=("unrestricted_actionable_precision", "mean"),
            active_constrained_actionable_precision_mean=("active_constrained_actionable_precision", "mean"),
            actionable_precision_gain_mean=("actionable_precision_gain", "mean"),
            actionable_precision_gain_std=("actionable_precision_gain", "std"),
            inactive_slot_reduction_mean=("inactive_slot_reduction", "mean"),
        )
    )

    per_seed.to_csv(per_seed_path, index=False)
    summary.to_csv(summary_path, index=False)
    compact = summary[
        [
            "window",
            "unrestricted_reachability_rate_mean",
            "unrestricted_actionable_precision_mean",
            "active_constrained_actionable_precision_mean",
            "actionable_precision_gain_mean",
            "inactive_slot_reduction_mean",
        ]
    ].copy()
    compact["window"] = compact["window"].str.replace("week", "Week ", regex=False)
    compact.to_csv(asset_csv_path, index=False)
    save_markdown_table(compact, asset_md_path)

    payload = {
        "status": "completed",
        "purpose": "Full HGB actionability-gap analysis after positive smoke test.",
        "model": MODEL,
        "windows": WINDOWS,
        "seeds": SEEDS,
        "top_fraction_of_active_test": TOP_FRACTION,
        "outputs": [
            str(per_seed_path.relative_to(PROJECT_ROOT)),
            str(summary_path.relative_to(PROJECT_ROOT)),
            str(asset_csv_path.relative_to(PROJECT_ROOT)),
            str(asset_md_path.relative_to(PROJECT_ROOT)),
        ],
        "summary": compact.to_dict(orient="records"),
    }
    log_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
