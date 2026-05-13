from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from build_sequence_features import (
    KEYS,
    assign_weekly_values,
    read_assessment_weekly,
    read_base,
    read_vle_weekly,
)
from smoke_actionability_gap import active_mask_at_cutoff, top_budget_metrics
from train_curriculum_sequence_model import (
    DESCENDING_STAGES,
    fit_global_transforms,
)
from train_sequence_model import (
    MODEL_DIR,
    PROJECT_ROOT,
    RESULT_DIR,
    SEQ_DIR,
    SequenceRiskModel,
    collect_predictions,
    load_data,
    make_loader,
    split_indices,
    static_features,
    transform_static,
)


ASSET_DIR = PROJECT_ROOT / "docs" / "paper_assets"
LOG_DIR = PROJECT_ROOT / "experiments" / "logs"
WINDOWS = {"week04": (28, 4)}
TOP_FRACTION = 0.10

MODEL_EXPERIMENTS = {
    "gru": {
        100: "GRU001_gru_binary_active_week04_seed100",
        42: "GRU002_gru_binary_active_week04_seed42",
        2026: "GRU003_gru_binary_active_week04_seed2026",
    },
    "ctrp_gru": {
        100: "CURR001_gru_curriculum_active_week04_seed100",
        42: "CURR002_gru_curriculum_active_week04_seed42",
        2026: "CURR003_gru_curriculum_active_week04_seed2026",
    },
}

MODEL_LABELS = {
    "gru": "GRU",
    "ctrp_gru": "CTRP-GRU",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate reachability-conditioned actionability gaps for saved sequence models."
    )
    parser.add_argument("--window", choices=sorted(WINDOWS), default="week04")
    parser.add_argument("--seeds", nargs="+", type=int, default=[100, 42, 2026])
    parser.add_argument("--models", nargs="+", choices=sorted(MODEL_EXPERIMENTS), default=["gru", "ctrp_gru"])
    parser.add_argument(
        "--output_stem",
        default="actionability_gap_sequence_week04",
        help="Stem for CSV/Markdown/log outputs. Existing outputs are never overwritten.",
    )
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def build_all_enrolled_sequence(window: str) -> tuple[np.ndarray, pd.DataFrame, list[str]]:
    cutoff, max_weeks = WINDOWS[window]
    base = read_base()
    vle_weekly, vle_cols = read_vle_weekly()
    submitted_weekly, due_weekly, assmt_cols = read_assessment_weekly()

    metadata = base.reset_index(drop=True)
    feature_names = ["week_index"] + vle_cols + assmt_cols
    tensor = np.zeros((len(metadata), max_weeks, len(feature_names)), dtype="float32")
    tensor[:, :, 0] = np.arange(1, max_weeks + 1, dtype="float32")[None, :]

    assign_weekly_values(
        tensor,
        metadata,
        vle_weekly,
        vle_cols,
        offset=1,
        max_weeks=max_weeks,
        join_keys=KEYS,
    )
    assign_weekly_values(
        tensor,
        metadata,
        submitted_weekly,
        [c for c in assmt_cols if c not in {"assmt_due_count", "assmt_due_weight"}],
        offset=1 + len(vle_cols),
        max_weeks=max_weeks,
        join_keys=KEYS,
    )
    due_offset = 1 + len(vle_cols) + len(assmt_cols) - 2
    assign_weekly_values(
        tensor,
        metadata,
        due_weekly,
        ["assmt_due_count", "assmt_due_weight"],
        offset=due_offset,
        max_weeks=max_weeks,
        join_keys=["code_module", "code_presentation"],
    )

    metadata_cols = [
        "record_id",
        "code_module",
        "code_presentation",
        "id_student",
        "gender",
        "region",
        "highest_education",
        "imd_band",
        "age_band",
        "num_of_prev_attempts",
        "studied_credits",
        "disability",
        "module_presentation_length",
        "date_registration",
        "date_unregistration",
        "final_result",
        "at_risk",
    ]
    return tensor, metadata[metadata_cols].copy(), feature_names


def active_payload(window: str, seed: int) -> dict[str, Any]:
    x_seq, metadata, feature_names = load_data(window)
    train_idx, valid_idx, test_idx = split_indices(metadata, seed)
    return {
        "x_seq": x_seq,
        "metadata": metadata,
        "feature_names": feature_names,
        "train_idx": train_idx,
        "valid_idx": valid_idx,
        "test_idx": test_idx,
    }


def baseline_static_transformer(active: dict[str, Any]) -> Any:
    x_static_raw, categorical_cols, numeric_cols = static_features(active["metadata"])
    _, transformer = transform_static(
        x_static_raw,
        categorical_cols,
        numeric_cols,
        active["train_idx"],
    )
    return transformer


def curriculum_static_transformer(window: str, seed: int) -> Any:
    stages = DESCENDING_STAGES[window]
    stage_payloads: dict[str, dict[str, Any]] = {}
    for stage_window in stages:
        x_seq, metadata, feature_names = load_data(stage_window)
        stage_payloads[stage_window] = {
            "x_seq": x_seq,
            "metadata": metadata,
            "feature_names": feature_names,
        }
    target_metadata = stage_payloads[window]["metadata"]
    target_train_idx, _, _ = split_indices(target_metadata, seed)
    target_train_ids = set(target_metadata.iloc[target_train_idx]["id_student"].astype(int).tolist())
    _, _, transformer, _ = fit_global_transforms(stage_payloads, window, target_train_ids)
    return transformer


def load_checkpoint(experiment_id: str) -> dict[str, Any]:
    path = MODEL_DIR / f"{experiment_id}.pt"
    if not path.exists():
        raise FileNotFoundError(path)
    return torch.load(path, map_location="cpu", weights_only=False)


def score_candidates(
    model_key: str,
    experiment_id: str,
    seed: int,
    window: str,
    all_x_seq: np.ndarray,
    all_metadata: pd.DataFrame,
    candidate_idx: np.ndarray,
    active: dict[str, Any],
    batch_size: int,
    device_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    checkpoint = load_checkpoint(experiment_id)
    config = checkpoint["config"]
    seq_mean = checkpoint["seq_mean"]
    seq_std = checkpoint["seq_std"]

    if model_key == "gru":
        transformer = baseline_static_transformer(active)
    elif model_key == "ctrp_gru":
        transformer = curriculum_static_transformer(window, seed)
    else:
        raise ValueError(f"Unsupported model: {model_key}")

    x_static_raw, _, _ = static_features(all_metadata)
    x_static_all = transformer.transform(x_static_raw).astype("float32")
    x_seq_all = ((all_x_seq - seq_mean) / seq_std).astype("float32")
    y_all = all_metadata["at_risk"].astype(int).to_numpy()

    device = torch.device(device_name)
    model = SequenceRiskModel(
        seq_dim=x_seq_all.shape[-1],
        static_dim=x_static_all.shape[-1],
        hidden_dim=int(config["hidden_dim"]),
        num_layers=int(config["num_layers"]),
        dropout=float(config["dropout"]),
        model_type=str(config["model"]),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    loader = make_loader(x_seq_all, x_static_all, y_all, candidate_idx, batch_size, shuffle=False)
    y_true, _, y_proba = collect_predictions(model, loader, device)
    return y_true, y_proba[:, 1]


def run_one(
    model_key: str,
    seed: int,
    window: str,
    all_x_seq: np.ndarray,
    all_metadata: pd.DataFrame,
    batch_size: int,
    device_name: str,
) -> dict[str, Any]:
    experiment_id = MODEL_EXPERIMENTS[model_key][seed]
    active = active_payload(window, seed)
    test_student_ids = set(active["metadata"].iloc[active["test_idx"]]["id_student"].astype(int).tolist())
    candidate_mask = all_metadata["id_student"].astype(int).isin(test_student_ids).to_numpy()
    candidate_idx = np.where(candidate_mask)[0]
    active_mask_all = active_mask_at_cutoff(all_metadata, window).to_numpy()
    active_candidate_count = int(active_mask_all[candidate_idx].sum())
    expected_active_test = int(len(active["test_idx"]))
    if active_candidate_count != expected_active_test:
        raise RuntimeError(
            f"Active candidate count mismatch for {experiment_id}: "
            f"{active_candidate_count} vs expected active test rows {expected_active_test}"
        )

    y_true, scores = score_candidates(
        model_key=model_key,
        experiment_id=experiment_id,
        seed=seed,
        window=window,
        all_x_seq=all_x_seq,
        all_metadata=all_metadata,
        candidate_idx=candidate_idx,
        active=active,
        batch_size=batch_size,
        device_name=device_name,
    )
    active_candidate_mask = active_mask_all[candidate_idx]
    budget = int(np.ceil(TOP_FRACTION * active_candidate_count))
    unrestricted = top_budget_metrics(
        y_true=y_true,
        active_mask=active_candidate_mask,
        scores=scores,
        budget=budget,
        active_constrained=False,
    )
    active_constrained = top_budget_metrics(
        y_true=y_true,
        active_mask=active_candidate_mask,
        scores=scores,
        budget=budget,
        active_constrained=True,
    )
    return {
        "model": MODEL_LABELS[model_key],
        "experiment_id": experiment_id,
        "window": window,
        "seed": seed,
        "candidate_pool_rule": "all enrolled records whose id_student belongs to the saved active-test fold",
        "test_rows_all_enrolled_candidates": int(len(candidate_idx)),
        "test_rows_active_at_cutoff": active_candidate_count,
        "test_inactive_at_cutoff": int((~active_candidate_mask).sum()),
        "budget_top_10pct_active": budget,
        "unrestricted_reachability_rate": unrestricted["reachability_rate"],
        "unrestricted_inactive_slots": unrestricted["inactive_slots"],
        "unrestricted_raw_at_risk_precision": unrestricted["raw_at_risk_precision"],
        "unrestricted_actionable_precision": unrestricted["actionable_precision"],
        "active_constrained_actionable_precision": active_constrained["actionable_precision"],
        "actionable_precision_gain": float(
            active_constrained["actionable_precision"] - unrestricted["actionable_precision"]
        ),
        "inactive_slot_reduction": int(
            unrestricted["inactive_slots"] - active_constrained["inactive_slots"]
        ),
    }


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


def main() -> None:
    args = parse_args()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    per_seed_path = RESULT_DIR / f"{args.output_stem}_per_seed.csv"
    summary_path = RESULT_DIR / f"{args.output_stem}_summary.csv"
    asset_csv_path = ASSET_DIR / f"table_{args.output_stem}.csv"
    asset_md_path = ASSET_DIR / f"table_{args.output_stem}.md"
    log_path = LOG_DIR / f"{args.output_stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    for path in [per_seed_path, summary_path, asset_csv_path, asset_md_path]:
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing file: {path}")

    all_x_seq, all_metadata, feature_names = build_all_enrolled_sequence(args.window)
    reference_feature_names = json.loads(
        (SEQ_DIR / f"sequence_{args.window}_active_feature_names.json").read_text(encoding="utf-8")
    )
    if feature_names != reference_feature_names:
        raise RuntimeError("All-enrolled sequence features do not match saved active sequence features.")

    rows = [
        run_one(
            model_key=model_key,
            seed=seed,
            window=args.window,
            all_x_seq=all_x_seq,
            all_metadata=all_metadata,
            batch_size=args.batch_size,
            device_name=args.device,
        )
        for model_key in args.models
        for seed in args.seeds
    ]
    per_seed = pd.DataFrame(rows)
    summary = (
        per_seed.groupby(["model", "window"], as_index=False)
        .agg(
            test_rows_all_enrolled_candidates_mean=("test_rows_all_enrolled_candidates", "mean"),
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
            "model",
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
        "purpose": "Targeted sequence-model actionability-gap analysis using saved active-at-cutoff models.",
        "window": args.window,
        "models": args.models,
        "seeds": args.seeds,
        "top_fraction_of_active_test": TOP_FRACTION,
        "candidate_pool_rule": "all enrolled records whose id_student belongs to each saved active-test fold",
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
