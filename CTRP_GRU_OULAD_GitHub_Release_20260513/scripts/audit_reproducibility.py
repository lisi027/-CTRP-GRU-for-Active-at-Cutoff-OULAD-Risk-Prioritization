from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from train_sequence_model import load_data, split_indices


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = PROJECT_ROOT / "experiments" / "results"
CONFIG_DIR = PROJECT_ROOT / "experiments" / "configs"
LOG_DIR = PROJECT_ROOT / "experiments" / "logs"
SEQ_DIR = PROJECT_ROOT / "data" / "processed" / "sequence"
FIG_DIR = PROJECT_ROOT / "docs" / "paper_assets" / "figures"

REQUIRED_RESULTS = [
    "baseline_active_binary_summary.csv",
    "sequence_gru_active_summary.csv",
    "sequence_lstm_active_summary.csv",
    "curriculum_gru_active_summary.csv",
    "calibration_sequence_summary.csv",
    "sequence_gru_focal_week04_summary.csv",
    "sequence_gru_ce_brier_week04_summary.csv",
    "calibration_focal_week04_summary.csv",
    "calibration_ce_brier_week04_summary.csv",
    "hgb_active_summary.csv",
    "sequence_tcn_active_summary.csv",
    "sequence_transformer_active_summary.csv",
    "robustness_model_seed_metrics.csv",
    "robustness_model_summary.csv",
    "robustness_paired_comparisons.csv",
]


def audit_files() -> list[str]:
    issues = []
    for name in REQUIRED_RESULTS:
        if not (RESULT_DIR / name).exists():
            issues.append(f"missing_result:{name}")
    for name in [
        "DATA005_build_sequence_features_active_20260511.log",
        "SEQMATRIX001_gru_active_20260511.log",
        "SEQMATRIX002_lstm_active_20260511.log",
        "CURRMATRIX001_gru_curriculum_active_20260511.log",
        "SUMMARY006_calibration_all_20260511.log",
    ]:
        if not (LOG_DIR / name).exists():
            issues.append(f"missing_log:{name}")
    return issues


def audit_sequence_splits() -> list[str]:
    issues = []
    for window in ["week04", "week08", "week12", "week16"]:
        _, metadata, _ = load_data(window)
        for seed in [100, 42, 2026]:
            train_idx, valid_idx, test_idx = split_indices(metadata, seed)
            train_ids = set(metadata.iloc[train_idx]["id_student"].astype(int))
            valid_ids = set(metadata.iloc[valid_idx]["id_student"].astype(int))
            test_ids = set(metadata.iloc[test_idx]["id_student"].astype(int))
            if train_ids & valid_ids:
                issues.append(f"split_leakage:{window}:seed{seed}:train_valid")
            if train_ids & test_ids:
                issues.append(f"split_leakage:{window}:seed{seed}:train_test")
            if valid_ids & test_ids:
                issues.append(f"split_leakage:{window}:seed{seed}:valid_test")
    return issues


def audit_active_rows() -> list[str]:
    issues = []
    expected = {
        "week04": 27522,
        "week08": 26513,
        "week12": 25720,
        "week16": 24930,
    }
    for window, rows in expected.items():
        metadata_path = SEQ_DIR / f"sequence_{window}_active_metadata.csv"
        if not metadata_path.exists():
            issues.append(f"missing_sequence_metadata:{window}")
            continue
        actual = len(pd.read_csv(metadata_path))
        if actual != rows:
            issues.append(f"active_row_mismatch:{window}:expected{rows}:actual{actual}")
    return issues


def audit_experiment_artifacts() -> list[str]:
    issues = []
    patterns = [
        "HGB*.json",
        "GRU*.json",
        "LSTM*.json",
        "TCN*.json",
        "TRF*.json",
        "CURR*_active_*.json",
        "FOCAL*.json",
        "CEBRIER*.json",
    ]
    for pattern in patterns:
        for result_path in RESULT_DIR.glob(pattern):
            exp_id = result_path.stem
            if not (CONFIG_DIR / f"{exp_id}.json").exists():
                issues.append(f"missing_config:{exp_id}")
            result = json.loads(result_path.read_text(encoding="utf-8"))
            model_path = result.get("model_path")
            if model_path and not (PROJECT_ROOT / model_path).exists():
                issues.append(f"missing_model:{exp_id}:{model_path}")
    return issues


def audit_figure_assets() -> list[str]:
    issues = []
    if not FIG_DIR.exists():
        return ["missing_figure_dir"]
    figures = sorted(FIG_DIR.glob("figure_*.svg"))
    if len(figures) < 10:
        issues.append(f"insufficient_figures:expected_at_least_10:actual{len(figures)}")
    if not (FIG_DIR / "figure_manifest.md").exists():
        issues.append("missing_figure_manifest")
    return issues


def main() -> None:
    issues = []
    issues.extend(audit_files())
    issues.extend(audit_sequence_splits())
    issues.extend(audit_active_rows())
    issues.extend(audit_experiment_artifacts())
    issues.extend(audit_figure_assets())
    payload = {
        "status": "passed" if not issues else "failed",
        "issue_count": len(issues),
        "issues": issues,
    }
    print(json.dumps(payload, indent=2))
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
