from __future__ import annotations

from pathlib import Path
from collections import defaultdict
import json
import re

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "oulad_uci_extracted"
OUT_DIR = PROJECT_ROOT / "data" / "processed" / "sequence"

KEYS = ["code_module", "code_presentation", "id_student"]
WINDOWS = {
    "week04": (28, 4),
    "week08": (56, 8),
    "week12": (84, 12),
    "week16": (112, 16),
}


def clean_name(value: str) -> str:
    value = str(value).strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_")


def read_base() -> pd.DataFrame:
    info = pd.read_csv(RAW_DIR / "studentInfo.csv")
    courses = pd.read_csv(RAW_DIR / "courses.csv")
    registration = pd.read_csv(RAW_DIR / "studentRegistration.csv", na_values=["?", "NA", ""])
    for col in ["date_registration", "date_unregistration"]:
        registration[col] = pd.to_numeric(registration[col], errors="coerce")

    base = info.merge(courses, on=["code_module", "code_presentation"], how="left")
    base = base.merge(registration, on=KEYS, how="left", validate="one_to_one")
    base["at_risk"] = base["final_result"].isin(["Fail", "Withdrawn"]).astype("int8")
    base["record_id"] = (
        base["code_module"].astype(str)
        + "_"
        + base["code_presentation"].astype(str)
        + "_"
        + base["id_student"].astype(str)
    )
    return base


def week_from_day(series: pd.Series) -> pd.Series:
    return (series.clip(lower=0) // 7 + 1).astype("int16")


def read_vle_weekly() -> tuple[pd.DataFrame, list[str]]:
    student_vle = pd.read_csv(
        RAW_DIR / "studentVle.csv",
        dtype={
            "code_module": "category",
            "code_presentation": "category",
            "id_student": "int32",
            "id_site": "int32",
            "date": "int16",
            "sum_click": "int32",
        },
    )
    vle = pd.read_csv(
        RAW_DIR / "vle.csv",
        usecols=["id_site", "code_module", "code_presentation", "activity_type"],
        dtype={
            "id_site": "int32",
            "code_module": "category",
            "code_presentation": "category",
            "activity_type": "category",
        },
    )
    events = student_vle.merge(
        vle,
        on=["id_site", "code_module", "code_presentation"],
        how="left",
        validate="many_to_one",
    )
    events["activity_type"] = events["activity_type"].astype(str).map(clean_name)
    events["week_index"] = week_from_day(events["date"])

    base_weekly = events.groupby(KEYS + ["week_index"], observed=True).agg(
        vle_total_clicks=("sum_click", "sum"),
        vle_active_days=("date", "nunique"),
        vle_distinct_sites=("id_site", "nunique"),
    )
    base_weekly["vle_clicks_per_active_day"] = (
        base_weekly["vle_total_clicks"] / base_weekly["vle_active_days"].replace(0, np.nan)
    ).fillna(0)

    by_activity = events.pivot_table(
        index=KEYS + ["week_index"],
        columns="activity_type",
        values="sum_click",
        aggfunc="sum",
        fill_value=0,
        observed=True,
    ).add_prefix("vle_clicks_activity_")

    weekly = base_weekly.join(by_activity, how="left").reset_index()
    feature_cols = [c for c in weekly.columns if c not in KEYS + ["week_index"]]
    return weekly, feature_cols


def read_assessment_weekly() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    assessments = pd.read_csv(RAW_DIR / "assessments.csv", na_values=["?", "NA", ""])
    student_assessment = pd.read_csv(RAW_DIR / "studentAssessment.csv", na_values=["?", "NA", ""])
    for col in ["date", "weight"]:
        assessments[col] = pd.to_numeric(assessments[col], errors="coerce")
    for col in ["date_submitted", "is_banked", "score"]:
        student_assessment[col] = pd.to_numeric(student_assessment[col], errors="coerce")

    submitted = student_assessment.dropna(subset=["date_submitted"]).merge(
        assessments,
        on="id_assessment",
        how="left",
        validate="many_to_one",
    )
    submitted["week_index"] = week_from_day(submitted["date_submitted"])
    submitted["weighted_score_earned"] = submitted["score"] * submitted["weight"] / 100.0
    submitted_weekly = submitted.groupby(KEYS + ["week_index"], observed=True).agg(
        assmt_submitted_count=("id_assessment", "count"),
        assmt_mean_score=("score", "mean"),
        assmt_max_score=("score", "max"),
        assmt_min_score=("score", "min"),
        assmt_weighted_score_earned=("weighted_score_earned", "sum"),
        assmt_banked_count=("is_banked", "sum"),
    ).reset_index()

    due = assessments.dropna(subset=["date"]).copy()
    due["week_index"] = week_from_day(due["date"])
    due_weekly = due.groupby(["code_module", "code_presentation", "week_index"], observed=True).agg(
        assmt_due_count=("id_assessment", "count"),
        assmt_due_weight=("weight", "sum"),
    ).reset_index()

    feature_cols = [
        "assmt_submitted_count",
        "assmt_mean_score",
        "assmt_max_score",
        "assmt_min_score",
        "assmt_weighted_score_earned",
        "assmt_banked_count",
        "assmt_due_count",
        "assmt_due_weight",
    ]
    return submitted_weekly, due_weekly, feature_cols


def active_at_cutoff(base: pd.DataFrame, cutoff: int) -> pd.DataFrame:
    registered = base["date_registration"].fillna(-10**9) <= cutoff
    not_withdrawn_yet = base["date_unregistration"].isna() | (base["date_unregistration"] > cutoff)
    return base[registered & not_withdrawn_yet].copy()


def assign_weekly_values(
    tensor: np.ndarray,
    metadata: pd.DataFrame,
    weekly: pd.DataFrame,
    feature_cols: list[str],
    offset: int,
    max_weeks: int,
    join_keys: list[str],
) -> None:
    index: dict[tuple, list[int]] = defaultdict(list)
    for i, row in enumerate(metadata[join_keys].itertuples(index=False, name=None)):
        index[tuple(row)].append(i)
    useful = weekly[weekly["week_index"].between(1, max_weeks)].copy()
    for row in useful.itertuples(index=False):
        row_dict = row._asdict()
        key = tuple(row_dict[k] for k in join_keys)
        sample_indices = index.get(key)
        if not sample_indices:
            continue
        week_idx = int(row_dict["week_index"]) - 1
        values = [row_dict[col] for col in feature_cols]
        clean_values = np.nan_to_num(
            np.asarray(values, dtype="float32"),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        for sample_idx in sample_indices:
            tensor[sample_idx, week_idx, offset : offset + len(feature_cols)] = clean_values


def build_window(
    name: str,
    cutoff: int,
    max_weeks: int,
    base: pd.DataFrame,
    vle_weekly: pd.DataFrame,
    vle_cols: list[str],
    submitted_weekly: pd.DataFrame,
    due_weekly: pd.DataFrame,
    assmt_cols: list[str],
) -> dict:
    metadata = active_at_cutoff(base, cutoff).reset_index(drop=True)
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
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    npz_path = OUT_DIR / f"sequence_{name}_active.npz"
    metadata_path = OUT_DIR / f"sequence_{name}_active_metadata.csv"
    feature_names_path = OUT_DIR / f"sequence_{name}_active_feature_names.json"

    np.savez_compressed(npz_path, X_seq=tensor)
    metadata[metadata_cols].to_csv(metadata_path, index=False)
    feature_names_path.write_text(json.dumps(feature_names, indent=2), encoding="utf-8")

    return {
        "window": name,
        "cutoff_day": cutoff,
        "max_weeks": max_weeks,
        "rows": int(len(metadata)),
        "sequence_shape": list(tensor.shape),
        "npz": str(npz_path.relative_to(PROJECT_ROOT)),
        "metadata": str(metadata_path.relative_to(PROJECT_ROOT)),
        "feature_names": str(feature_names_path.relative_to(PROJECT_ROOT)),
        "label_distribution": {
            str(k): int(v) for k, v in metadata["final_result"].value_counts().to_dict().items()
        },
    }


def main() -> None:
    base = read_base()
    vle_weekly, vle_cols = read_vle_weekly()
    submitted_weekly, due_weekly, assmt_cols = read_assessment_weekly()

    manifest = []
    for name, (cutoff, max_weeks) in WINDOWS.items():
        print(f"Building sequence dataset: {name}")
        item = build_window(
            name,
            cutoff,
            max_weeks,
            base,
            vle_weekly,
            vle_cols,
            submitted_weekly,
            due_weekly,
            assmt_cols,
        )
        manifest.append(item)
        print(item)

    manifest_path = OUT_DIR / "sequence_build_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
