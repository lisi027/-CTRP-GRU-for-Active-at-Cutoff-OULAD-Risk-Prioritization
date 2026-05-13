from __future__ import annotations

from pathlib import Path
import json
import re

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "oulad_uci_extracted"
OUT_DIR = PROJECT_ROOT / "data" / "processed"

KEYS = ["code_module", "code_presentation", "id_student"]
WINDOWS = {
    "week04": 28,
    "week08": 56,
    "week12": 84,
    "week16": 112,
    "full": None,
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
    base = base.merge(registration, on=KEYS, how="left")
    base["at_risk"] = base["final_result"].isin(["Fail", "Withdrawn"]).astype("int8")
    return base


def read_vle_events() -> pd.DataFrame:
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
    events["week_index"] = (events["date"].clip(lower=0) // 7 + 1).astype("int16")
    return events


def vle_features_for_window(events: pd.DataFrame, cutoff: int | None) -> pd.DataFrame:
    subset = events if cutoff is None else events[events["date"] < cutoff]

    if subset.empty:
        return pd.DataFrame(columns=KEYS)

    total = subset.groupby(KEYS, observed=True).agg(
        vle_total_clicks=("sum_click", "sum"),
        vle_active_days=("date", "nunique"),
        vle_distinct_sites=("id_site", "nunique"),
    )
    total["vle_clicks_per_active_day"] = (
        total["vle_total_clicks"] / total["vle_active_days"].replace(0, np.nan)
    ).fillna(0)

    weekly = (
        subset.groupby(KEYS + ["week_index"], observed=True)["sum_click"]
        .sum()
        .rename("weekly_clicks")
        .reset_index()
    )
    weekly_stats = weekly.groupby(KEYS, observed=True).agg(
        vle_first_week_clicks=("weekly_clicks", "first"),
        vle_last_week_clicks=("weekly_clicks", "last"),
        vle_mean_weekly_clicks=("weekly_clicks", "mean"),
        vle_std_weekly_clicks=("weekly_clicks", "std"),
    )
    weekly_stats["vle_std_weekly_clicks"] = weekly_stats["vle_std_weekly_clicks"].fillna(0)
    weekly_stats["vle_click_trend"] = (
        weekly_stats["vle_last_week_clicks"] - weekly_stats["vle_first_week_clicks"]
    )

    by_activity = (
        subset.pivot_table(
            index=KEYS,
            columns="activity_type",
            values="sum_click",
            aggfunc="sum",
            fill_value=0,
            observed=True,
        )
        .add_prefix("vle_clicks_activity_")
    )

    features = total.join(weekly_stats, how="left").join(by_activity, how="left")
    return features.reset_index()


def read_assessment_events() -> tuple[pd.DataFrame, pd.DataFrame]:
    assessments = pd.read_csv(RAW_DIR / "assessments.csv", na_values=["?", "NA", ""])
    student_assessment = pd.read_csv(RAW_DIR / "studentAssessment.csv", na_values=["?", "NA", ""])
    for col in ["date", "weight"]:
        assessments[col] = pd.to_numeric(assessments[col], errors="coerce")
    for col in ["date_submitted", "is_banked", "score"]:
        student_assessment[col] = pd.to_numeric(student_assessment[col], errors="coerce")
    events = student_assessment.merge(
        assessments,
        on="id_assessment",
        how="left",
        validate="many_to_one",
    )
    return assessments, events


def assessment_features_for_window(
    assessments: pd.DataFrame,
    events: pd.DataFrame,
    base_keys: pd.DataFrame,
    cutoff: int | None,
) -> pd.DataFrame:
    submitted = events if cutoff is None else events[events["date_submitted"] < cutoff]

    if submitted.empty:
        submitted_features = pd.DataFrame(index=pd.MultiIndex.from_frame(base_keys[KEYS]))
    else:
        submitted = submitted.copy()
        submitted["weighted_score_earned"] = submitted["score"] * submitted["weight"] / 100.0
        submitted_features = submitted.groupby(KEYS, observed=True).agg(
            assmt_submitted_count=("id_assessment", "count"),
            assmt_mean_score=("score", "mean"),
            assmt_max_score=("score", "max"),
            assmt_min_score=("score", "min"),
            assmt_weighted_score_earned=("weighted_score_earned", "sum"),
            assmt_banked_count=("is_banked", "sum"),
        )

    due = assessments if cutoff is None else assessments[assessments["date"] < cutoff]
    due_features = due.groupby(["code_module", "code_presentation"], observed=True).agg(
        assmt_due_count=("id_assessment", "count"),
        assmt_due_weight=("weight", "sum"),
    )

    due_submitted = submitted
    if cutoff is not None and not submitted.empty:
        due_submitted = submitted[submitted["date"] < cutoff]
    if due_submitted.empty:
        due_submitted_features = pd.DataFrame(index=pd.MultiIndex.from_frame(base_keys[KEYS]))
    else:
        due_submitted_features = due_submitted.groupby(KEYS, observed=True).agg(
            assmt_due_submitted_count=("id_assessment", "count")
        )

    features = base_keys.set_index(KEYS)
    features = features.join(submitted_features, how="left")
    features = features.join(due_submitted_features, how="left")
    features = features.reset_index().merge(
        due_features.reset_index(),
        on=["code_module", "code_presentation"],
        how="left",
    )
    numeric_cols = [c for c in features.columns if c not in KEYS]
    features[numeric_cols] = features[numeric_cols].fillna(0)
    features["assmt_due_missing_count"] = (
        features["assmt_due_count"] - features["assmt_due_submitted_count"]
    ).clip(lower=0)
    return features


def build_window(
    name: str,
    cutoff: int | None,
    base: pd.DataFrame,
    vle_events: pd.DataFrame,
    assessments: pd.DataFrame,
    assessment_events: pd.DataFrame,
) -> dict[str, int | str | None]:
    base_keys = base[KEYS].copy()
    vle_features = vle_features_for_window(vle_events, cutoff)
    assessment_features = assessment_features_for_window(
        assessments, assessment_events, base_keys, cutoff
    )

    features = base.merge(vle_features, on=KEYS, how="left")
    features = features.merge(assessment_features, on=KEYS, how="left")

    # Kept for audit, excluded later by training scripts.
    audit_cols = ["date_unregistration"]
    model_excluded_cols = ["final_result", "at_risk"] + audit_cols
    numeric_cols = [
        col for col in features.select_dtypes(include=[np.number]).columns if col not in audit_cols
    ]
    features[numeric_cols] = features[numeric_cols].fillna(0)

    out_path = OUT_DIR / f"features_{name}.csv"
    features.to_csv(out_path, index=False)

    return {
        "window": name,
        "cutoff_day": cutoff,
        "feature_observation_rule": "date < cutoff_day; active eligibility is applied later as date_registration <= cutoff_day and date_unregistration > cutoff_day",
        "rows": int(len(features)),
        "columns": int(features.shape[1]),
        "output": str(out_path.relative_to(PROJECT_ROOT)),
        "model_excluded_columns": model_excluded_cols,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base = read_base()
    vle_events = read_vle_events()
    assessments, assessment_events = read_assessment_events()

    manifest = []
    for name, cutoff in WINDOWS.items():
        print(f"Building {name}...")
        item = build_window(name, cutoff, base, vle_events, assessments, assessment_events)
        manifest.append(item)
        print(item)

    manifest_path = OUT_DIR / "feature_build_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
