from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CONFIG_DIR = PROJECT_ROOT / "experiments" / "configs"
RESULT_DIR = PROJECT_ROOT / "experiments" / "results"

KEY_COLUMNS = ["code_module", "code_presentation", "id_student"]
EXCLUDED_COLUMNS = ["final_result", "at_risk", "date_unregistration"]
WINDOWS = ["week04", "week08", "week12", "week16", "full"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment_id", required=True)
    parser.add_argument("--window", choices=WINDOWS, required=True)
    parser.add_argument("--task", choices=["binary", "four_class"], default="binary")
    parser.add_argument(
        "--model",
        choices=["logreg", "random_forest", "hist_gradient_boosting"],
        required=True,
    )
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--n_splits", type=int, default=10)
    parser.add_argument(
        "--active_at_cutoff",
        action="store_true",
        help="For week-based windows, evaluate only students registered and not yet withdrawn by the cutoff day.",
    )
    return parser.parse_args()


def build_split(df: pd.DataFrame, seed: int, n_splits: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    groups = df["id_student"].to_numpy()
    y_stratify = df["final_result"].to_numpy()
    folds = list(splitter.split(df, y_stratify, groups=groups))
    test_idx = folds[0][1]
    valid_idx = folds[1][1]
    held_out = np.concatenate([test_idx, valid_idx])
    all_idx = np.arange(len(df))
    train_idx = np.setdiff1d(all_idx, held_out, assume_unique=False)
    return train_idx, valid_idx, test_idx


def make_labels(df: pd.DataFrame, task: str) -> tuple[pd.Series, list[str] | None]:
    if task == "binary":
        return df["at_risk"].astype(int), ["non_risk", "at_risk"]
    label_order = ["Distinction", "Pass", "Fail", "Withdrawn"]
    y = pd.Categorical(df["final_result"], categories=label_order)
    return pd.Series(y.codes, index=df.index), label_order


def cutoff_for_window(window: str) -> int | None:
    mapping = {
        "week04": 28,
        "week08": 56,
        "week12": 84,
        "week16": 112,
        "full": None,
    }
    return mapping[window]


def filter_active_at_cutoff(df: pd.DataFrame, window: str) -> pd.DataFrame:
    cutoff = cutoff_for_window(window)
    if cutoff is None:
        return df
    registered = df["date_registration"].fillna(-10**9) <= cutoff
    not_withdrawn_yet = df["date_unregistration"].isna() | (df["date_unregistration"] > cutoff)
    return df[registered & not_withdrawn_yet].copy()


def make_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    excluded = set(KEY_COLUMNS + EXCLUDED_COLUMNS)
    feature_cols = [c for c in df.columns if c not in excluded]
    x = df[feature_cols].copy()
    numeric_cols = [c for c in x.columns if is_numeric_dtype(x[c])]
    categorical_cols = [c for c in x.columns if c not in numeric_cols]
    return x, categorical_cols, numeric_cols


def make_pipeline(model_name: str, seed: int, categorical_cols: list[str], numeric_cols: list[str]) -> Pipeline:
    dense_output = model_name == "hist_gradient_boosting"
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense_output)),
        ]
    )
    if model_name == "hist_gradient_boosting":
        numeric_pipe = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
    else:
        numeric_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipe, categorical_cols),
            ("numeric", numeric_pipe, numeric_cols),
        ],
        sparse_threshold=0.0 if dense_output else 0.3,
    )

    if model_name == "logreg":
        model = LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=seed,
            n_jobs=None,
        )
    elif model_name == "random_forest":
        model = RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
            min_samples_leaf=2,
        )
    else:
        model = HistGradientBoostingClassifier(
            learning_rate=0.04,
            max_iter=300,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=0.01,
            class_weight="balanced",
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            random_state=seed,
        )

    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


def metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray | None, task: str) -> dict:
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(y_true, y_pred, output_dict=True, zero_division=0),
    }
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, zero_division=0
    )
    result["per_class"] = {
        str(i): {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i in range(len(support))
    }
    if task == "binary" and y_proba is not None:
        positive = y_proba[:, 1]
        result["roc_auc"] = float(roc_auc_score(y_true, positive))
        result["pr_auc"] = float(average_precision_score(y_true, positive))
        result["at_risk_recall"] = result["per_class"]["1"]["recall"]
    return result


def save_json(path: Path, payload: dict) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    feature_path = PROCESSED_DIR / f"features_{args.window}.csv"
    df = pd.read_csv(feature_path)
    original_rows = len(df)
    if args.active_at_cutoff:
        df = filter_active_at_cutoff(df, args.window)
    y, label_names = make_labels(df, args.task)
    x, categorical_cols, numeric_cols = make_features(df)
    train_idx, valid_idx, test_idx = build_split(df, args.seed, args.n_splits)

    pipeline = make_pipeline(args.model, args.seed, categorical_cols, numeric_cols)

    started_at = datetime.now().isoformat(timespec="seconds")
    config = {
        "experiment_id": args.experiment_id,
        "started_at": started_at,
        "feature_path": str(feature_path.relative_to(PROJECT_ROOT)),
        "window": args.window,
        "task": args.task,
        "model": args.model,
        "seed": args.seed,
        "n_splits": args.n_splits,
        "active_at_cutoff": bool(args.active_at_cutoff),
        "split_rule": "StratifiedGroupKFold grouped by id_student, stratified by final_result; fold0=test, fold1=valid, remaining=train",
        "original_rows": int(original_rows),
        "rows_after_filter": int(len(df)),
        "label_distribution_after_filter": {
            str(k): int(v) for k, v in df["final_result"].value_counts().to_dict().items()
        },
        "feature_columns": list(x.columns),
        "categorical_columns": categorical_cols,
        "numeric_columns": numeric_cols,
        "excluded_columns": KEY_COLUMNS + EXCLUDED_COLUMNS,
        "label_names": label_names,
    }
    save_json(CONFIG_DIR / f"{args.experiment_id}.json", config)

    print(json.dumps(config, indent=2))
    print("Training...")
    pipeline.fit(x.iloc[train_idx], y.iloc[train_idx])

    outputs = {}
    for split_name, idx in [("train", train_idx), ("valid", valid_idx), ("test", test_idx)]:
        pred = pipeline.predict(x.iloc[idx])
        proba = pipeline.predict_proba(x.iloc[idx]) if hasattr(pipeline, "predict_proba") else None
        outputs[split_name] = metrics(y.iloc[idx].to_numpy(), pred, proba, args.task)
        outputs[split_name]["rows"] = int(len(idx))

    result = {
        "experiment_id": args.experiment_id,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "selection_rule": "No checkpoint or hyperparameter selection in this fixed baseline run; test metrics are reported once after training.",
        "metrics": outputs,
    }
    save_json(RESULT_DIR / f"{args.experiment_id}.json", result)

    print("\nVALID METRICS")
    print(json.dumps(outputs["valid"], indent=2))
    print("\nTEST METRICS")
    print(json.dumps(outputs["test"], indent=2))
    print(f"\nWrote config: {CONFIG_DIR / (args.experiment_id + '.json')}")
    print(f"Wrote result: {RESULT_DIR / (args.experiment_id + '.json')}")


if __name__ == "__main__":
    main()
