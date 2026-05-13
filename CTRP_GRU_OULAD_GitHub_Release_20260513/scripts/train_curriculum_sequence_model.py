from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from train_sequence_model import (
    CONFIG_DIR,
    MODEL_DIR,
    RESULT_DIR,
    PROJECT_ROOT,
    SequenceRiskModel,
    collect_predictions,
    load_data,
    make_loader,
    metrics,
    save_json,
    set_seed,
    choose_device,
    split_indices,
    static_features,
    transform_static,
)


WINDOW_ORDER = ["week04", "week08", "week12", "week16"]
DESCENDING_STAGES = {
    "week04": ["week16", "week12", "week08", "week04"],
    "week08": ["week16", "week12", "week08"],
    "week12": ["week16", "week12"],
    "week16": ["week16"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment_id", required=True)
    parser.add_argument("--target_window", choices=WINDOW_ORDER, required=True)
    parser.add_argument("--model", choices=["gru", "lstm"], default="gru")
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--stage_epochs", type=int, default=6)
    parser.add_argument("--target_epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def get_target_split(seed: int, target_metadata: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return split_indices(target_metadata, seed)


def fit_global_transforms(
    stage_payloads: dict[str, dict],
    target_window: str,
    target_train_ids: set[int],
) -> tuple[np.ndarray, np.ndarray, object, dict[str, tuple[np.ndarray, np.ndarray]]]:
    static_frames = []
    seq_train_flat = []
    index_by_window: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    target_metadata = stage_payloads[target_window]["metadata"]
    target_train_mask = target_metadata["id_student"].isin(target_train_ids).to_numpy()
    target_train_idx = np.where(target_train_mask)[0]

    for window, payload in stage_payloads.items():
        metadata = payload["metadata"]
        train_mask = metadata["id_student"].isin(target_train_ids).to_numpy()
        train_idx = np.where(train_mask)[0]
        if len(train_idx) == 0:
            raise ValueError(f"No curriculum training samples for {window}")
        index_by_window[window] = (train_idx, target_train_idx if window == target_window else train_idx)
        x_static_raw, _, _ = static_features(metadata)
        static_frames.append(x_static_raw.iloc[train_idx])
        x_seq = payload["x_seq"]
        seq_train_flat.append(x_seq[train_idx].reshape(-1, x_seq.shape[-1]))

    combined_static = pd.concat(static_frames, axis=0, ignore_index=True)
    categorical_cols = [c for c in combined_static.columns if not pd.api.types.is_numeric_dtype(combined_static[c])]
    numeric_cols = [c for c in combined_static.columns if c not in categorical_cols]

    # Reuse the baseline transformer helper by creating an all-row train index.
    _, transformer = transform_static(
        combined_static,
        categorical_cols,
        numeric_cols,
        np.arange(len(combined_static)),
    )

    train_concat = np.concatenate(seq_train_flat, axis=0)
    seq_mean = train_concat.mean(axis=0).astype("float32")
    seq_std = train_concat.std(axis=0).astype("float32")
    seq_std = np.where(seq_std < 1e-6, 1.0, seq_std).astype("float32")
    return seq_mean, seq_std, transformer, index_by_window


def transform_payloads(
    stage_payloads: dict[str, dict],
    seq_mean: np.ndarray,
    seq_std: np.ndarray,
    transformer,
) -> None:
    for payload in stage_payloads.values():
        payload["x_seq_scaled"] = ((payload["x_seq"] - seq_mean) / seq_std).astype("float32")
        x_static_raw, _, _ = static_features(payload["metadata"])
        payload["x_static_scaled"] = transformer.transform(x_static_raw).astype("float32")
        payload["y"] = payload["metadata"]["at_risk"].astype(int).to_numpy()


def make_stage_loader(payload: dict, indices: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    return make_loader(
        payload["x_seq_scaled"],
        payload["x_static_scaled"],
        payload["y"],
        indices,
        batch_size,
        shuffle=shuffle,
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    losses = []
    for batch_seq, batch_static, batch_y in loader:
        batch_seq = batch_seq.to(device)
        batch_static = batch_static.to(device)
        batch_y = batch_y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch_seq, batch_static)
        loss = criterion(logits, batch_y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses))


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = choose_device(args.device)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    stages = DESCENDING_STAGES[args.target_window]
    stage_payloads: dict[str, dict] = {}
    for window in stages:
        x_seq, metadata, feature_names = load_data(window)
        stage_payloads[window] = {
            "x_seq": x_seq,
            "metadata": metadata,
            "feature_names": feature_names,
        }

    target_metadata = stage_payloads[args.target_window]["metadata"]
    target_train_idx, target_valid_idx, target_test_idx = get_target_split(args.seed, target_metadata)
    target_train_ids = set(target_metadata.iloc[target_train_idx]["id_student"].astype(int).tolist())
    target_valid_ids = set(target_metadata.iloc[target_valid_idx]["id_student"].astype(int).tolist())
    target_test_ids = set(target_metadata.iloc[target_test_idx]["id_student"].astype(int).tolist())
    if target_train_ids & target_valid_ids or target_train_ids & target_test_ids or target_valid_ids & target_test_ids:
        raise RuntimeError("Student group leakage detected across target splits.")

    seq_mean, seq_std, static_transformer, index_by_window = fit_global_transforms(
        stage_payloads,
        args.target_window,
        target_train_ids,
    )
    transform_payloads(stage_payloads, seq_mean, seq_std, static_transformer)

    target_payload = stage_payloads[args.target_window]
    train_loader_target = make_stage_loader(target_payload, target_train_idx, args.batch_size, True)
    valid_loader = make_stage_loader(target_payload, target_valid_idx, args.batch_size, False)
    test_loader = make_stage_loader(target_payload, target_test_idx, args.batch_size, False)

    seq_dim = target_payload["x_seq_scaled"].shape[-1]
    static_dim = target_payload["x_static_scaled"].shape[-1]
    model = SequenceRiskModel(
        seq_dim=seq_dim,
        static_dim=static_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        model_type=args.model,
    ).to(device)

    target_y = target_payload["y"]
    class_counts = np.bincount(target_y[target_train_idx], minlength=2)
    class_weights = class_counts.sum() / np.maximum(class_counts, 1)
    class_weights = class_weights / class_weights.mean()
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    stage_train_counts = {}
    for window in stages:
        train_idx = index_by_window[window][0]
        stage_train_counts[window] = int(len(train_idx))

    config = {
        "experiment_id": args.experiment_id,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "target_window": args.target_window,
        "stages": stages,
        "task": "binary_active_at_cutoff_curriculum",
        "model": args.model,
        "seed": args.seed,
        "stage_epochs": args.stage_epochs,
        "target_epochs": args.target_epochs,
        "batch_size": args.batch_size,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "patience": args.patience,
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "target_rows": int(len(target_metadata)),
        "target_seq_shape": list(target_payload["x_seq_scaled"].shape),
        "static_dim": int(static_dim),
        "seq_dim": int(seq_dim),
        "stage_train_counts": stage_train_counts,
        "target_split_rows": {
            "train": int(len(target_train_idx)),
            "valid": int(len(target_valid_idx)),
            "test": int(len(target_test_idx)),
        },
        "selection_rule": "Pretraining stages use target-train students only. Best final model selected by target-window validation macro-F1 only.",
    }
    save_json(CONFIG_DIR / f"{args.experiment_id}.json", config)
    print(json.dumps(config, indent=2))

    history = []
    # Pretraining: longer windows to just before target.
    for window in stages[:-1]:
        train_idx = index_by_window[window][0]
        loader = make_stage_loader(stage_payloads[window], train_idx, args.batch_size, True)
        for epoch in range(1, args.stage_epochs + 1):
            loss = train_one_epoch(model, loader, criterion, optimizer, device)
            row = {"stage": window, "epoch": epoch, "train_loss": loss}
            history.append(row)
            print(json.dumps(row))

    best_valid_macro_f1 = -1.0
    best_epoch = -1
    best_state = None
    no_improve = 0
    for epoch in range(1, args.target_epochs + 1):
        loss = train_one_epoch(model, train_loader_target, criterion, optimizer, device)
        valid_y, valid_pred, valid_proba = collect_predictions(model, valid_loader, device)
        valid_metrics = metrics(valid_y, valid_pred, valid_proba)
        row = {
            "stage": args.target_window,
            "epoch": epoch,
            "train_loss": loss,
            "valid_macro_f1": valid_metrics["macro_f1"],
            "valid_weighted_f1": valid_metrics["weighted_f1"],
            "valid_roc_auc": valid_metrics["roc_auc"],
            "valid_at_risk_recall": valid_metrics["at_risk_recall"],
        }
        history.append(row)
        print(json.dumps(row))
        if valid_metrics["macro_f1"] > best_valid_macro_f1 + 1e-8:
            best_valid_macro_f1 = valid_metrics["macro_f1"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"Early stopping target fine-tune at epoch {epoch}")
                break

    if best_state is None:
        raise RuntimeError("No best curriculum model state captured.")
    model.load_state_dict(best_state)

    outputs = {}
    for split_name, loader in [
        ("train", train_loader_target),
        ("valid", valid_loader),
        ("test", test_loader),
    ]:
        y_true, y_pred, y_proba = collect_predictions(model, loader, device)
        outputs[split_name] = metrics(y_true, y_pred, y_proba)
        outputs[split_name]["rows"] = int(len(y_true))

    model_path = MODEL_DIR / f"{args.experiment_id}.pt"
    if model_path.exists():
        raise FileExistsError(f"Refusing to overwrite model: {model_path}")
    torch.save(
        {
            "state_dict": best_state,
            "config": config,
            "seq_mean": seq_mean,
            "seq_std": seq_std,
        },
        model_path,
    )

    result = {
        "experiment_id": args.experiment_id,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "best_target_epoch": best_epoch,
        "best_valid_macro_f1": best_valid_macro_f1,
        "history": history,
        "metrics": outputs,
        "model_path": str(model_path.relative_to(PROJECT_ROOT)),
    }
    save_json(RESULT_DIR / f"{args.experiment_id}.json", result)

    print("\nOFFICIAL TEST METRICS AT BEST TARGET VALID EPOCH")
    print(json.dumps(outputs["test"], indent=2))
    print(f"best_target_epoch={best_epoch}")
    print(f"Wrote result: {RESULT_DIR / (args.experiment_id + '.json')}")
    print(f"Wrote model: {model_path}")


if __name__ == "__main__":
    main()

