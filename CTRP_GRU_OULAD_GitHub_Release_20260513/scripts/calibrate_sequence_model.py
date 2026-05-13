from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from train_sequence_model import (
    CONFIG_DIR,
    MODEL_DIR,
    PROJECT_ROOT,
    RESULT_DIR,
    SequenceRiskModel,
    choose_device,
    load_data,
    split_indices,
    static_features,
    transform_static,
)
from train_curriculum_sequence_model import fit_global_transforms


CALIBRATION_DIR = RESULT_DIR / "calibration"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment_id", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--max_steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=0.01)
    return parser.parse_args()


def softmax_np(logits: np.ndarray) -> np.ndarray:
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def binary_ece(y_true: np.ndarray, risk_prob: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for left, right in zip(bins[:-1], bins[1:]):
        if right == 1.0:
            mask = (risk_prob >= left) & (risk_prob <= right)
        else:
            mask = (risk_prob >= left) & (risk_prob < right)
        if not np.any(mask):
            continue
        avg_conf = float(risk_prob[mask].mean())
        avg_acc = float(y_true[mask].mean())
        ece += float(mask.mean()) * abs(avg_conf - avg_acc)
    return float(ece)


def entropy(prob: np.ndarray) -> np.ndarray:
    clipped = np.clip(prob, 1e-12, 1.0)
    return -np.sum(clipped * np.log(clipped), axis=1) / np.log(prob.shape[1])


def ranking_metrics(y_true: np.ndarray, risk_prob: np.ndarray) -> dict:
    order = np.argsort(-risk_prob)
    total_risk = max(int(y_true.sum()), 1)
    out = {}
    for frac in [0.05, 0.10, 0.20, 0.30]:
        k = max(1, int(round(len(y_true) * frac)))
        selected = order[:k]
        hits = int(y_true[selected].sum())
        out[f"top_{int(frac * 100)}pct_precision"] = float(hits / k)
        out[f"top_{int(frac * 100)}pct_recall"] = float(hits / total_risk)
        out[f"top_{int(frac * 100)}pct_mean_risk_prob"] = float(risk_prob[selected].mean())
    return out


def probability_metrics(y_true: np.ndarray, logits: np.ndarray, temperature: float = 1.0) -> dict:
    prob = softmax_np(logits / temperature)
    risk_prob = prob[:, 1]
    pred = prob.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, pred, zero_division=0
    )
    ent = entropy(prob)
    correct = pred == y_true
    out = {
        "temperature": float(temperature),
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, pred, average="weighted")),
        "roc_auc": float(roc_auc_score(y_true, risk_prob)),
        "pr_auc": float(average_precision_score(y_true, risk_prob)),
        "nll": float(log_loss(y_true, prob, labels=[0, 1])),
        "brier": float(brier_score_loss(y_true, risk_prob)),
        "binary_ece": binary_ece(y_true, risk_prob),
        "at_risk_recall": float(recall[1]),
        "at_risk_precision": float(precision[1]),
        "at_risk_f1": float(f1[1]),
        "mean_entropy": float(ent.mean()),
        "mean_entropy_correct": float(ent[correct].mean()) if np.any(correct) else None,
        "mean_entropy_incorrect": float(ent[~correct].mean()) if np.any(~correct) else None,
        "per_class": {
            str(i): {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i in range(len(support))
        },
    }
    out.update(ranking_metrics(y_true, risk_prob))
    return out


def fit_temperature(
    valid_logits: np.ndarray,
    valid_y: np.ndarray,
    max_steps: int,
    lr: float,
    device: torch.device,
) -> float:
    logits = torch.tensor(valid_logits, dtype=torch.float32, device=device)
    labels = torch.tensor(valid_y, dtype=torch.long, device=device)
    log_temperature = torch.zeros((), dtype=torch.float32, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([log_temperature], lr=lr)
    criterion = nn.CrossEntropyLoss()
    for _ in range(max_steps):
        optimizer.zero_grad(set_to_none=True)
        temperature = torch.exp(log_temperature).clamp(0.05, 20.0)
        loss = criterion(logits / temperature, labels)
        loss.backward()
        optimizer.step()
    return float(torch.exp(log_temperature).detach().cpu().clamp(0.05, 20.0).item())


def make_loader(x_seq: np.ndarray, x_static: np.ndarray, y: np.ndarray, idx: np.ndarray, batch_size: int) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(x_seq[idx].astype("float32")),
        torch.from_numpy(x_static[idx].astype("float32")),
        torch.from_numpy(y[idx].astype("int64")),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


def collect_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits = []
    labels = []
    with torch.no_grad():
        for batch_seq, batch_static, batch_y in loader:
            out = model(batch_seq.to(device), batch_static.to(device))
            logits.append(out.cpu().numpy())
            labels.append(batch_y.numpy())
    return np.concatenate(logits), np.concatenate(labels)


def reconstruct_standard_model(config: dict, checkpoint: dict) -> dict:
    window = config["window"]
    x_seq, metadata, _ = load_data(window)
    train_idx, valid_idx, test_idx = split_indices(metadata, int(config["seed"]))
    x_static_raw, categorical_cols, numeric_cols = static_features(metadata)
    x_static, _ = transform_static(x_static_raw, categorical_cols, numeric_cols, train_idx)
    seq_mean = checkpoint["seq_mean"]
    seq_std = checkpoint["seq_std"]
    x_seq_scaled = ((x_seq - seq_mean) / seq_std).astype("float32")
    y = metadata["at_risk"].astype(int).to_numpy()
    return {
        "x_seq": x_seq_scaled,
        "x_static": x_static,
        "y": y,
        "train_idx": train_idx,
        "valid_idx": valid_idx,
        "test_idx": test_idx,
    }


def reconstruct_curriculum_model(config: dict, checkpoint: dict) -> dict:
    target_window = config["target_window"]
    stages = config["stages"]
    stage_payloads = {}
    for window in stages:
        x_seq, metadata, feature_names = load_data(window)
        stage_payloads[window] = {
            "x_seq": x_seq,
            "metadata": metadata,
            "feature_names": feature_names,
        }
    target_metadata = stage_payloads[target_window]["metadata"]
    train_idx, valid_idx, test_idx = split_indices(target_metadata, int(config["seed"]))
    target_train_ids = set(target_metadata.iloc[train_idx]["id_student"].astype(int).tolist())
    _, _, static_transformer, _ = fit_global_transforms(
        stage_payloads,
        target_window,
        target_train_ids,
    )
    x_static_raw, _, _ = static_features(target_metadata)
    x_static = static_transformer.transform(x_static_raw).astype("float32")
    seq_mean = checkpoint["seq_mean"]
    seq_std = checkpoint["seq_std"]
    x_seq_scaled = ((stage_payloads[target_window]["x_seq"] - seq_mean) / seq_std).astype("float32")
    y = target_metadata["at_risk"].astype(int).to_numpy()
    return {
        "x_seq": x_seq_scaled,
        "x_static": x_static,
        "y": y,
        "train_idx": train_idx,
        "valid_idx": valid_idx,
        "test_idx": test_idx,
    }


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)
    CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)

    config_path = CONFIG_DIR / f"{args.experiment_id}.json"
    result_path = RESULT_DIR / f"{args.experiment_id}.json"
    if not config_path.exists() or not result_path.exists():
        raise FileNotFoundError(f"Missing config or result for {args.experiment_id}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    result = json.loads(result_path.read_text(encoding="utf-8"))
    checkpoint_path = PROJECT_ROOT / result["model_path"]
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if config["task"] == "binary_active_at_cutoff_curriculum":
        data = reconstruct_curriculum_model(config, checkpoint)
        window = config["target_window"]
    else:
        data = reconstruct_standard_model(config, checkpoint)
        window = config["window"]

    model = SequenceRiskModel(
        seq_dim=data["x_seq"].shape[-1],
        static_dim=data["x_static"].shape[-1],
        hidden_dim=int(config["hidden_dim"]),
        num_layers=int(config["num_layers"]),
        dropout=float(config["dropout"]),
        model_type=config["model"],
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])

    valid_loader = make_loader(
        data["x_seq"], data["x_static"], data["y"], data["valid_idx"], args.batch_size
    )
    test_loader = make_loader(
        data["x_seq"], data["x_static"], data["y"], data["test_idx"], args.batch_size
    )
    valid_logits, valid_y = collect_logits(model, valid_loader, device)
    test_logits, test_y = collect_logits(model, test_loader, device)

    temperature = fit_temperature(valid_logits, valid_y, args.max_steps, args.lr, device)

    payload = {
        "experiment_id": args.experiment_id,
        "source_task": config["task"],
        "model": config["model"],
        "window": window,
        "seed": int(config["seed"]),
        "temperature_selection": "Temperature fitted on validation NLL only.",
        "temperature": temperature,
        "validation": {
            "uncalibrated": probability_metrics(valid_y, valid_logits, temperature=1.0),
            "temperature_scaled": probability_metrics(valid_y, valid_logits, temperature=temperature),
        },
        "test": {
            "uncalibrated": probability_metrics(test_y, test_logits, temperature=1.0),
            "temperature_scaled": probability_metrics(test_y, test_logits, temperature=temperature),
        },
    }
    out_path = CALIBRATION_DIR / f"{args.experiment_id}_calibration.json"
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite calibration output: {out_path}")
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(json.dumps(payload["test"], indent=2))
    print(f"temperature={temperature:.6f}")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()

