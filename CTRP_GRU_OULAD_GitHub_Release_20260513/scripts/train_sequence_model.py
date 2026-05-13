from __future__ import annotations

import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pandas.api.types import is_numeric_dtype
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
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
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEQ_DIR = PROJECT_ROOT / "data" / "processed" / "sequence"
CONFIG_DIR = PROJECT_ROOT / "experiments" / "configs"
RESULT_DIR = PROJECT_ROOT / "experiments" / "results"
MODEL_DIR = PROJECT_ROOT / "experiments" / "models"

STATIC_EXCLUDED = {
    "record_id",
    "id_student",
    "final_result",
    "at_risk",
    "date_unregistration",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment_id", required=True)
    parser.add_argument("--window", choices=["week04", "week08", "week12", "week16"], required=True)
    parser.add_argument("--model", choices=["gru", "lstm", "tcn", "transformer"], default="gru")
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--loss_type",
        choices=["weighted_ce", "focal", "ce_brier"],
        default="weighted_ce",
    )
    parser.add_argument("--focal_gamma", type=float, default=2.0)
    parser.add_argument("--brier_lambda", type=float, default=0.2)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def load_data(window: str) -> tuple[np.ndarray, pd.DataFrame, list[str]]:
    npz_path = SEQ_DIR / f"sequence_{window}_active.npz"
    metadata_path = SEQ_DIR / f"sequence_{window}_active_metadata.csv"
    feature_names_path = SEQ_DIR / f"sequence_{window}_active_feature_names.json"
    x_seq = np.load(npz_path)["X_seq"].astype("float32")
    metadata = pd.read_csv(metadata_path)
    feature_names = json.loads(feature_names_path.read_text(encoding="utf-8"))
    return x_seq, metadata, feature_names


def split_indices(metadata: pd.DataFrame, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    splitter = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    groups = metadata["id_student"].to_numpy()
    y_stratify = metadata["final_result"].to_numpy()
    folds = list(splitter.split(metadata, y_stratify, groups=groups))
    test_idx = folds[0][1]
    valid_idx = folds[1][1]
    held_out = np.concatenate([test_idx, valid_idx])
    all_idx = np.arange(len(metadata))
    train_idx = np.setdiff1d(all_idx, held_out, assume_unique=False)
    return train_idx, valid_idx, test_idx


def static_features(metadata: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    feature_cols = [c for c in metadata.columns if c not in STATIC_EXCLUDED]
    x_static = metadata[feature_cols].copy()
    numeric_cols = [c for c in x_static.columns if is_numeric_dtype(x_static[c])]
    categorical_cols = [c for c in x_static.columns if c not in numeric_cols]
    return x_static, categorical_cols, numeric_cols


def transform_static(
    x_static: pd.DataFrame,
    categorical_cols: list[str],
    numeric_cols: list[str],
    train_idx: np.ndarray,
) -> tuple[np.ndarray, ColumnTransformer]:
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    transformer = ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipe, categorical_cols),
            ("numeric", numeric_pipe, numeric_cols),
        ],
        sparse_threshold=0.0,
    )
    transformer.fit(x_static.iloc[train_idx])
    transformed = transformer.transform(x_static).astype("float32")
    return transformed, transformer


def standardize_sequence(x_seq: np.ndarray, train_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    train = x_seq[train_idx]
    mean = train.reshape(-1, train.shape[-1]).mean(axis=0)
    std = train.reshape(-1, train.shape[-1]).std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return ((x_seq - mean) / std).astype("float32"), mean.astype("float32"), std.astype("float32")


class CausalTemporalBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        pad = dilation * (kernel_size - 1)
        self.conv1 = nn.Sequential(
            nn.ConstantPad1d((pad, 0), 0.0),
            nn.Conv1d(in_dim, out_dim, kernel_size=kernel_size, dilation=dilation),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.conv2 = nn.Sequential(
            nn.ConstantPad1d((pad, 0), 0.0),
            nn.Conv1d(out_dim, out_dim, kernel_size=kernel_size, dilation=dilation),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.residual = nn.Conv1d(in_dim, out_dim, kernel_size=1) if in_dim != out_dim else nn.Identity()
        self.norm = nn.BatchNorm1d(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv2(self.conv1(x))
        out = torch.relu(out + self.residual(x))
        return self.norm(out)


class TemporalConvEncoder(nn.Module):
    def __init__(self, seq_dim: int, hidden_dim: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        layers = []
        in_dim = seq_dim
        for layer_idx in range(max(1, num_layers)):
            dilation = 2 ** layer_idx
            layers.append(
                CausalTemporalBlock(
                    in_dim=in_dim,
                    out_dim=hidden_dim,
                    kernel_size=3,
                    dilation=dilation,
                    dropout=dropout,
                )
            )
            in_dim = hidden_dim
        self.network = nn.Sequential(*layers)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        x = x_seq.transpose(1, 2)
        encoded = self.network(x).transpose(1, 2)
        return encoded[:, -1, :]


class TransformerTemporalEncoder(nn.Module):
    def __init__(self, seq_dim: int, hidden_dim: int, num_layers: int, dropout: float, max_len: int = 64) -> None:
        super().__init__()
        if hidden_dim % 4 == 0:
            nhead = 4
        elif hidden_dim % 2 == 0:
            nhead = 2
        else:
            nhead = 1
        self.input_projection = nn.Linear(seq_dim, hidden_dim)
        self.position = nn.Parameter(torch.zeros(1, max_len, hidden_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=max(1, num_layers))
        self.norm = nn.LayerNorm(hidden_dim)
        nn.init.normal_(self.position, mean=0.0, std=0.02)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        seq_len = x_seq.shape[1]
        if seq_len > self.position.shape[1]:
            raise ValueError(f"Sequence length {seq_len} exceeds positional capacity {self.position.shape[1]}")
        x = self.input_projection(x_seq) + self.position[:, :seq_len, :]
        encoded = self.encoder(x)
        return self.norm(encoded[:, -1, :])


class SequenceRiskModel(nn.Module):
    def __init__(
        self,
        seq_dim: int,
        static_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
        model_type: str,
    ) -> None:
        super().__init__()
        self.model_type = model_type
        if model_type in {"gru", "lstm"}:
            recurrent_cls = nn.GRU if model_type == "gru" else nn.LSTM
            self.recurrent = recurrent_cls(
                input_size=seq_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
        elif model_type == "tcn":
            self.temporal_encoder = TemporalConvEncoder(
                seq_dim=seq_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                dropout=dropout,
            )
        elif model_type == "transformer":
            self.temporal_encoder = TransformerTemporalEncoder(
                seq_dim=seq_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                dropout=dropout,
            )
        else:
            raise ValueError(f"Unsupported model_type: {model_type}")
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + static_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x_seq: torch.Tensor, x_static: torch.Tensor) -> torch.Tensor:
        if self.model_type in {"gru", "lstm"}:
            _, hidden = self.recurrent(x_seq)
            if isinstance(hidden, tuple):
                hidden_last = hidden[0][-1]
            else:
                hidden_last = hidden[-1]
        else:
            hidden_last = self.temporal_encoder(x_seq)
        return self.head(torch.cat([hidden_last, x_static], dim=1))


class RiskLoss(nn.Module):
    def __init__(
        self,
        loss_type: str,
        class_weights: np.ndarray,
        focal_gamma: float,
        brier_lambda: float,
    ) -> None:
        super().__init__()
        self.loss_type = loss_type
        self.focal_gamma = focal_gamma
        self.brier_lambda = brier_lambda
        self.register_buffer(
            "class_weights",
            torch.tensor(class_weights, dtype=torch.float32),
        )
        self.ce = nn.CrossEntropyLoss(weight=self.class_weights)

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if self.loss_type == "weighted_ce":
            return self.ce(logits, labels)

        ce_per_sample = nn.functional.cross_entropy(
            logits,
            labels,
            weight=self.class_weights,
            reduction="none",
        )
        if self.loss_type == "focal":
            prob = torch.softmax(logits, dim=1)
            pt = prob.gather(1, labels.unsqueeze(1)).squeeze(1).clamp_min(1e-8)
            focal_weight = (1.0 - pt).pow(self.focal_gamma)
            return (focal_weight * ce_per_sample).mean()

        if self.loss_type == "ce_brier":
            prob = torch.softmax(logits, dim=1)
            target = nn.functional.one_hot(labels, num_classes=2).float()
            brier = torch.mean(torch.sum((prob - target).pow(2), dim=1))
            return ce_per_sample.mean() + self.brier_lambda * brier

        raise ValueError(f"Unsupported loss_type: {self.loss_type}")


def make_loader(
    x_seq: np.ndarray,
    x_static: np.ndarray,
    y: np.ndarray,
    indices: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(x_seq[indices]),
        torch.from_numpy(x_static[indices]),
        torch.from_numpy(y[indices].astype("int64")),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def collect_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    labels = []
    probabilities = []
    preds = []
    with torch.no_grad():
        for batch_seq, batch_static, batch_y in loader:
            batch_seq = batch_seq.to(device)
            batch_static = batch_static.to(device)
            logits = model(batch_seq, batch_static)
            prob = torch.softmax(logits, dim=1).cpu().numpy()
            pred = prob.argmax(axis=1)
            labels.append(batch_y.numpy())
            probabilities.append(prob)
            preds.append(pred)
    return np.concatenate(labels), np.concatenate(preds), np.concatenate(probabilities)


def metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> dict:
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "roc_auc": float(roc_auc_score(y_true, y_proba[:, 1])),
        "pr_auc": float(average_precision_score(y_true, y_proba[:, 1])),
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
    result["at_risk_recall"] = result["per_class"]["1"]["recall"]
    return result


def save_json(path: Path, payload: dict) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = choose_device(args.device)

    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    x_seq_raw, metadata, seq_feature_names = load_data(args.window)
    y = metadata["at_risk"].astype(int).to_numpy()
    train_idx, valid_idx, test_idx = split_indices(metadata, args.seed)
    x_static_raw, categorical_cols, numeric_cols = static_features(metadata)
    x_static, static_transformer = transform_static(
        x_static_raw, categorical_cols, numeric_cols, train_idx
    )
    x_seq, seq_mean, seq_std = standardize_sequence(x_seq_raw, train_idx)

    train_loader = make_loader(x_seq, x_static, y, train_idx, args.batch_size, shuffle=True)
    valid_loader = make_loader(x_seq, x_static, y, valid_idx, args.batch_size, shuffle=False)
    test_loader = make_loader(x_seq, x_static, y, test_idx, args.batch_size, shuffle=False)

    model = SequenceRiskModel(
        seq_dim=x_seq.shape[-1],
        static_dim=x_static.shape[-1],
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        model_type=args.model,
    ).to(device)

    class_counts = np.bincount(y[train_idx], minlength=2)
    class_weights = class_counts.sum() / np.maximum(class_counts, 1)
    class_weights = class_weights / class_weights.mean()
    criterion = RiskLoss(
        loss_type=args.loss_type,
        class_weights=class_weights,
        focal_gamma=args.focal_gamma,
        brier_lambda=args.brier_lambda,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    config = {
        "experiment_id": args.experiment_id,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "window": args.window,
        "task": "binary_active_at_cutoff",
        "model": args.model,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "patience": args.patience,
        "loss_type": args.loss_type,
        "focal_gamma": args.focal_gamma,
        "brier_lambda": args.brier_lambda,
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "rows": int(len(metadata)),
        "seq_shape": list(x_seq.shape),
        "static_shape": list(x_static.shape),
        "seq_feature_names": seq_feature_names,
        "static_categorical_columns": categorical_cols,
        "static_numeric_columns": numeric_cols,
        "split_rule": "StratifiedGroupKFold grouped by id_student, stratified by final_result; fold0=test, fold1=valid, remaining=train",
        "class_counts_train": {"non_risk": int(class_counts[0]), "at_risk": int(class_counts[1])},
        "selection_rule": "Best epoch selected by validation macro-F1 only.",
    }
    save_json(CONFIG_DIR / f"{args.experiment_id}.json", config)
    print(json.dumps(config, indent=2))

    best_valid_macro_f1 = -1.0
    best_epoch = -1
    best_state = None
    history = []
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        for batch_seq, batch_static, batch_y in train_loader:
            batch_seq = batch_seq.to(device)
            batch_static = batch_static.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_seq, batch_static)
            loss = criterion(logits, batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            train_losses.append(float(loss.item()))

        valid_y, valid_pred, valid_proba = collect_predictions(model, valid_loader, device)
        valid_metrics = metrics(valid_y, valid_pred, valid_proba)
        epoch_row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "valid_macro_f1": valid_metrics["macro_f1"],
            "valid_weighted_f1": valid_metrics["weighted_f1"],
            "valid_roc_auc": valid_metrics["roc_auc"],
            "valid_at_risk_recall": valid_metrics["at_risk_recall"],
        }
        history.append(epoch_row)
        print(json.dumps(epoch_row))

        if valid_metrics["macro_f1"] > best_valid_macro_f1 + 1e-8:
            best_valid_macro_f1 = valid_metrics["macro_f1"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                break

    if best_state is None:
        raise RuntimeError("No best model state was captured.")
    model.load_state_dict(best_state)

    outputs = {}
    for split_name, loader in [("train", train_loader), ("valid", valid_loader), ("test", test_loader)]:
        y_true, y_pred, y_proba = collect_predictions(model, loader, device)
        outputs[split_name] = metrics(y_true, y_pred, y_proba)
        outputs[split_name]["rows"] = int(len(y_true))

    model_path = MODEL_DIR / f"{args.experiment_id}.pt"
    if model_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing model: {model_path}")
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
        "best_epoch": best_epoch,
        "best_valid_macro_f1": best_valid_macro_f1,
        "history": history,
        "metrics": outputs,
        "model_path": str(model_path.relative_to(PROJECT_ROOT)),
    }
    save_json(RESULT_DIR / f"{args.experiment_id}.json", result)

    print("\nOFFICIAL TEST METRICS AT BEST VALID EPOCH")
    print(json.dumps(outputs["test"], indent=2))
    print(f"best_epoch={best_epoch}")
    print(f"Wrote result: {RESULT_DIR / (args.experiment_id + '.json')}")
    print(f"Wrote model: {model_path}")


if __name__ == "__main__":
    main()
