from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = PROJECT_ROOT / "experiments" / "logs"
CONFIG_DIR = PROJECT_ROOT / "experiments" / "configs"
RESULT_DIR = PROJECT_ROOT / "experiments" / "results"

WINDOWS = ["week04", "week08", "week12", "week16"]
SEEDS = [100, 42, 2026]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--manifest_name", required=True)
    parser.add_argument("--model", choices=["gru", "lstm", "tcn", "transformer"], required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--loss_type", choices=["weighted_ce", "focal", "ce_brier"], default="weighted_ce")
    parser.add_argument("--focal_gamma", type=float, default=2.0)
    parser.add_argument("--brier_lambda", type=float, default=0.2)
    parser.add_argument("--windows", nargs="+", default=WINDOWS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    manifest_path = RESULT_DIR / args.manifest_name
    if manifest_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing manifest: {manifest_path}")

    rows = []
    counter = 1
    for window in args.windows:
        for seed in SEEDS:
            exp_id = f"{args.prefix}{counter:03d}_{args.model}_binary_active_{window}_seed{seed}"
            counter += 1
            log_path = LOG_DIR / f"{exp_id}.log"
            config_path = CONFIG_DIR / f"{exp_id}.json"
            result_path = RESULT_DIR / f"{exp_id}.json"
            row = {
                "experiment_id": exp_id,
                "model": args.model,
                "task": "binary_active_at_cutoff",
                "window": window,
                "seed": seed,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "hidden_dim": args.hidden_dim,
                "num_layers": args.num_layers,
                "dropout": args.dropout,
                "patience": args.patience,
                "loss_type": args.loss_type,
                "focal_gamma": args.focal_gamma,
                "brier_lambda": args.brier_lambda,
                "log_path": str(log_path.relative_to(PROJECT_ROOT)),
                "config_path": str(config_path.relative_to(PROJECT_ROOT)),
                "result_path": str(result_path.relative_to(PROJECT_ROOT)),
                "started_at": datetime.now().isoformat(timespec="seconds"),
                "finished_at": "",
                "status": "",
                "return_code": "",
            }
            if log_path.exists() or config_path.exists() or result_path.exists():
                row["status"] = "skipped_existing_artifact"
                rows.append(row)
                print(f"[SKIP] {exp_id}")
                continue

            cmd = [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "train_sequence_model.py"),
                "--experiment_id",
                exp_id,
                "--window",
                window,
                "--model",
                args.model,
                "--seed",
                str(seed),
                "--epochs",
                str(args.epochs),
                "--batch_size",
                str(args.batch_size),
                "--hidden_dim",
                str(args.hidden_dim),
                "--num_layers",
                str(args.num_layers),
                "--dropout",
                str(args.dropout),
                "--patience",
                str(args.patience),
                "--loss_type",
                args.loss_type,
                "--focal_gamma",
                str(args.focal_gamma),
                "--brier_lambda",
                str(args.brier_lambda),
            ]
            print(f"[START] {exp_id}")
            with log_path.open("w", encoding="utf-8") as log:
                log.write(f"COMMAND: {' '.join(cmd)}\n")
                log.write(f"STARTED_AT: {row['started_at']}\n\n")
                log.flush()
                completed = subprocess.run(
                    cmd,
                    cwd=PROJECT_ROOT.parent,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
            row["return_code"] = completed.returncode
            row["finished_at"] = datetime.now().isoformat(timespec="seconds")
            row["status"] = "completed" if completed.returncode == 0 else "failed"
            rows.append(row)
            print(f"[{row['status'].upper()}] {exp_id} return_code={completed.returncode}")

    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote manifest: {manifest_path}")

    failures = [row for row in rows if row["status"] not in {"completed", "skipped_existing_artifact"}]
    if failures:
        print("Failures:")
        for row in failures:
            print(row)
        sys.exit(1)


if __name__ == "__main__":
    main()
