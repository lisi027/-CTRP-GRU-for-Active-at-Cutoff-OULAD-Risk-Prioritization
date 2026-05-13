from __future__ import annotations

import csv
import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = PROJECT_ROOT / "experiments" / "logs"
CONFIG_DIR = PROJECT_ROOT / "experiments" / "configs"
RESULT_DIR = PROJECT_ROOT / "experiments" / "results"
MANIFEST_PATH = PROJECT_ROOT / "experiments" / "results" / "baseline_matrix_manifest.csv"

WINDOWS = ["week04", "week08", "week12", "week16", "full"]
MODELS = ["logreg", "random_forest"]
SEEDS = [100, 42, 2026]
TASK = "binary"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="BL")
    parser.add_argument("--manifest_name", default="baseline_matrix_manifest.csv")
    parser.add_argument("--active_at_cutoff", action="store_true")
    parser.add_argument("--windows", nargs="+", default=WINDOWS)
    parser.add_argument(
        "--models",
        nargs="+",
        default=MODELS,
        choices=["logreg", "random_forest", "hist_gradient_boosting"],
    )
    return parser.parse_args()


def experiment_id(prefix: str, counter: int, model: str, window: str, seed: int) -> str:
    suffix = "_active" if prefix.upper().startswith("ACT") else ""
    return f"{prefix}{counter:03d}_{model}_{TASK}_{window}_seed{seed}{suffix}"


def main() -> None:
    args = parse_args()
    manifest_path = RESULT_DIR / args.manifest_name
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str | int]] = []
    counter = 1
    for model in args.models:
        for window in args.windows:
            for seed in SEEDS:
                exp_id = experiment_id(args.prefix, counter, model, window, seed)
                log_path = LOG_DIR / f"{exp_id}.log"
                config_path = CONFIG_DIR / f"{exp_id}.json"
                result_path = RESULT_DIR / f"{exp_id}.json"
                counter += 1

                row = {
                    "experiment_id": exp_id,
                    "model": model,
                    "task": TASK,
                    "window": window,
                    "seed": seed,
                    "active_at_cutoff": str(bool(args.active_at_cutoff)),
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
                    print(f"[SKIP] {exp_id} existing artifact found")
                    continue

                cmd = [
                    sys.executable,
                    str(PROJECT_ROOT / "scripts" / "train_baseline.py"),
                    "--experiment_id",
                    exp_id,
                    "--window",
                    window,
                    "--task",
                    TASK,
                    "--model",
                    model,
                    "--seed",
                    str(seed),
                ]
                if args.active_at_cutoff:
                    cmd.append("--active_at_cutoff")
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

    if manifest_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing manifest: {manifest_path}")
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote manifest: {manifest_path}")

    failures = [r for r in rows if r["status"] not in {"completed", "skipped_existing_artifact"}]
    if failures:
        print("Failures:")
        for row in failures:
            print(row)
        sys.exit(1)


if __name__ == "__main__":
    main()
