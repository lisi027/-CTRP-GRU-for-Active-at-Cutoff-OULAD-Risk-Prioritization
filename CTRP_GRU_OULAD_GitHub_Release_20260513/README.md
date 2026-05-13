# CTRP-GRU for Active-at-Cutoff OULAD Risk Prioritization

This repository contains the code needed to reproduce the model pipeline for:

**Active-at-Cutoff Temporal Risk Prioritization with Curriculum-Guided GRU for Online Learning Analytics**

The repository is intended to support model reproduction. It intentionally does **not** include manuscript files, review materials, experiment logs, generated result tables, trained model checkpoints, or the OULAD dataset itself.

## What Is Included

- Active-at-cutoff feature construction for OULAD.
- Weekly sequence construction for temporal models.
- Baseline model training scripts.
- GRU/LSTM/TCN/Transformer sequence training scripts.
- Curriculum-guided GRU training script.
- Summarization and audit scripts needed to regenerate result files.

## What Is Not Included

- Raw OULAD data files.
- Processed feature files.
- Saved experiment outputs.
- Saved model checkpoints.
- Manuscript PDF/source files.
- Internal experiment logs or submission materials.

These files are excluded so that the GitHub repository remains a clean reproduction codebase rather than a dump of local experiment artifacts.

## Dataset

Download the Open University Learning Analytics Dataset from the UCI Machine Learning Repository:

https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset

After extraction, place the raw CSV files here:

```text
data/raw/oulad_uci_extracted/
  assessments.csv
  courses.csv
  studentAssessment.csv
  studentInfo.csv
  studentRegistration.csv
  studentVle.csv
  vle.csv
```

Do not commit these files to GitHub.

## Environment

Python 3.12 was used in the local experiments. Install dependencies with:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For GPU training, install a PyTorch build matching your CUDA version instead of the CPU wheel listed in `requirements.txt`.

## Quick Reproduction

From the repository root:

```bash
python scripts/build_weekly_features.py
python scripts/build_sequence_features.py
```

Train a single Week 4 CTRP-GRU run:

```bash
python scripts/train_curriculum_sequence_model.py \
  --experiment_id CURR001_gru_curriculum_active_week04_seed100 \
  --target_window week04 \
  --model gru \
  --seed 100 \
  --stage_epochs 6 \
  --target_epochs 20 \
  --batch_size 512 \
  --hidden_dim 64 \
  --num_layers 1 \
  --dropout 0.2 \
  --patience 6
```

Run the full GRU curriculum matrix:

```bash
python scripts/run_curriculum_matrix.py \
  --prefix CURR \
  --manifest_name curriculum_gru_active_manifest.csv \
  --model gru
```

Run temporal baselines:

```bash
python scripts/run_sequence_matrix.py --prefix GRU --manifest_name sequence_gru_active_manifest.csv --model gru
python scripts/run_sequence_matrix.py --prefix LSTM --manifest_name sequence_lstm_active_manifest.csv --model lstm
python scripts/run_sequence_matrix.py --prefix TCN --manifest_name sequence_tcn_active_manifest.csv --model tcn
python scripts/run_sequence_matrix.py --prefix TRF --manifest_name sequence_transformer_active_manifest.csv --model transformer
```

Run tabular baselines:

```bash
python scripts/run_baseline_matrix.py
```

Summarize generated results:

```bash
python scripts/summarize_results.py --manifest baseline_active_matrix_manifest_v2.csv --out baseline_active_binary_summary.csv
python scripts/summarize_sequence_results.py --manifest sequence_gru_active_manifest.csv --out sequence_gru_active_summary.csv
python scripts/summarize_sequence_results.py --manifest curriculum_gru_active_manifest.csv --out curriculum_gru_active_summary.csv
python scripts/analyze_robustness.py
```

## Active-at-Cutoff Rule

For a cutoff day `t`, an enrollment is evaluated only if:

```text
date_registration <= t
and (date_unregistration is missing or date_unregistration > t)
```

Weekly behavior and assessment features use observations strictly before the cutoff:

```text
date < cutoff_day
```

This avoids evaluating students who had already withdrawn before the prediction date.

## Output Locations

Generated files are written locally to:

```text
data/processed/
experiments/configs/
experiments/results/
experiments/models/
experiments/logs/
```

These directories are ignored by Git except for `.gitkeep` placeholders.

## Citation

If this repository supports your work, please cite the associated article once it is published.

## License

Code is released under the MIT License. The OULAD dataset remains subject to its own terms and should be obtained from the official source.
