# Reproducibility Notes

## Fixed Seeds

The paper experiments used seeds:

```text
100, 42, 2026
```

## Splitting

The scripts use stratified grouped cross-validation by `id_student`.

- Fold 0: test
- Fold 1: validation
- Remaining folds: training

This prevents the same student identifier from appearing across train, validation, and test splits.

## Model Selection

Neural checkpoints are selected using validation Macro-F1 only. Test metrics are computed once after selecting the best validation checkpoint.

## Curriculum Rule

For CTRP-GRU, longer observation windows initialize shorter target windows:

```text
Week 4:  Week 16 -> Week 12 -> Week 8 -> Week 4
Week 8:  Week 16 -> Week 12 -> Week 8
Week 12: Week 16 -> Week 12
```

Only target-window training students are used during curriculum pretraining. Validation and test students are never used during pretraining.

## Generated Artifacts

Generated outputs are intentionally not tracked by Git:

```text
data/processed/
experiments/configs/
experiments/results/
experiments/models/
experiments/logs/
```

