# ads-ml Phase 1

This phase is a production-shaped monolith: data boundaries, model code, evaluation, and a training entry point are separated, but run in one Python package.

## Run checks

```bash
python -m pytest
ruff check src tests pipelines
```

## Train the phase-1 baseline

Prepare time-split files first, then run:

```bash
python pipelines/03_train_baseline.py data/processed/train.csv data/processed/valid.csv
```

The command compares a constant average-CTR predictor with logistic regression and writes metrics to `artifacts/phase1_metrics.json`.

## Package layout

- `src/ads_ml/data/`: loading, validation, and time splits
- `src/ads_ml/models/`: model implementations and baselines
- `src/ads_ml/evaluation/`: metrics
- `pipelines/`: explicit runnable jobs
- `artifacts/`: generated outputs; not source code
- `experiments/`: human-readable learning log

This is not yet a production deployment. It intentionally does not add a database, feature store, scheduler, or service boundary before the offline baseline is trustworthy.
# ads-ml-fun
