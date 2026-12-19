# ads-ml 

This phase is a production-shaped monolith: data boundaries, model code, evaluation, and a training entry point are separated, but run in one Python package.

## Data

Datasets live in `data/` (gitignored) — download them manually:

- **Avazu CTR** → https://www.kaggle.com/c/avazu-ctr-prediction/data
  Accept the competition rules first (downloads return 403 otherwise), or use the Kaggle CLI: `kaggle competitions download -c avazu-ctr-prediction -p data/avazu-ctr-prediction && cd data/avazu-ctr-prediction && unzip '*.zip'`
  Expected files: `train.gz`, `test.gz`, `sampleSubmission.gz`.
- **FairJob** → Criteo fairness dataset (original file: `criteo_fairness_dataset_2024-01-01_2024-05-20.csv`, gzipped here as `data/fairjob.csv.gz`).
  TODO(owner): fill in the exact Criteo download URL you used.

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
