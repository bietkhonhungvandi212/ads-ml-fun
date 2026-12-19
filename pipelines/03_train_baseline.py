"""Phase-1 training entry point: constant baseline and LR report."""

import argparse
import json
from pathlib import Path

import pandas as pd

from ads_ml.data.validation import validate_frame
from ads_ml.evaluation.metrics import calibration_ratio, log_loss, normalized_entropy
from ads_ml.features import OneHotPreprocessor
from ads_ml.models.baseline_lr import build_model, train_and_report
from ads_ml.models.baselines import ConstantCTR


def evaluate_constant(train: pd.DataFrame, valid: pd.DataFrame, target: str) -> dict:
    predictor = ConstantCTR().fit(train[target])
    probabilities = predictor.predict_proba(valid.drop(columns=[target]))[:, 1]
    ctr = float(train[target].mean())
    return {
        "log_loss": log_loss(valid[target], probabilities),
        "ne": normalized_entropy(valid[target], probabilities, ctr),
        "calibration_ratio": calibration_ratio(valid[target], probabilities),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("train_csv")
    parser.add_argument("valid_csv")
    parser.add_argument("--target", default="click")
    parser.add_argument("--out", default="artifacts/phase1_metrics.json")
    args = parser.parse_args()

    train = pd.read_csv(args.train_csv)
    valid = pd.read_csv(args.valid_csv)
    validate_frame(train, required=[args.target], target=args.target)
    validate_frame(valid, required=[args.target], target=args.target)

    constant = evaluate_constant(train, valid, args.target)
    model = build_model(OneHotPreprocessor(target=args.target))
    lr = train_and_report(model, train, valid, target=args.target)["valid"]
    result = {"constant": constant, "logistic_regression": lr}

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
