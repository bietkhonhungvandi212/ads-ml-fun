"""Logistic-regression CTR model and evaluation."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from ads_ml.evaluation.metrics import calibration_ratio, log_loss, normalized_entropy

TARGET = "click"


def build_model(preprocess, *, max_iter: int = 1000) -> Pipeline:
    """Build a logistic-regression pipeline from caller-provided preprocessing.

    Args:
        preprocess: fitted or unfitted sklearn transformer/pipeline. It is fitted
            together with logistic regression by ``train_and_report``.
        max_iter: maximum optimizer iterations.
    """
    return Pipeline([
        ("preprocess", preprocess),
        ("classifier", LogisticRegression(max_iter=max_iter, solver="lbfgs")),
    ])


def train_and_report(
    model: Pipeline,
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    *,
    test_df: pd.DataFrame | None = None,
    target: str = TARGET,
) -> dict[str, dict[str, float]]:
    """Fit on train and report log-loss, NE and calibration ratio.

    The NE denominator uses only the training CTR. The test set is evaluated only
    when explicitly passed, so model choices can be made from validation first.
    """
    for name, df in [("train", train_df), ("valid", valid_df)]:
        if target not in df:
            raise ValueError(f"missing target column '{target}' in {name} data")
    y_train = train_df[target]
    train_ctr = float(y_train.mean())
    model.fit(train_df.drop(columns=[target]), y_train)

    def evaluate(df: pd.DataFrame) -> dict[str, float]:
        y = df[target]
        probabilities = model.predict_proba(df.drop(columns=[target]))[:, 1]
        return {
            "log_loss": log_loss(y, probabilities),
            "ne": normalized_entropy(y, probabilities, train_ctr),
            "calibration_ratio": calibration_ratio(y, probabilities),
        }

    report = {"train": evaluate(train_df), "valid": evaluate(valid_df)}
    if test_df is not None:
        if target not in test_df:
            raise ValueError(f"missing target column '{target}' in test data")
        report["test"] = evaluate(test_df)
    return report


def report_table(*reports: dict[str, dict[str, float]], names: list[str] | None = None) -> pd.DataFrame:
    """Format one or more metric reports as a readable table.

    Args:
        reports: outputs from ``train_and_report``.
        names: optional model names, one per report. Defaults to ``model_1``, etc.

    Returns:
        A DataFrame with one row per model/split and metrics as columns.
    """
    if names is not None and len(names) != len(reports):
        raise ValueError("names must have one name per report")
    names = names or [f"model_{i}" for i in range(1, len(reports) + 1)]
    rows = []
    for name, report in zip(names, reports):
        for split, metrics in report.items():
            rows.append({"model": name, "split": split, **metrics})
    return pd.DataFrame(rows).set_index(["model", "split"])


def summarize_reports(
    *reports: dict[str, dict[str, float]], names: list[str] | None = None
) -> pd.DataFrame:
    """Summarize each model using validation metrics and train-to-valid changes.

    Args:
        reports: outputs from ``train_and_report``.
        names: optional model names, one per report.

    Returns:
        One row per model with validation metrics and generalization gaps.
    """
    if names is not None and len(names) != len(reports):
        raise ValueError("names must have one name per report")
    names = names or [f"model_{i}" for i in range(1, len(reports) + 1)]
    rows = []
    for name, report in zip(names, reports):
        train, valid = report["train"], report["valid"]
        rows.append({
            "model": name,
            "valid_log_loss": valid["log_loss"],
            "valid_ne": valid["ne"],
            "valid_calibration_ratio": valid["calibration_ratio"],
            "log_loss_gap": valid["log_loss"] - train["log_loss"],
            "ne_gap": valid["ne"] - train["ne"],
        })
    return pd.DataFrame(rows).set_index("model")


def coefficient_summary(model: Pipeline) -> pd.DataFrame:
    """Return coefficients and odds ratios from the fitted regularized model."""
    preprocessor = model.named_steps["preprocess"]
    classifier = model.named_steps["classifier"]
    coefficients = classifier.coef_[0]
    try:
        feature_names = preprocessor.get_feature_names_out()
    except AttributeError:
        feature_names = [f"feature_{i}" for i in range(len(coefficients))]
    return pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefficients,
        "odds_ratio": np.exp(coefficients),
    }).sort_values("coefficient", ascending=False).set_index("feature")


def predict_proba(model: Pipeline, df: pd.DataFrame, *, target: str = TARGET) -> pd.Series:
    """Predict click probabilities for rows that may include the target column."""
    probabilities = model.predict_proba(df.drop(columns=[target], errors="ignore"))[:, 1]
    return pd.Series(probabilities, index=df.index, name="ctr")


def save(model: Pipeline, path: str | Path) -> None:
    """Save a fitted model to a joblib file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load(path: str | Path) -> Pipeline:
    """Load a joblib model."""
    return joblib.load(path)
