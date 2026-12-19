"""Small, stable public API for the learning project."""
from ads_ml.data import assign_split, load_avazu, load_avazu_sample, project_root, time_split, validate_frame
from ads_ml.evaluation import calibration_ratio, log_loss, normalized_entropy
from ads_ml.models import (
    ConstantCTR,
    build_model,
    coefficient_summary,
    load,
    predict_proba,
    report_table,
    save,
    summarize_reports,
    train_and_report,
)

__all__ = [
    "assign_split", "build_model", "calibration_ratio", "coefficient_summary",
    "ConstantCTR", "load_avazu",
    "load", "load_avazu", "load_avazu_sample", "log_loss", "normalized_entropy",
    "predict_proba", "project_root", "report_table", "save", "summarize_reports",
    "time_split", "train_and_report",
]
