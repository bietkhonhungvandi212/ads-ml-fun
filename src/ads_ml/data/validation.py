"""Input checks kept at the data boundary."""

from collections.abc import Iterable

import pandas as pd


def validate_frame(df: pd.DataFrame, *, required: Iterable[str], target: str | None = None) -> None:
    """Raise a useful error before a dataset reaches feature or model code."""
    required = set(required)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("dataset must not be empty")
    if target and not set(df[target].dropna().unique()).issubset({0, 1}):
        raise ValueError(f"target '{target}' must contain only 0/1 values")
