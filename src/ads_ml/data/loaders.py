"""Shared data-loading helpers for Avazu notebooks and scripts."""
from pathlib import Path

import pandas as pd


def project_root() -> Path:
    """Find the repository root by locating ``pyproject.toml``."""
    for path in (Path.cwd(), *Path.cwd().parents):
        if (path / "pyproject.toml").exists():
            return path
    raise FileNotFoundError("could not find project root (pyproject.toml)")


def load_avazu(
    path: str | Path | None = None,
    *,
    nrows: int | None = None,
    usecols: list[str] | None = None,
    dtype: str = "str",
) -> pd.DataFrame:
    """Load Avazu rows and convert the target to integer.

    Args:
        path: gzip CSV path; defaults to ``data/avazu-ctr-prediction/train.gz``.
        nrows: optional number of rows from the beginning of the file.
        usecols: optional columns to read. ``click`` is added automatically.
        dtype: dtype passed to pandas for input columns; string is safest for IDs.
    """
    path = Path(path) if path else project_root() / "data/avazu-ctr-prediction/train.gz"
    columns = list(usecols) if usecols else None
    if columns and "click" not in columns:
        columns.append("click")
    df = pd.read_csv(path, nrows=nrows, usecols=columns, dtype=dtype)
    if "click" in df:
        df["click"] = df["click"].astype("int8")
    return df


def load_avazu_sample(
    path: str | Path | None = None,
    *,
    fraction: float = 0.001,
    chunksize: int = 500_000,
    seed: int = 42,
) -> pd.DataFrame:
    """Load a fixed-rate sample from every chunk, preserving all dates.

    This is for notebook experiments: it avoids the misleading first-hour-only sample.
    The full file is still scanned, but only approximately ``fraction`` is retained.
    """
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    path = Path(path) if path else project_root() / "data/avazu-ctr-prediction/train.gz"
    parts = []
    for chunk in pd.read_csv(path, dtype="str", chunksize=chunksize):
        parts.append(chunk.sample(frac=fraction, random_state=seed))
    df = pd.concat(parts, ignore_index=True)
    df["click"] = df["click"].astype("int8")
    return df
