"""Time-based split: train <= train_end < valid_day < test_day. Never shuffles."""
import pandas as pd

# Avazu defaults (YYMMDD): train 21-28 Oct, valid 29 Oct, test 30 Oct 2014.
# shortcut: single valid/test day, upgrade to rolling-window validation for longer data.


def assign_split(
    hour: pd.Series,
    train_end: str = "141028",
    valid_day: str = "141029",
    test_day: str = "141030",
) -> pd.Series:
    """Label each row 'train' / 'valid' / 'test' from `hour` (YYMMDDHH).

    YYMMDD strings sort like dates, so no datetime parsing is needed.
    Rows outside the three blocks get NaN.
    """
    if not train_end < valid_day < test_day:
        raise ValueError("need train_end < valid_day < test_day")
    day = hour.astype(str).str[:6]
    label = pd.Series(pd.NA, index=hour.index, dtype="object")
    label[day <= train_end] = "train"
    label[day == valid_day] = "valid"
    label[day == test_day] = "test"
    return label


def time_split(df: pd.DataFrame, hour_col: str = "hour", **days):
    """Return (train, valid, test). Raises if a row falls outside the blocks."""
    label = assign_split(df[hour_col], **days)
    if label.isna().any():
        raise ValueError(f"{int(label.isna().sum())} rows fall outside the split days")
    return tuple(df[label == k] for k in ("train", "valid", "test"))


# TODO(owner): add a rolling/expanding-window version that returns several (train, valid) folds.
