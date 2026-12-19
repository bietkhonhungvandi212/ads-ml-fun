import pandas as pd
import pytest

from ads_ml.data.splits import assign_split, time_split


def test_boundaries():
    hour = pd.Series(["14102100", "14102823", "14102900", "14102923", "14103000", "14103023"])
    assert assign_split(hour).tolist() == ["train", "train", "valid", "valid", "test", "test"]


def test_outside_range_raises():
    df = pd.DataFrame({"hour": ["14102100", "14103100"]})
    with pytest.raises(ValueError):
        time_split(df)


def test_bad_days_raise():
    with pytest.raises(ValueError):
        assign_split(pd.Series(["14102100"]), train_end="141029", valid_day="141029")


def test_no_overlap_and_custom_days():
    df = pd.DataFrame({"hour": ["15010100", "15010200", "15010300"]})
    tr, va, te = time_split(df, train_end="150101", valid_day="150102", test_day="150103")
    assert (len(tr), len(va), len(te)) == (1, 1, 1)
