import numpy as np
import pytest

from ads_ml.evaluation.metrics import calibration_ratio, normalized_entropy


def test_ne_constant_train_ctr_is_one():
    y = np.array([1, 0, 0, 0])
    assert normalized_entropy(y, np.full(4, 0.25), train_ctr=0.25) == pytest.approx(1.0)


def test_ne_better_model_below_one():
    y = np.array([1, 0, 0, 0])
    p = np.array([0.9, 0.1, 0.1, 0.1])
    assert normalized_entropy(y, p, train_ctr=0.25) < 1.0


def test_ne_bad_train_ctr_raises():
    with pytest.raises(ValueError):
        normalized_entropy([1, 0], [0.5, 0.5], train_ctr=0.0)


def test_calibration_ratio():
    y = np.array([1, 0, 0, 0])
    assert calibration_ratio(y, np.full(4, 0.25)) == pytest.approx(1.0)
    assert calibration_ratio(y, np.full(4, 0.5)) == pytest.approx(2.0)
