"""Calibration-aware CTR metrics: normalized entropy (NE) and calibration ratio."""
import numpy as np

EPS = 1e-15  # keeps p away from exactly 0 or 1, so log() never returns -inf


def log_loss(y, p) -> float:
    """Average negative log-likelihood of the predictions. Lower is better.

    Args:
        y: true labels, 0 (no click) or 1 (click), one per impression.
        p: predicted click probabilities in [0, 1], same length as y.
            Values are clipped to [EPS, 1 - EPS] before taking the log.

    Returns:
        A single float. A confident wrong prediction is punished heavily.
    """
    y, p = np.asarray(y, dtype=float), np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def normalized_entropy(y, p, train_ctr: float) -> float:
    """Log-loss divided by the log-loss of always predicting the train CTR (NE).

    It scales the loss by how hard the data is, so you can compare days and datasets.
    1.0 means no better than the constant baseline; lower is better.

    Args:
        y: true labels (0/1) of the set you evaluate on (valid or test).
        p: predicted click probabilities for that same set.
        train_ctr: click rate of the TRAIN split, a float strictly between 0 and 1.
            It defines the baseline. Do not compute it from y: that leaks the eval labels.

    Returns:
        log_loss(y, p) / H(train_ctr), where H is the entropy
        -(c*log(c) + (1-c)*log(1-c)) with c = train_ctr.

    Raises:
        ValueError: if train_ctr is not in (0, 1).
    """
    if not 0 < train_ctr < 1:
        raise ValueError("train_ctr must be in (0, 1)")
    h = -(train_ctr * np.log(train_ctr) + (1 - train_ctr) * np.log(1 - train_ctr))
    return log_loss(y, p) / float(h)


def calibration_ratio(y, p) -> float:
    """Mean predicted CTR divided by actual CTR. 1.0 means the average probability is right.

    Above 1.0 the model over-predicts clicks; below 1.0 it under-predicts.
    This matters because pCTR is multiplied by the bid.

    Args:
        y: true labels (0/1) of the evaluation set.
        p: predicted click probabilities for that same set.

    Returns:
        mean(p) / mean(y). Undefined (division by zero) if y has no clicks.
    """
    return float(np.mean(p) / np.mean(y))


# TODO(owner): calibration by bucket (reliability table): ratio per predicted-probability decile.
