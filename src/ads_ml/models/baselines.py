"""Simple reference predictors used to validate model evaluation."""

import numpy as np
import pandas as pd


class ConstantCTR:
    """Predict the click rate observed in the training labels."""

    def fit(self, y) -> "ConstantCTR":
        y = np.asarray(y, dtype=float)
        if y.size == 0 or not np.isfinite(y).all() or not np.all((0 <= y) & (y <= 1)):
            raise ValueError("y must contain at least one finite binary label")
        self.ctr_ = float(y.mean())
        if not 0 < self.ctr_ < 1:
            raise ValueError("training labels must contain both classes")
        return self

    def predict_proba(self, X) -> np.ndarray:
        if not hasattr(self, "ctr_"):
            raise RuntimeError("fit the predictor before predicting")
        return np.repeat([[1 - self.ctr_, self.ctr_]], len(X), axis=0)

    def predict_ctr(self, X) -> pd.Series:
        return pd.Series(self.predict_proba(X)[:, 1], index=X.index, name="ctr")
