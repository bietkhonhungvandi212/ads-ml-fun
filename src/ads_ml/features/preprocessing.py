"""Reusable categorical encoders and preprocessing for the phase-1 baseline."""
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction import FeatureHasher
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


def hash_tokens(df):
    # Convert rows into feature=value tokens for hashing.
    return [{f"{column}={row[column]}": 1.0 for column in df.columns} for _, row in df.iterrows()]


class FeaturePreprocessor(BaseEstimator, TransformerMixin, ABC):
    """Interface for preprocessors accepted by ``build_model``."""

    # Every preprocessor must learn its rules from training data.
    @abstractmethod
    def fit(self, X, y=None):
        """Fit preprocessing state using training features and, when needed, labels."""

    # Every preprocessor must apply its learned rules to new data.
    @abstractmethod
    def transform(self, X):
        """Transform features without reading their target column."""


class _ColumnPreprocessor(FeaturePreprocessor):
    def __init__(self, target="click"):
        # Remember the label column so it is not accidentally used as a feature.
        self.target = target

    def _features(self, X):
        # Remove labels and identifiers before creating model features.
        return X.drop(columns=[self.target, "id"], errors="ignore")

    def _columns(self, X):
        # Split the remaining columns into categorical and numeric groups.
        features = self._features(X)
        return (
            features.select_dtypes(exclude="number").columns.tolist(),
            features.select_dtypes(include="number").columns.tolist(),
        )


class OneHotPreprocessor(_ColumnPreprocessor):
    """One-hot encode categoricals and standardize numeric features."""

    def fit(self, X, y=None):
        # Learn category mappings and numeric scaling from training data.
        categorical, numeric = self._columns(X)
        self.categorical_ = categorical
        self.numeric_ = numeric
        self.transformer_ = ColumnTransformer([
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("numeric", StandardScaler(), numeric),
        ], sparse_threshold=1.0)
        self.transformer_.fit(self._features(X), y)
        return self

    def transform(self, X):
        # Apply the mappings learned during fit() to new rows.
        return self.transformer_.transform(self._features(X))

    def get_feature_names_out(self, input_features=None):
        # Expose the generated names for coefficient inspection and debugging.
        return self.transformer_.get_feature_names_out()


class HashPreprocessor(_ColumnPreprocessor):
    """Hash selected high-cardinality categoricals and one-hot encode the rest."""

    def __init__(self, high_cardinality=(), n_features=2**16, target="click"):
        # Store configuration; the actual mappings are learned later in fit().
        super().__init__(target=target)
        self.high_cardinality = high_cardinality
        self.n_features = n_features

    def fit(self, X, y=None):
        # Choose hashed columns and build the combined preprocessing pipeline.
        features = self._features(X)
        categorical, numeric = self._columns(X)
        self.hashed_ = [c for c in self.high_cardinality if c in features]
        self.categorical_ = [c for c in categorical if c not in self.hashed_]
        self.numeric_ = numeric
        transformers = [
            ("categorical", OneHotEncoder(handle_unknown="ignore"), self.categorical_),
            ("numeric", StandardScaler(), self.numeric_),
        ]
        if self.hashed_:
            transformers.append((
                "hashed",
                Pipeline([
                    ("tokens", FunctionTransformer(hash_tokens, validate=False)),
                    ("hasher", FeatureHasher(
                        n_features=self.n_features,
                        input_type="dict",
                        alternate_sign=False,
                    )),
                ]),
                self.hashed_,
            ))
        self.transformer_ = ColumnTransformer(transformers, sparse_threshold=1.0)
        self.transformer_.fit(features, y)
        return self

    def transform(self, X):
        return self.transformer_.transform(self._features(X))

    def get_feature_names_out(self, input_features=None):
        # Expose names from the underlying column transformer.
        return self.transformer_.get_feature_names_out()


class TargetEncodePreprocessor(_ColumnPreprocessor):
    """Leakage-safe smoothed target encoding with out-of-fold training values."""

    def __init__(self, alpha=10, n_splits=5, random_state=42, target="click"):
        # Store smoothing and cross-validation settings for target encoding.
        super().__init__(target=target)
        self.alpha = alpha
        self.n_splits = n_splits
        self.random_state = random_state

    def _fit_statistics(self, X, y):
        # Calculate smoothed CTR statistics for each categorical value.
        features = self._features(X)
        self.global_ctr_ = float(np.asarray(y, dtype=float).mean())
        self.statistics_ = {}
        # Build one smoothed category-to-CTR mapping for each categorical column.
        for column in self.categorical_:
            grouped = pd.DataFrame({"value": features[column], "target": y}).groupby(
                "value", dropna=False
            )["target"]
            counts = grouped.count()
            means = grouped.mean()
            self.statistics_[column] = (
                counts * means + self.alpha * self.global_ctr_
            ) / (counts + self.alpha)

    def _encode_with(self, X, global_ctr, statistics):
        # Replace categories with CTRs; unseen values use the global CTR.
        features = self._features(X)
        encoded = pd.DataFrame(index=X.index)
        # Map known categories and use the global CTR for unseen categories.
        for column in self.categorical_:
            encoded[column] = features[column].map(statistics[column]).fillna(global_ctr)
        return pd.concat([features[self.numeric_].astype(float), encoded], axis=1)

    def fit(self, X, y=None):
        # Learn full-training statistics for validation and test data.
        if y is None:
            raise ValueError("TargetEncodePreprocessor.fit requires y")
        _, self.numeric_ = self._columns(X)
        self.categorical_ = self._columns(X)[0]
        # Save the final statistics used by transform() on future data.
        self._fit_statistics(X, y)
        self.scaler_ = StandardScaler()
        self.scaler_.fit(self._encode_with(X, self.global_ctr_, self.statistics_))
        return self

    def fit_transform(self, X, y=None, **fit_params):
        # 1. Separate numeric and categorical columns.
        if y is None:
            raise ValueError("TargetEncodePreprocessor.fit_transform requires y")
        _, self.numeric_ = self._columns(X)
        self.categorical_ = self._columns(X)[0]
        y = pd.Series(y, index=X.index)

        # 2. Create an empty table for the out-of-fold encodings.
        oof = pd.DataFrame(index=X.index, columns=self.categorical_, dtype=float)

        # 3. Split the training data into stratified folds.
        splitter = StratifiedKFold(
            n_splits=self.n_splits, shuffle=True, random_state=self.random_state
        )
        for fit_idx, holdout_idx in splitter.split(X, y):
            # Use one part to learn the mapping and the other part to test it.
            X_fit, X_holdout = X.iloc[fit_idx], X.iloc[holdout_idx]
            y_fit = y.iloc[fit_idx]

            # Calculate the overall target rate for this fold's training data.
            global_ctr = float(y_fit.mean())

            # Calculate a smoothed target-rate mapping for every category column.
            stats = {}
            for column in self.categorical_:
                grouped = pd.DataFrame({"value": X_fit[column], "target": y_fit}).groupby(
                    "value", dropna=False
                )["target"]
                counts = grouped.count()
                means = grouped.mean()
                # Rare categories are pulled closer to the overall target rate.
                stats[column] = (counts * means + self.alpha * global_ctr) / (counts + self.alpha)

            # Encode the holdout rows using a mapping that did not see their labels.
            oof.iloc[holdout_idx] = self._encode_with(
                X_holdout, global_ctr, stats
            )[self.categorical_].to_numpy()

        # 4. Fit the final mapping on all training rows for future data.
        self._fit_statistics(X, y)

        # 5. Learn scaling parameters for numeric and encoded features.
        self.scaler_ = StandardScaler()
        oof_features = pd.concat([X[self.numeric_].astype(float), oof], axis=1)
        self.scaler_.fit(oof_features)

        # Return the leakage-safe features used to train the classifier.
        return self.scaler_.transform(oof_features)

    def transform(self, X):
        # Apply learned statistics and scaling to validation or test rows.
        encoded = self._encode_with(X, self.global_ctr_, self.statistics_)
        return self.scaler_.transform(encoded)

    def get_feature_names_out(self, input_features=None):
        # Return names for numeric and target-encoded columns.
        return np.asarray(self.numeric_ + self.categorical_, dtype=object)

