"""
target_encoding.py
KFold-safe target encoding for high/medium-cardinality categorical columns
(event_cause, zone, corridor, junction) against a continuous target
(duration_min).

Why this exists
----------------
Plain LabelEncoder gives trees an arbitrary ordinal id per category, which is
weak signal. Mean-target encoding ("what's the historical average duration
for this cause/zone/corridor?") is a much stronger, business-meaningful
feature -- but naive target encoding leaks the row's own label into its own
feature if you fit and transform on the same rows.

This transformer fixes that the standard way ("double validation" /
out-of-fold target encoding):
  - fit_transform(X_train, y_train): internally splits the TRAINING data into
    K folds and encodes each fold using only the OTHER folds' statistics, so
    no row ever sees its own value baked into its own feature.
  - transform(X_other): used for validation/test/inference data. Uses the
    mapping fit on the *entire* training set (already safe, since these rows
    were never part of that fit).

A sklearn Pipeline / cross_val_score calls fit_transform() exactly once
during `.fit()` and transform() during `.predict()/.score()`, so wrapping
this in a Pipeline automatically gets leakage-safe behaviour across CV folds.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold


class KFoldTargetEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, cols, n_splits=5, smoothing=20, random_state=42):
        self.cols = cols
        self.n_splits = n_splits
        self.smoothing = smoothing
        self.random_state = random_state

    def _smoothed_map(self, x_col, y, global_mean):
        stats = y.groupby(x_col).agg(["mean", "count"])
        smoothed = (
            stats["mean"] * stats["count"] + global_mean * self.smoothing
        ) / (stats["count"] + self.smoothing)
        return smoothed.to_dict()

    def fit(self, X, y=None):
        X = pd.DataFrame(X, columns=self.cols).reset_index(drop=True)
        y = pd.Series(np.asarray(y), dtype=float).reset_index(drop=True)
        self.global_mean_ = float(y.mean())
        self.mappings_ = {col: self._smoothed_map(X[col], y, self.global_mean_) for col in self.cols}
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.cols).reset_index(drop=True)
        out = np.zeros((len(X), len(self.cols)), dtype=float)
        for i, col in enumerate(self.cols):
            out[:, i] = X[col].astype(str).map(self.mappings_[col]).fillna(self.global_mean_).values
        return out

    def fit_transform(self, X, y=None):
        X = pd.DataFrame(X, columns=self.cols).reset_index(drop=True)
        y = pd.Series(np.asarray(y), dtype=float).reset_index(drop=True)
        # Final mapping (used later at inference time) is fit on ALL rows passed in.
        self.fit(X, y)

        # Out-of-fold encoding for the rows we're transforming right now, so a
        # row's own value never leaks into its own engineered feature.
        out = np.zeros((len(X), len(self.cols)), dtype=float)
        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        for tr_idx, val_idx in kf.split(X):
            fold_mean = float(y.iloc[tr_idx].mean())
            for i, col in enumerate(self.cols):
                mapping = self._smoothed_map(X[col].iloc[tr_idx], y.iloc[tr_idx], fold_mean)
                out[val_idx, i] = X[col].iloc[val_idx].astype(str).map(mapping).fillna(fold_mean).values
        return out

    def get_feature_names(self):
        return [f"{c}_te" for c in self.cols]
