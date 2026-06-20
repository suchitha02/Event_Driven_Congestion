"""
duration_model.py
A small, honest ensemble for the duration regressor.

Why an ensemble of two SHALLOW, heavily-regularized trees rather than one
deep model: cross-validation showed the available features (cause, zone,
corridor, time-of-day, peak/weekend flags) explain only a small slice of
real-world clearance time -- most of the variance comes from operational
factors this dataset doesn't capture (how fast a crew was dispatched,
weather at the moment, traffic density when responders arrived, etc).
A complex model on a weak signal overfits and actively hurts held-out R²;
a shallow, blended, regularized model is the honest, stable choice.

BlendedDurationRegressor is a thin sklearn-compatible wrapper around a
GradientBoostingRegressor + RandomForestRegressor blend so the whole thing
saves/loads as ONE joblib artifact instead of two.
"""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor


class BlendedDurationRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, gbr_weight=0.6, random_state=42):
        self.gbr_weight = gbr_weight
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        self.gbr_ = GradientBoostingRegressor(
            n_estimators=150, max_depth=2, learning_rate=0.02,
            subsample=0.7, min_samples_leaf=40, random_state=self.random_state,
        )
        self.rf_ = RandomForestRegressor(
            n_estimators=300, max_depth=3, min_samples_leaf=30,
            random_state=self.random_state,
        )
        self.gbr_.fit(X, y)
        self.rf_.fit(X, y)
        return self

    def predict(self, X):
        X = np.asarray(X)
        pred_gbr = self.gbr_.predict(X)
        pred_rf  = self.rf_.predict(X)
        blended  = self.gbr_weight * pred_gbr + (1 - self.gbr_weight) * pred_rf
        return np.clip(blended, a_min=0, a_max=None)

    @property
    def feature_importances_(self):
        return self.gbr_weight * self.gbr_.feature_importances_ + \
               (1 - self.gbr_weight) * self.rf_.feature_importances_
