"""LightGBM model over the M2 feature matrix (ARCHITECTURE.md sec 5 M-2).
Matches ClimatologyModel/P533Model's shape by convention: .fit(labels_with_
features) -> self, .predict(features) -> features + p_open. No shared base
class. Isotonic calibration is fit on a held-out time-tail slice of the
training data (never the eval set), per docs/SPEC-labeling.md sec 4.5's
requirement that sample_weight feed both the booster and the calibrator.

Persistence lives in `propagation.models.bundle` (PRO-27): a pickle-free,
SHA-256-verified model bundle holding one booster and one JSON isotonic
calibrator per horizon. The early-stopping round is stored on the model and
passed to every predict, so a loaded booster uses the same tree count as the
fitted one.
"""
from __future__ import annotations

import lightgbm as lgb
import polars as pl
from sklearn.isotonic import IsotonicRegression

from propagation.features.matrix import FEATURE_COLUMNS
from propagation.models.calibration import IsotonicCalibrator

_LGB_PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "learning_rate": 0.05,
    "num_leaves": 127,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "seed": 42,
    "verbosity": -1,
}
_CALIBRATION_TAIL_FRACTION = 0.15


class GBTModel:
    model_id = "gbt"

    def __init__(self) -> None:
        self._booster: lgb.Booster | None = None
        self._calibrator: IsotonicCalibrator | None = None
        self._best_iteration: int | None = None

    @classmethod
    def from_parts(
        cls, booster: lgb.Booster, calibrator: IsotonicCalibrator, best_iteration: int
    ) -> "GBTModel":
        """Rebuild a fitted model from its parts (used by ModelBundle.load)."""
        n_iter = booster.current_iteration()
        if isinstance(best_iteration, bool) or not isinstance(best_iteration, int) or not (
            1 <= best_iteration <= n_iter
        ):
            raise ValueError(
                f"best_iteration must be an integer from 1 to {n_iter} (the booster's "
                f"iteration count), got {best_iteration!r}"
            )
        model = cls()
        model._booster = booster
        model._calibrator = calibrator
        model._best_iteration = best_iteration
        return model

    @property
    def booster(self) -> lgb.Booster:
        if self._booster is None:
            raise RuntimeError("model is not fitted")
        return self._booster

    @property
    def calibrator(self) -> IsotonicCalibrator:
        if self._calibrator is None:
            raise RuntimeError("model is not fitted")
        return self._calibrator

    @property
    def best_iteration(self) -> int:
        if self._best_iteration is None:
            raise RuntimeError("model is not fitted")
        return self._best_iteration

    @property
    def num_trees(self) -> int:
        return self.booster.num_trees()

    @property
    def is_fitted(self) -> bool:
        return self._booster is not None and self._calibrator is not None and self._best_iteration is not None

    def fit(self, train_features: pl.DataFrame) -> "GBTModel":
        """`train_features` must carry FEATURE_COLUMNS, `open`, and
        `sample_weight`, already time-sorted is not required (sorted
        internally by window_start if present) -- split the time tail off
        for early stopping + calibration, never touching the eval set."""
        df = train_features
        if "window_start" in df.columns:
            df = df.sort("window_start")
        n = df.height
        n_tail = max(1, int(n * _CALIBRATION_TAIL_FRACTION))
        fit_part, tail_part = df.head(n - n_tail), df.tail(n_tail)

        X_fit = fit_part.select(FEATURE_COLUMNS).to_numpy()
        y_fit = fit_part["open"].cast(float).to_numpy()
        w_fit = fit_part["sample_weight"].to_numpy()
        X_tail = tail_part.select(FEATURE_COLUMNS).to_numpy()
        y_tail = tail_part["open"].cast(float).to_numpy()
        w_tail = tail_part["sample_weight"].to_numpy()

        train_set = lgb.Dataset(X_fit, label=y_fit, weight=w_fit, feature_name=FEATURE_COLUMNS)
        valid_set = lgb.Dataset(X_tail, label=y_tail, weight=w_tail, reference=train_set)
        booster = lgb.train(
            _LGB_PARAMS, train_set, num_boost_round=2000, valid_sets=[valid_set],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )
        best_iteration = booster.best_iteration if booster.best_iteration > 0 else booster.current_iteration()

        raw_tail_pred = booster.predict(X_tail, num_iteration=best_iteration)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(raw_tail_pred, y_tail, sample_weight=w_tail)
        self._booster = booster
        self._calibrator = IsotonicCalibrator.from_sklearn(iso)
        self._best_iteration = best_iteration
        return self

    def predict(self, features: pl.DataFrame) -> pl.DataFrame:
        if not self.is_fitted:
            raise RuntimeError("call fit() (or ModelBundle.load()) before predict()")
        X = features.select(FEATURE_COLUMNS).to_numpy()
        raw = self._booster.predict(X, num_iteration=self._best_iteration)
        calibrated = self._calibrator.predict(raw)
        return features.with_columns(pl.Series("p_open", calibrated, dtype=pl.Float64))
