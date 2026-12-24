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

PRO-32: `fit` has two input paths. A small in-memory frame takes the dense
path (one numpy copy of the matrix, as before). A month-scale matrix
persisted to time-ordered Parquet files takes `fit(parquet_paths=[...])`,
which trains through a `lightgbm.Sequence` that reads 100,000-row float64
batches, so the full feature matrix is never held in memory at once. Both
paths keep the last 15% of rows by time out of the training Dataset: it is
the early-stopping and calibration set only. `predict` scores in row
batches of `batch_size` for the same reason.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import lightgbm as lgb
import numpy as np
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
# Rows per Parquet read on the batch-loading fit path and per booster call in
# predict: 100,000 rows x 74 float64 features is about 59 MB per batch.
_BATCH_ROWS = 100_000
_PARQUET_REQUIRED_COLUMNS = [*FEATURE_COLUMNS, "open", "sample_weight", "window_start"]


def _parquet_row_counts(paths: list[str]) -> list[int]:
    return [int(pl.scan_parquet(p).select(pl.len()).collect().item()) for p in paths]


class _ParquetSequence(lgb.Sequence):
    """FEATURE_COLUMNS of the global rows `[start, stop)` of the concatenated
    Parquet files, served to LightGBM in float64 batches.

    LightGBM reads `batch_size` slices to push rows into its Dataset, and
    single rows (sorted integer indices, possibly `np.int32`) to sample for
    binning. Single rows come from a block cache aligned to `batch_size`, so
    the sampler costs one pass over the files. lightgbm 4.7 rejects float32
    sampled rows, so every read is float64.
    """

    batch_size = _BATCH_ROWS

    def __init__(self, paths: Sequence[str | Path], row_range: tuple[int, int]) -> None:
        self._paths = [str(p) for p in paths]
        counts = _parquet_row_counts(self._paths)
        self._file_starts = [0]
        for count in counts:
            self._file_starts.append(self._file_starts[-1] + count)
        start, stop = row_range
        if not 0 <= start <= stop <= self._file_starts[-1]:
            raise ValueError(
                f"row_range {row_range!r} is outside the files' {self._file_starts[-1]} rows"
            )
        self._start = start
        self._stop = stop
        self._cached_block: int | None = None
        self._cache: np.ndarray | None = None

    def __len__(self) -> int:
        return self._stop - self._start

    def _read_global(self, lo: int, hi: int) -> np.ndarray:
        parts = []
        for i, path in enumerate(self._paths):
            file_lo, file_hi = self._file_starts[i], self._file_starts[i + 1]
            take_lo, take_hi = max(lo, file_lo), min(hi, file_hi)
            if take_lo < take_hi:
                frame = (
                    pl.scan_parquet(path)
                    .select(FEATURE_COLUMNS)
                    .slice(take_lo - file_lo, take_hi - take_lo)
                    .collect()
                )
                parts.append(np.ascontiguousarray(frame.to_numpy(), dtype=np.float64))
        if not parts:
            return np.empty((0, len(FEATURE_COLUMNS)), dtype=np.float64)
        return parts[0] if len(parts) == 1 else np.vstack(parts)

    def __getitem__(self, idx: int | np.integer | slice) -> np.ndarray:
        if isinstance(idx, slice):
            start, stop, step = idx.indices(len(self))
            if step != 1:
                raise ValueError("_ParquetSequence supports only contiguous slices")
            return self._read_global(self._start + start, self._start + max(start, stop))
        if isinstance(idx, (int, np.integer)) and not isinstance(idx, bool):
            i = int(idx)
            if i < 0:
                i += len(self)
            if not 0 <= i < len(self):
                raise IndexError(f"row {idx} is out of range for {len(self)} rows")
            block = i // self.batch_size
            if self._cached_block != block or self._cache is None:
                lo = block * self.batch_size
                hi = min(lo + self.batch_size, len(self))
                self._cache = self._read_global(self._start + lo, self._start + hi)
                self._cached_block = block
            # A copy, not a view: LightGBM's sampler keeps up to 200,000 rows,
            # and views would pin every cached block they came from.
            return self._cache[i - block * self.batch_size].copy()
        raise TypeError(f"_ParquetSequence indices must be int or slice, got {type(idx)!r}")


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

    def fit(
        self,
        train_features: pl.DataFrame | None = None,
        *,
        parquet_paths: Sequence[Path | str] | None = None,
    ) -> "GBTModel":
        """Fit on exactly one input.

        `train_features` (the in-memory path, for small frames) must carry
        FEATURE_COLUMNS, `open`, and `sample_weight`; it need not be
        time-sorted (it is sorted by window_start when present and unsorted).

        `parquet_paths` (the batch-loading path, for month-scale matrices)
        are Parquet files whose concatenation, in the given order, carries
        FEATURE_COLUMNS, `open`, `sample_weight` and a non-decreasing
        `window_start`. The matrix is read in batches and never held whole.

        Either way the last 15% of rows by time is split off for early
        stopping + calibration and never fits trees; the eval set is never
        touched."""
        if (train_features is None) == (parquet_paths is None):
            raise ValueError("fit() takes exactly one of train_features or parquet_paths")
        if parquet_paths is not None:
            return self._fit_from_parquet(parquet_paths)
        df = train_features
        # build_feature_matrix output is already time-sorted; skipping the sort
        # there avoids a full copy of the matrix (PRO-32).
        if "window_start" in df.columns and not df["window_start"].is_sorted():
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
        self._set_fitted(booster, best_iteration, raw_tail_pred, y_tail, w_tail)
        return self

    def _fit_from_parquet(self, parquet_paths: Sequence[Path | str]) -> "GBTModel":
        if isinstance(parquet_paths, (str, Path)):
            raise ValueError("parquet_paths must be a list of paths, not a single path")
        paths = [str(p) for p in parquet_paths]
        if not paths:
            raise ValueError("parquet_paths is empty: pass at least one Parquet file")
        for path in paths:
            names = set(pl.scan_parquet(path).collect_schema().names())
            missing = [c for c in _PARQUET_REQUIRED_COLUMNS if c not in names]
            if missing:
                raise ValueError(f"{path} is missing required columns: {missing}")

        # Only window_start (8 B per row) is scanned for the order check. Files
        # may differ in time unit or in the numeric type of `open`/`sample_weight`,
        # so each file is normalised before the concat.
        window_start = pl.concat(
            [
                pl.scan_parquet(p).select(pl.col("window_start").dt.cast_time_unit("us"))
                for p in paths
            ],
            how="vertical_relaxed",
        ).collect()["window_start"]
        if window_start.null_count() > 0 or not window_start.is_sorted():
            raise ValueError(
                "window_start across parquet_paths (concatenated in the given order) must be "
                "non-null and non-decreasing so the last 15% of rows is the time tail; pass "
                "the files in time order, or use the in-memory path fit(train_features), "
                "which sorts"
            )
        n = window_start.len()
        del window_start
        n_tail = max(1, int(n * _CALIBRATION_TAIL_FRACTION))
        n_fit = n - n_tail
        if n_fit < 1:
            raise ValueError(f"parquet_paths hold {n} rows; need at least 2 to fit")

        targets = pl.concat(
            [
                pl.scan_parquet(p).select(
                    pl.col("open").cast(pl.Float64), pl.col("sample_weight").cast(pl.Float64)
                )
                for p in paths
            ],
            how="vertical_relaxed",
        ).collect()
        y = targets["open"].to_numpy()
        w = targets["sample_weight"].to_numpy()
        del targets
        y_fit, y_tail = y[:n_fit], y[n_fit:]
        w_fit, w_tail = w[:n_fit], w[n_fit:]

        # LightGBM samples at most 200,000 rows for binning. Its Sequence sampler
        # reads only dataset parameters (Dataset.get_params()), which drop `seed`,
        # so data_random_seed is set here; without it the sampler runs at
        # LightGBM's default data_random_seed of 1 whatever `seed` says.
        dataset_params = {**_LGB_PARAMS, "data_random_seed": _LGB_PARAMS["seed"]}
        train_set = lgb.Dataset(
            _ParquetSequence(paths, (0, n_fit)), label=y_fit, weight=w_fit,
            feature_name=FEATURE_COLUMNS, params=dataset_params,
        )
        tail_seq = _ParquetSequence(paths, (n_fit, n))
        valid_set = lgb.Dataset(
            tail_seq, label=y_tail, weight=w_tail, reference=train_set, params=dataset_params,
        )
        booster = lgb.train(
            _LGB_PARAMS, train_set, num_boost_round=2000, valid_sets=[valid_set],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )
        best_iteration = booster.best_iteration if booster.best_iteration > 0 else booster.current_iteration()
        del train_set, valid_set
        booster.free_dataset()

        raw_tail_pred = np.empty(n_tail, dtype=np.float64)
        for lo in range(0, n_tail, _BATCH_ROWS):
            hi = min(lo + _BATCH_ROWS, n_tail)
            raw_tail_pred[lo:hi] = booster.predict(tail_seq[lo:hi], num_iteration=best_iteration)
        self._set_fitted(booster, best_iteration, raw_tail_pred, y_tail, w_tail)
        return self

    def _set_fitted(
        self,
        booster: lgb.Booster,
        best_iteration: int,
        raw_tail_pred: np.ndarray,
        y_tail: np.ndarray,
        w_tail: np.ndarray,
    ) -> None:
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(raw_tail_pred, y_tail, sample_weight=w_tail)
        self._booster = booster
        self._calibrator = IsotonicCalibrator.from_sklearn(iso)
        self._best_iteration = best_iteration

    def predict(self, features: pl.DataFrame, batch_size: int = _BATCH_ROWS) -> pl.DataFrame:
        """Return `features` plus a calibrated `p_open` column. Rows are scored
        `batch_size` at a time; the result equals a single-batch call in value
        and order (each row's score depends only on that row)."""
        if not self.is_fitted:
            raise RuntimeError("call fit() (or ModelBundle.load()) before predict()")
        if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)):
            raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
        batch_size = int(batch_size)
        X_frame = features.select(FEATURE_COLUMNS)
        n = X_frame.height
        if n <= batch_size:
            raw = self._booster.predict(X_frame.to_numpy(), num_iteration=self._best_iteration)
            calibrated = self._calibrator.predict(raw)
        else:
            calibrated = np.empty(n, dtype=np.float64)
            for lo in range(0, n, batch_size):
                X = X_frame.slice(lo, batch_size).to_numpy()
                raw = self._booster.predict(X, num_iteration=self._best_iteration)
                calibrated[lo:lo + X.shape[0]] = self._calibrator.predict(raw)
        return features.with_columns(pl.Series("p_open", calibrated, dtype=pl.Float64))
