"""PRO-27 AC5: the JSON isotonic calibrator reproduces scikit-learn exactly."""
import json

import numpy as np
import pytest
from sklearn.isotonic import IsotonicRegression

from propagation.models.calibration import IsotonicCalibrator


def _fit(x, y, w=None):
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(x, y, sample_weight=w)
    return iso


def _random_fits(rng, n_fits=100):
    for i in range(n_fits):
        n = int(rng.integers(1, 3001))
        x = np.round(rng.uniform(0, 1, n), int(rng.integers(1, 4)))  # heavy ties
        y = (rng.uniform(size=n) < x).astype(float)
        w = rng.uniform(0.1, 3.0, n) if i % 2 == 0 else None
        yield x, y, w
    yield np.array([0.4]), np.array([1.0]), None  # one point
    x = rng.uniform(0, 1, 50)
    yield x, np.full(50, 0.3), None  # constant y


def _queries(rng, iso):
    return np.concatenate([rng.uniform(-1, 2, 500), iso.X_thresholds_])


def test_interp_matches_sklearn_on_random_fits():
    rng = np.random.default_rng(20261223)
    n_checked = 0
    for x, y, w in _random_fits(rng):
        iso = _fit(x, y, w)
        cal = IsotonicCalibrator.from_sklearn(iso)
        q = _queries(rng, iso)
        assert np.array_equal(cal.predict(q), iso.predict(q))
        n_checked += 1
    assert n_checked >= 100


def test_json_round_trip_is_exact():
    rng = np.random.default_rng(7)
    for x, y, w in _random_fits(rng, n_fits=20):
        iso = _fit(x, y, w)
        cal = IsotonicCalibrator.from_dict(json.loads(json.dumps(IsotonicCalibrator.from_sklearn(iso).to_dict())))
        q = _queries(rng, iso)
        assert np.array_equal(cal.predict(q), iso.predict(q))


def test_rejects_non_finite_input():
    cal = IsotonicCalibrator(np.array([0.0, 1.0]), np.array([0.1, 0.9]))
    for bad in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="non-finite"):
            cal.predict(np.array([0.5, bad]))


@pytest.mark.parametrize(
    "d",
    [
        {"kind": "isotonic-interp", "x_thresholds": [0.0, 1.0], "y_thresholds": [0.5]},
        {"kind": "isotonic-interp", "x_thresholds": [0.0, 0.0], "y_thresholds": [0.1, 0.2]},
        {"kind": "isotonic-interp", "x_thresholds": [1.0, 0.0], "y_thresholds": [0.1, 0.2]},
        {"kind": "isotonic-interp", "x_thresholds": [0.0, 1.0], "y_thresholds": [0.6, 0.2]},
        {"kind": "isotonic-interp", "x_thresholds": [0.0, 1.0], "y_thresholds": [0.1, 1.2]},
        {"kind": "isotonic-interp", "x_thresholds": [0.0, 1.0], "y_thresholds": [-0.1, 0.2]},
        {"kind": "isotonic-interp", "x_thresholds": [0.0, float("nan")], "y_thresholds": [0.1, 0.2]},
        {"kind": "isotonic-interp", "x_thresholds": [], "y_thresholds": []},
        {"kind": "pickle", "x_thresholds": [0.0, 1.0], "y_thresholds": [0.1, 0.2]},
    ],
    ids=["unequal", "flat-x", "decreasing-x", "decreasing-y", "y-above-1", "y-below-0", "nan", "empty", "kind"],
)
def test_from_dict_rejects_invalid_thresholds(d):
    with pytest.raises(ValueError):
        IsotonicCalibrator.from_dict(d)
