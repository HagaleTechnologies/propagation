"""Pickle-free isotonic calibrator (PRO-27).

scikit-learn's `IsotonicRegression(out_of_bounds="clip")` predicts by linear
interpolation between its fitted thresholds, clipped at both ends -- exactly
`np.interp`. Storing the two threshold arrays as JSON therefore reproduces
the fitted calibrator bit for bit without pickling a scikit-learn object
(loading a pickle runs any code inside it).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

CALIBRATOR_KIND = "isotonic-interp"


@dataclass(frozen=True, eq=False)
class IsotonicCalibrator:
    x_thresholds: np.ndarray
    y_thresholds: np.ndarray

    def __post_init__(self) -> None:
        x = np.asarray(self.x_thresholds, dtype=np.float64)
        y = np.asarray(self.y_thresholds, dtype=np.float64)
        if x.ndim != 1 or y.ndim != 1:
            raise ValueError("calibrator thresholds must be one-dimensional")
        if x.size < 1:
            raise ValueError("calibrator needs at least one threshold")
        if x.size != y.size:
            raise ValueError(
                f"calibrator x_thresholds has {x.size} values but y_thresholds has {y.size}"
            )
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError("calibrator thresholds must be finite")
        if x.size > 1 and not (np.diff(x) > 0).all():
            raise ValueError("calibrator x_thresholds must be strictly increasing")
        if y.size > 1 and not (np.diff(y) >= 0).all():
            raise ValueError("calibrator y_thresholds must be non-decreasing")
        if (y < 0.0).any() or (y > 1.0).any():
            raise ValueError("calibrator y_thresholds must lie within [0, 1]")
        x.setflags(write=False)
        y.setflags(write=False)
        object.__setattr__(self, "x_thresholds", x)
        object.__setattr__(self, "y_thresholds", y)

    @classmethod
    def from_sklearn(cls, iso: Any) -> "IsotonicCalibrator":
        """From a fitted `IsotonicRegression(out_of_bounds="clip")`."""
        if getattr(iso, "out_of_bounds", None) != "clip":
            raise ValueError("only out_of_bounds='clip' isotonic regressions convert exactly")
        return cls(np.array(iso.X_thresholds_, dtype=np.float64), np.array(iso.y_thresholds_, dtype=np.float64))

    def predict(self, raw: np.ndarray) -> np.ndarray:
        values = np.asarray(raw, dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("calibrator input contains non-finite values")
        return np.interp(values, self.x_thresholds, self.y_thresholds)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": CALIBRATOR_KIND,
            "x_thresholds": [float(v) for v in self.x_thresholds],
            "y_thresholds": [float(v) for v in self.y_thresholds],
        }

    @classmethod
    def from_dict(cls, d: Any) -> "IsotonicCalibrator":
        if not isinstance(d, dict):
            raise ValueError("calibrator must be a JSON object")
        if d.get("kind") != CALIBRATOR_KIND:
            raise ValueError(f"unsupported calibrator kind {d.get('kind')!r}; expected {CALIBRATOR_KIND!r}")
        x, y = d.get("x_thresholds"), d.get("y_thresholds")
        if not isinstance(x, list) or not isinstance(y, list):
            raise ValueError("calibrator x_thresholds and y_thresholds must be lists")
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in [*x, *y]):
            raise ValueError("calibrator thresholds must be numbers")
        return cls(np.array(x, dtype=np.float64), np.array(y, dtype=np.float64))
