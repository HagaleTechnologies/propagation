import numpy as np
import polars as pl
import pytest
from sklearn.isotonic import IsotonicRegression

from propagation.features.matrix import FEATURE_COLUMNS
from propagation.models.gbt import GBTModel


def test_fit_predict_roundtrip_beats_a_coinflip(synthetic_features):
    train = synthetic_features(n=3000, seed=1)
    test = synthetic_features(n=1000, seed=2)
    model = GBTModel().fit(train)
    pred = model.predict(test)
    assert "p_open" in pred.columns
    assert pred.height == test.height
    assert pred["p_open"].is_between(0.0, 1.0).all()
    from propagation.eval.metrics import brier_score
    brier = brier_score(test["open"].cast(float).to_numpy(), pred["p_open"].to_numpy())
    assert brier < 0.25  # a coinflip (p=0.5 always) scores exactly 0.25 on balanced-ish data


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        GBTModel().predict(pl.DataFrame())


def test_predict_uses_stored_best_iteration(synthetic_features):
    """PRO-27 AC6: the stored early-stopping round, not the booster's own
    best_iteration (-1 after a load), decides how many trees predict."""
    model = GBTModel().fit(synthetic_features(n=2000, seed=3))
    assert model.best_iteration == model.num_trees
    k = max(1, model.num_trees // 2)
    assert k < model.num_trees
    truncated = GBTModel.from_parts(model.booster, model.calibrator, best_iteration=k)
    test = synthetic_features(n=300, seed=4)
    X = test.select(FEATURE_COLUMNS).to_numpy()
    expected = model.calibrator.predict(model.booster.predict(X, num_iteration=k))
    got = truncated.predict(test)["p_open"].to_numpy()
    assert np.array_equal(got, expected)
    assert not np.array_equal(got, model.predict(test)["p_open"].to_numpy())


def test_fitted_predictions_equal_sklearn_calibration(synthetic_features):
    """PRO-27 AC13: the JSON calibrator changes no prediction -- a fitted
    model's p_open equals scikit-learn's IsotonicRegression fitted on the
    same tail rows and applied to the same raw scores."""
    train = synthetic_features(n=2000, seed=5)
    model = GBTModel().fit(train)
    n_tail = max(1, int(train.height * 0.15))
    tail = train.tail(n_tail)
    X_tail = tail.select(FEATURE_COLUMNS).to_numpy()
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(
        model.booster.predict(X_tail, num_iteration=model.best_iteration),
        tail["open"].cast(float).to_numpy(),
        sample_weight=tail["sample_weight"].to_numpy(),
    )
    test = synthetic_features(n=1000, seed=6)
    X = test.select(FEATURE_COLUMNS).to_numpy()
    expected = iso.predict(model.booster.predict(X, num_iteration=model.best_iteration))
    assert np.array_equal(model.predict(test)["p_open"].to_numpy(), expected)


def test_from_parts_rejects_bad_round(synthetic_features):
    model = GBTModel().fit(synthetic_features(n=1000, seed=7))
    for bad in (0, model.booster.current_iteration() + 1):
        with pytest.raises(ValueError, match="best_iteration"):
            GBTModel.from_parts(model.booster, model.calibrator, best_iteration=bad)
