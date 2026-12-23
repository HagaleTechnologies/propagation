"""PRO-32 AC5: GBTModel.predict in row batches equals the single-batch result."""
import numpy as np
import pytest

from propagation.features.matrix import FEATURE_COLUMNS
from propagation.memory import available_memory_mib
from propagation.models.gbt import GBTModel


@pytest.fixture(scope="module")
def fitted(synthetic_features):
    return GBTModel().fit(synthetic_features(n=3000, seed=11))


def test_batched_predict_equals_single_batch_small(fitted, synthetic_features):
    frame = synthetic_features(n=250_000, seed=12)
    got = fitted.predict(frame, batch_size=50_000)
    X = frame.select(FEATURE_COLUMNS).to_numpy()
    expected = fitted.calibrator.predict(
        fitted.booster.predict(X, num_iteration=fitted.best_iteration)
    )
    assert got.height == frame.height
    assert got.drop("p_open").equals(frame)  # row order and input columns unchanged
    assert np.array_equal(got["p_open"].to_numpy(), expected)


def test_predict_rejects_non_positive_batch_size(fitted, synthetic_features):
    frame = synthetic_features(n=10, seed=13)
    for bad in (0, -1):
        with pytest.raises(ValueError, match="batch_size"):
            fitted.predict(frame, batch_size=bad)


@pytest.mark.slow
@pytest.mark.skipif(available_memory_mib() < 6 * 1024, reason="needs 6 GiB for a 2M-row frame")
def test_batched_predict_equals_single_batch_2m(fitted, synthetic_features):
    frame = synthetic_features(n=2_000_000, seed=14)
    batched = fitted.predict(frame, batch_size=100_000)["p_open"].to_numpy()
    single = fitted.predict(frame, batch_size=2_000_000)["p_open"].to_numpy()
    assert batched.shape == (2_000_000,)
    assert np.array_equal(batched, single)
