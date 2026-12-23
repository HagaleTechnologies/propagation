import numpy as np
import polars as pl
import pytest

from propagation.features.matrix import FEATURE_COLUMNS


def make_synthetic_features(n: int = 2000, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    data = {c: rng.normal(size=n) for c in FEATURE_COLUMNS}
    # make `open` a real (noisy) function of the first feature so the model
    # has something learnable to fit, not pure noise.
    logit = data[FEATURE_COLUMNS[0]] * 2.0
    p = 1 / (1 + np.exp(-logit))
    data["open"] = (rng.uniform(size=n) < p).astype(int)
    data["sample_weight"] = np.ones(n)
    return pl.DataFrame(data)


@pytest.fixture(scope="session")
def synthetic_features():
    return make_synthetic_features
