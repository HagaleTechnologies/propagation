"""Horizon-independent features are built once per live run (PRO-44)."""
from __future__ import annotations

import dataclasses
from datetime import timedelta

import polars as pl
import pytest

import propagation.features.matrix as matrix_module
import propagation.serving.score as score_module
from propagation.features.matrix import build_feature_matrix
from propagation.serving.score import (
    active_cells,
    live_feature_matrices,
    live_feature_matrix,
    live_labels,
    prepare_spots,
    score,
)
from tests.serving.conftest import BANDS, VALID_FROM

KEY = ["tx_field", "rx_field", "band"]
SIX = [0, 3600, 10800, 21600, 43200, 86400]


@pytest.fixture(scope="module")
def live_inputs(live_case):
    """(cells, labels, sw) as test_horizon_moves_target_window_not_issue_time builds them."""
    spots = prepare_spots(live_case.spots, VALID_FROM, live_case.now, BANDS)
    labels = live_labels(spots, BANDS)
    cells = active_cells(labels, VALID_FROM)
    sw = live_case.space_weather.filter(pl.col("time") <= live_case.now)
    return cells, labels, sw


def _reference(cells: pl.DataFrame, labels: pl.DataFrame, sw: pl.DataFrame, h: int) -> pl.DataFrame:
    """What the live scorer built for horizon h before PRO-44."""
    target = cells.select(KEY).with_columns(
        pl.lit(VALID_FROM + timedelta(seconds=h)).cast(pl.Datetime("us", "UTC")).alias("window_start")
    ).select("window_start", *KEY)
    return build_feature_matrix(target, full_history=labels, omni=sw, horizon_hours=h / 3600)


def _assert_same(got: pl.DataFrame, ref: pl.DataFrame) -> None:
    assert got.columns == ref.columns
    assert got.schema == ref.schema
    got, ref = got.sort(KEY), ref.sort(KEY)
    for column in ref.columns:
        assert got[column].equals(ref[column], check_names=True), column


def _six_horizon_bundle(bundle):
    return dataclasses.replace(bundle, models={h: bundle.models[0] for h in SIX})


def _count_calls(monkeypatch, name: str, counts: dict[str, int], key: str) -> None:
    original = getattr(matrix_module, name)

    def counting(*args, **kwargs):
        counts[key] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(matrix_module, name, counting)


@pytest.mark.parametrize(
    "horizons",
    [SIX, [3600, 10800, 86400], [21600], [115, 3600, 10800], [0, 3900, 10800]],
    ids=["six", "first-not-zero", "single", "off-grid-first", "off-grid-middle"],
)
def test_each_horizon_matrix_equals_build_feature_matrix(live_inputs, horizons):
    cells, labels, sw = live_inputs
    yielded = []
    for h, got in live_feature_matrices(cells, labels, sw, VALID_FROM, horizons):
        yielded.append(h)
        _assert_same(got, _reference(cells, labels, sw, h))
    assert yielded == horizons


@pytest.mark.parametrize(
    "thin",
    [
        lambda sw: sw.with_columns(pl.lit(None, dtype=pl.Float64).alias("dst")),
        lambda sw: sw.filter(pl.col("time") <= VALID_FROM - timedelta(hours=6)),
    ],
    ids=["dst_all_null", "ends_6h_early"],
)
def test_equal_with_sparse_space_weather(live_inputs, thin):
    cells, labels, sw = live_inputs
    sw = thin(sw)
    horizons = [0, 10800, 86400]
    yielded = []
    for h, got in live_feature_matrices(cells, labels, sw, VALID_FROM, horizons):
        yielded.append(h)
        _assert_same(got, _reference(cells, labels, sw, h))
    assert yielded == horizons


def test_every_multiple_of_900_shifts_exactly():
    """The premise of score._REUSE_GRID_S: the builders shift window_start back
    by pl.duration(hours=h / 3600), which is exact on the 900 s grid only."""

    def as_of(h: int):
        return pl.select(
            pl.lit(VALID_FROM + timedelta(seconds=h)).cast(pl.Datetime("us", "UTC")) - pl.duration(hours=h / 3600)
        ).item()

    assert score_module._REUSE_GRID_S == 900
    assert [h for h in range(0, 86401, 900) if as_of(h) != VALID_FROM] == []
    assert as_of(115) != VALID_FROM


@pytest.mark.parametrize("horizons", [[115, 3600, 10800], [0, 3900, 10800]], ids=["115", "3900"])
def test_horizon_off_the_900_s_grid_is_built_in_full(live_inputs, monkeypatch, horizons):
    cells, labels, sw = live_inputs
    counts = {"history": 0}
    _count_calls(monkeypatch, "add_history_features", counts, "history")
    yielded = [h for h, _ in live_feature_matrices(cells, labels, sw, VALID_FROM, horizons)]
    assert yielded == horizons
    assert counts["history"] == 2


def test_score_builds_history_once_and_solar_per_horizon(live_case, monkeypatch):
    bundle = _six_horizon_bundle(live_case.bundle)
    assert bundle.horizons_s == SIX
    counts = {"history": 0, "solar": 0}
    _count_calls(monkeypatch, "add_history_features", counts, "history")
    _count_calls(monkeypatch, "add_solar_features", counts, "solar")
    result = score(bundle, live_case.spots, live_case.space_weather, live_case.now)
    assert not result.abstained
    assert counts == {"history": 1, "solar": 6}


def test_score_publishes_what_one_build_per_horizon_published(live_case, monkeypatch):
    bundle = _six_horizon_bundle(live_case.bundle)
    reused = score(bundle, live_case.spots, live_case.space_weather, live_case.now)
    assert not reused.abstained

    def one_build_per_horizon(cells, labels, space_weather, valid_from, horizons_s):
        for h in horizons_s:
            yield h, live_feature_matrix(cells, labels, space_weather, valid_from, h)

    monkeypatch.setattr(score_module, "live_feature_matrices", one_build_per_horizon)
    rebuilt = score(bundle, live_case.spots, live_case.space_weather, live_case.now)
    assert reused.probabilities.equals(rebuilt.probabilities)
    assert reused.document == rebuilt.document
    assert reused.probabilities.height > 0
