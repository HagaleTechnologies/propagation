"""Live scoring equals evaluation scoring (PRO-29 AC2, AC3)."""
from __future__ import annotations

from datetime import timedelta

import polars as pl

from propagation.features.labels import build_labels
from propagation.features.matrix import build_feature_matrix
from propagation.features.universe import build_universe
from propagation.features.uptime import build_receiver_uptime
from propagation.serving.score import (
    SPACE_WEATHER_INPUTS,
    active_cells,
    live_feature_matrix,
    live_labels,
    prepare_spots,
    score,
)
from tests.serving.conftest import BANDS, VALID_FROM

KEY = ["tx_field", "rx_field", "band"]
_SOLAR = [
    "midpoint_solar_zenith", "tx_control_solar_zenith", "rx_control_solar_zenith",
    "path_daylight_fraction", "midpoint_hours_since_terminator",
]
_SPACE_WEATHER = [
    "kp_now", "kp_lag3h", "kp_lag6h", "kp_lag12h", "kp_lag24h", "kp_lag48h",
    "f107_daily", "f107_smoothed_27d", "bz_gsm_now", "solar_wind_speed_now", "dst_now",
]


def _evaluation_labels(spots: pl.DataFrame) -> pl.DataFrame:
    """The evaluation path (scripts/eval_m3.py): per-band labels from every
    spot, rows after the scoring time included, concatenated."""
    per_band = []
    for band in BANDS:
        band_spots = spots.filter(pl.col("band") == band)
        uptime = build_receiver_uptime(band_spots)
        universe = build_universe(band_spots, uptime)
        per_band.append(build_labels(band_spots, universe))
    return pl.concat(per_band, how="vertical_relaxed")


def _check_against_evaluation(live_case, horizon_s: int) -> None:
    result = score(live_case.bundle, live_case.spots, live_case.space_weather, live_case.now)
    assert not result.abstained
    inputs = result.document["inputs"]
    for name in SPACE_WEATHER_INPUTS:
        assert inputs[name]["filled_hours"] == 0, name

    labels = _evaluation_labels(live_case.spots)
    target = VALID_FROM + timedelta(seconds=horizon_s)
    rows = labels.filter(pl.col("window_start") == target)
    matrix = build_feature_matrix(
        rows, full_history=labels, omni=live_case.space_weather, horizon_hours=horizon_s / 3600,
    )
    evaluated = live_case.bundle.predict(matrix, horizon_s).select(*KEY, pl.col("p_open").alias("p_eval"))

    live = result.probabilities.select(*KEY, pl.col(f"p_{horizon_s}").alias("p_live"))
    joined = live.join(evaluated, on=KEY, how="inner")
    assert joined.height >= 50
    assert joined.height >= 0.9 * live.height
    assert live["p_live"].n_unique() > 1
    worst = (joined["p_live"] - joined["p_eval"]).abs().max()
    assert worst < 1e-6, worst


def test_live_matches_evaluation_at_horizon_0(live_case):
    _check_against_evaluation(live_case, 0)


def test_live_matches_evaluation_at_plus_3h(live_case):
    _check_against_evaluation(live_case, 10800)


def test_horizon_moves_target_window_not_issue_time(live_case):
    spots = prepare_spots(live_case.spots, VALID_FROM, live_case.now, BANDS)
    labels = live_labels(spots, BANDS)
    cells = active_cells(labels, VALID_FROM)
    sw = live_case.space_weather.filter(pl.col("time") <= live_case.now)

    def matrix(valid_from, horizon_s):
        return live_feature_matrix(cells, labels, sw, valid_from, horizon_s).sort(KEY)

    h0 = matrix(VALID_FROM, 0)
    h3 = matrix(VALID_FROM, 10800)
    from propagation.features.matrix import FEATURE_COLUMNS

    history = [c for c in FEATURE_COLUMNS if c.startswith(
        ("same_cell", "reverse_path", "adjacent_band", "adjacent_cell", "band_wide", "same_hour_yesterday"))]
    assert history
    for column in _SPACE_WEATHER + history:
        assert h0[column].equals(h3[column], check_names=True), column

    # Time and solar features belong to the target window valid_from + 3h.
    target = matrix(VALID_FROM + timedelta(hours=3), 0)
    for column in ["hour_sin", "hour_cos", *_SOLAR]:
        assert h3[column].equals(target[column]), column
    assert not h0["hour_sin"].equals(h3["hour_sin"])
