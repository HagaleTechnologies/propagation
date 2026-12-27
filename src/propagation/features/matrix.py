"""Assembles the full M2 feature matrix from every features/ module, plus
time features (ARCHITECTURE.md sec 4 item 3).

`labels.snr_ft8eq_p50` (propagation.features.labels.build_labels) is NOT a
feature: it's the median mode-normalized SNR of the spots that constitute
the current row's own `open` observation, so it's null iff open=0 and
non-null iff open=1 -- a deterministic restatement of the label, not a
leading indicator. A live acceptance run confirmed a LightGBM model trained
on it hits ~0 Brier by learning exactly that null/not-null split. History
features derived from OTHER rows' SNR (via add_history_features, below) are
legitimate -- only the anchor row's own value is off-limits.
"""
from __future__ import annotations

import math
from datetime import datetime

import polars as pl

from propagation.features.geometry import add_geometry_features
from propagation.features.history import BAND_ORDER, add_history_features
from propagation.features.solar import add_solar_features
from propagation.features.spaceweather import add_spaceweather_features

_TIME_COLS = ["hour_sin", "hour_cos", "doy_sin", "doy_cos", "month"]
_BAND_COLS = ["band_ordinal"]
_BAND_ORDINAL = {band: i for i, band in enumerate(BAND_ORDER)}
_GEOMETRY_COLS = [
    "distance_km", "bearing_deg", "midpoint_lat", "midpoint_lon",
    "tx_control_lat", "tx_control_lon", "rx_control_lat", "rx_control_lon",
    "tx_geomag_lat", "rx_geomag_lat", "midpoint_geomag_lat",
]
_SOLAR_COLS = [
    "midpoint_solar_zenith", "tx_control_solar_zenith", "rx_control_solar_zenith",
    "path_daylight_fraction", "midpoint_hours_since_terminator",
]
SPACEWEATHER_COLUMNS = [
    "kp_now", "kp_lag3h", "kp_lag6h", "kp_lag12h", "kp_lag24h", "kp_lag48h",
    "f107_daily", "f107_smoothed_27d", "bz_gsm_now", "solar_wind_speed_now", "dst_now",
]
_HISTORY_RELATIONS = ["same_cell", "reverse_path", "adjacent_band", "adjacent_cell", "band_wide"]
_HISTORY_LOOKBACKS = ["15m", "1h", "3h", "24h"]
_HISTORY_COLS = [
    f"{rel}_{stat}_{lb}"
    for rel in _HISTORY_RELATIONS
    for stat in ("n", "snr")
    for lb in _HISTORY_LOOKBACKS
] + ["same_hour_yesterday_open"]
FEATURE_COLUMNS = _TIME_COLS + _BAND_COLS + _GEOMETRY_COLS + _SOLAR_COLS + SPACEWEATHER_COLUMNS + _HISTORY_COLS


def add_time_features(labels: pl.DataFrame) -> pl.DataFrame:
    return labels.with_columns(
        (2 * math.pi * pl.col("window_start").dt.hour() / 24).sin().alias("hour_sin"),
        (2 * math.pi * pl.col("window_start").dt.hour() / 24).cos().alias("hour_cos"),
        (2 * math.pi * pl.col("window_start").dt.ordinal_day() / 365).sin().alias("doy_sin"),
        (2 * math.pi * pl.col("window_start").dt.ordinal_day() / 365).cos().alias("doy_cos"),
        pl.col("window_start").dt.month().alias("month"),
    )


def add_band_feature(labels: pl.DataFrame) -> pl.DataFrame:
    return labels.with_columns(
        pl.col("band").replace_strict(_BAND_ORDINAL, return_dtype=pl.Int64).alias("band_ordinal")
    )


def build_feature_matrix(
    labels: pl.DataFrame,
    full_history: pl.DataFrame,
    omni: pl.DataFrame,
    horizon_hours: float = 0.0,
    *,
    bounded: bool = True,
) -> pl.DataFrame:
    """`labels` are the rows to build features FOR; `full_history` is the
    complete, unsampled label set for the same period (history features
    need other cells' activity, not just the rows being scored);
    `omni` is `propagation.data.spaceweather.fetch_omni2_range`'s output.
    `horizon_hours` (default 0) shifts only the as-of-now feature builders
    (space weather, AR history) to prediction_time = window_start -
    horizon_hours; time/geometry/solar features stay anchored at the target
    window_start since they're knowable in advance (docs/superpowers/specs/
    2026-07-24-m3-band-horizon-expansion-design.md sec 2).

    `bounded` (default True, PRO-36) is forwarded to add_history_features:
    the history stage runs in 24h target-time chunks so its intermediates
    stay day-scale. The output matches `bounded=False`, which is kept as
    the unchunked comparison baseline, in schema, row order and values,
    except the band_wide_snr_* columns, which match in null mask and to
    within float rounding (see add_history_features)."""
    out = add_time_features(labels)
    out = add_geometry_features(out)
    out = add_solar_features(out)
    out = add_band_feature(out)
    out = add_spaceweather_features(out, omni, horizon_hours=horizon_hours)
    out = add_history_features(full_history, out, horizon_hours=horizon_hours, bounded=bounded)
    return out


def retarget_feature_matrix(matrix: pl.DataFrame, window_start: datetime) -> pl.DataFrame:
    """`matrix` (a build_feature_matrix output whose rows share one target
    window) moved to the target window `window_start`: `window_start`, the
    time columns and the solar columns are recomputed in place with
    add_time_features and add_solar_features; geometry, band, space-weather
    and history columns are kept. The result equals build_feature_matrix on
    the moved rows with horizon_hours grown by the move, provided that shift
    is exact (both land on the same prediction time). The live scorer uses it
    for every horizon after the first (PRO-44). `window_start` is set as a
    broadcast literal, as the scorer builds its target rows: polars computes
    sin on a literal column and on a materialized one 1 ulp apart."""
    out = add_time_features(
        matrix.with_columns(pl.lit(window_start).cast(pl.Datetime("us", "UTC")).alias("window_start"))
    )
    solar = add_solar_features(out.select("window_start", *_GEOMETRY_COLS)).select(_SOLAR_COLS)
    return out.with_columns(solar.get_columns())
