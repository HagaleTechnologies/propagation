"""Space-weather features (ARCHITECTURE.md sec 4 item 4): Kp now + lagged
3/6/12/24/48h, F10.7 daily + trailing 27-day mean, solar wind Bz/speed, DST.

Both sources that reach this module -- the OMNI2 hourly archive
(`fetch_omni2_range`, training and evaluation) and the NOAA SWPC live frame
(`fetch_swpc_live`, serving) -- stamp each row at the START of the hour it
describes, repeat Kp over its 3-hour block and repeat F10.7 over its UTC day.
A start stamp is not the time a value became known, so every quantity is
joined on its availability time instead (docs/SPEC-labeling.md sec 6 rule 4,
docs/DECISIONS/0012-spaceweather-features-join-on-availability-time.md):

    available_at = end of the period the value describes + AVAILABILITY_DELAY

| quantity             | features              | period                      | tolerance |
|----------------------|-----------------------|-----------------------------|-----------|
| Kp                   | kp_now, kp_lag{N}h    | 3-hour block, 00/03/..21 UTC | 4 h       |
| Bz, wind speed, Dst  | *_now                 | the hour                    | 1 h       |
| F10.7                | f107_daily, *_27d     | the UTC day                 | 48 h      |

A feature takes the newest period whose `available_at` is at or before the
prediction time `t = window_start - horizon_hours`, and is null when that
period became available more than its tolerance before `t` (a real gap). A
period's value is its last non-null row; a period with only null rows gives
null rather than an older value. `kp_lag{N}h` is `kp_now` evaluated at
`t - N h`: the Kp that was available N hours before the prediction time.
`f107_smoothed_27d` is the mean of the daily F10.7 values that became
available in the 27 days ending with the day `f107_daily` uses.

Space weather is exempt from the blocked-CV horizon+lookback gap sum
(docs/SPEC-labeling.md sec 6 rule 1: "not derived from spots"), so this
availability rule is the leakage safeguard. tests/test_leakage.py checks it:
changing any value whose period ends after the prediction time never changes
a feature.
"""
from __future__ import annotations

from datetime import timedelta

import polars as pl

# docs/SPEC-labeling.md sec 6 rule 0's Δ_avail: a convention, not a measured
# publication latency (ADR 0012).
AVAILABILITY_DELAY = timedelta(minutes=5)
# Staleness tolerances, measured from availability time (inclusive). One
# period plus a margin each: a Kp block is 3 h, an hourly mean 1 h (its
# successor arrives exactly one hour later), an F10.7 day 24 h.
KP_TOLERANCE = timedelta(hours=4)
HOURLY_TOLERANCE = timedelta(hours=1)
F107_TOLERANCE = timedelta(hours=48)

_KP_LAGS_H = {
    "kp_now": 0, "kp_lag3h": 3, "kp_lag6h": 6, "kp_lag12h": 12, "kp_lag24h": 24, "kp_lag48h": 48,
}
_HOURLY = {"bz_gsm": "bz_gsm_now", "solar_wind_speed": "solar_wind_speed_now", "dst": "dst_now"}


def _by_availability(
    omni: pl.DataFrame, cols: list[str], every: str, length: timedelta
) -> pl.DataFrame:
    """One row per source period: `available_at` is the period end plus
    AVAILABILITY_DELAY; each column is the period's last non-null value (null
    if the period has none)."""
    end = pl.col("time").dt.truncate(every) + length
    return (
        omni.select((end + AVAILABILITY_DELAY).alias("available_at"), *cols)
        .group_by("available_at", maintain_order=True)
        .agg(pl.col(c).drop_nulls().last() for c in cols)
        .sort("available_at")
    )


def add_spaceweather_features(
    labels: pl.DataFrame, omni: pl.DataFrame, horizon_hours: float = 0.0
) -> pl.DataFrame:
    """`omni` is `propagation.data.spaceweather.fetch_omni2_range`'s output
    (hourly, start-of-hour stamps, columns time/kp/f107/bz_gsm/
    solar_wind_speed/dst) or the same-schema live frame. Every feature is the
    value of the newest period that was available (period end +
    AVAILABILITY_DELAY) at the prediction time `window_start - horizon_hours`,
    within the per-quantity tolerance, else null (module docstring, ADR 0012).
    The returned frame's `window_start` column is restored to the caller's
    original (unshifted) values, since downstream code joins feature output
    back onto the label matrix by the label's own real window_start."""
    omni = omni.sort("time")
    shift = pl.duration(hours=horizon_hours)
    pred = labels.sort("window_start").with_columns(
        (pl.col("window_start") - shift).alias("window_start")
    )

    def _asof(series: pl.DataFrame, lag_h: float, tolerance: timedelta) -> pl.DataFrame:
        key = pred.select((pl.col("window_start") - pl.duration(hours=lag_h)).alias("_t"))
        return key.join_asof(
            series, left_on="_t", right_on="available_at", strategy="backward",
            tolerance=tolerance,
        ).drop("_t", "available_at")

    kp = _by_availability(omni, ["kp"], "3h", timedelta(hours=3))
    kp_cols = [_asof(kp, h, KP_TOLERANCE).rename({"kp": name}) for name, h in _KP_LAGS_H.items()]

    hourly = _asof(
        _by_availability(omni, list(_HOURLY), "1h", timedelta(hours=1)), 0, HOURLY_TOLERANCE
    ).rename(_HOURLY)

    daily = _by_availability(omni, ["f107"], "1d", timedelta(days=1)).with_columns(
        pl.col("f107").rolling_mean_by("available_at", window_size="27d", closed="right")
        .alias("f107_smoothed_27d")
    ).rename({"f107": "f107_daily"})
    f107 = _asof(daily, 0, F107_TOLERANCE)

    out = pl.concat([pred, *kp_cols, hourly, f107], how="horizontal_extend")
    return out.with_columns((pl.col("window_start") + shift).alias("window_start"))
