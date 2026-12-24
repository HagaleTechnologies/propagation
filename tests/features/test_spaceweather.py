"""Space-weather features join each value on its availability time: the end
of the period it describes plus AVAILABILITY_DELAY (ADR 0012). OMNI2 rows are
stamped at the START of their hour, so these fixtures do the same."""
from datetime import date, datetime, timedelta, timezone

import polars as pl
import pytest

from propagation.features.spaceweather import (
    AVAILABILITY_DELAY,
    F107_TOLERANCE,
    HOURLY_TOLERANCE,
    KP_TOLERANCE,
    add_spaceweather_features,
)

SW_COLUMNS = [
    "kp_now", "kp_lag3h", "kp_lag6h", "kp_lag12h", "kp_lag24h", "kp_lag48h",
    "bz_gsm_now", "solar_wind_speed_now", "dst_now", "f107_daily", "f107_smoothed_27d",
]


def _omni(start: datetime, n_hours: int, kp_fn, f107_fn, bz_fn=None, speed_fn=None,
          dst_fn=None, drop=None):
    """Hourly rows stamped at the start of each hour. Each `*_fn` takes the
    row index; `drop(time)` returning True leaves that row absent."""
    times = [start + timedelta(hours=i) for i in range(n_hours)]
    keep = [i for i, t in enumerate(times) if not (drop and drop(t))]
    return pl.DataFrame({
        "time": [times[i] for i in keep],
        "kp": [kp_fn(i) for i in keep],
        "f107": [f107_fn(i) for i in keep],
        "bz_gsm": [bz_fn(i) if bz_fn else 1.0 for i in keep],
        "solar_wind_speed": [speed_fn(i) if speed_fn else 400.0 for i in keep],
        "dst": [dst_fn(i) if dst_fn else -10.0 for i in keep],
    }, schema_overrides={
        "time": pl.Datetime("us", "UTC"), "kp": pl.Float64, "f107": pl.Float64,
        "bz_gsm": pl.Float64, "solar_wind_speed": pl.Float64, "dst": pl.Float64,
    })


def _labels(*window_starts: datetime) -> pl.DataFrame:
    return pl.DataFrame({"window_start": list(window_starts)},
                        schema_overrides={"window_start": pl.Datetime("us", "UTC")})


def _at(omni: pl.DataFrame, ts: datetime, horizon_hours: float = 0.0) -> dict:
    return add_spaceweather_features(_labels(ts), omni, horizon_hours=horizon_hours).row(0, named=True)


def _utc(*args) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


def test_availability_constants():
    assert AVAILABILITY_DELAY == timedelta(minutes=5)
    assert KP_TOLERANCE == timedelta(hours=4)
    assert HOURLY_TOLERANCE == timedelta(hours=1)
    assert F107_TOLERANCE == timedelta(hours=48)


def test_kp_now_comes_from_the_last_finished_block():
    # Ticket scenario 1: Kp 2 for 2024-03-01 21:00-24:00, 7 for 2024-03-02 00:00-03:00.
    omni = _omni(_utc(2024, 3, 1, 21), 6, kp_fn=lambda i: 2.0 if i < 3 else 7.0,
                 f107_fn=lambda i: 100.0)
    # At 00:15 the 00:00-03:00 block is still in progress (its Kp is known after 03:00).
    assert _at(omni, _utc(2024, 3, 2, 0, 15))["kp_now"] == pytest.approx(2.0)


def test_hourly_means_come_from_the_last_finished_hour():
    # Ticket scenario 2: speed 400 in the 11:00 row and 800 in the 12:00 row.
    omni = _omni(
        _utc(2024, 3, 2), 24, kp_fn=lambda i: 3.0, f107_fn=lambda i: 100.0,
        speed_fn=lambda i: 400.0 if i <= 11 else 800.0,
        bz_fn=lambda i: -3.0 if i <= 11 else 9.0,
        dst_fn=lambda i: -20.0 if i <= 11 else -90.0,
    )
    row = _at(omni, _utc(2024, 3, 2, 12, 30))
    assert row["solar_wind_speed_now"] == pytest.approx(400.0)
    assert row["bz_gsm_now"] == pytest.approx(-3.0)
    assert row["dst_now"] == pytest.approx(-20.0)


def test_f107_waits_for_the_end_of_its_day():
    # Ticket scenario 3: F10.7 120 on every day 2024-02-01..2024-03-01, 200 on 2 March.
    start = _utc(2024, 2, 1)
    n_days = (_utc(2024, 3, 3) - start).days  # through 2 March
    omni = _omni(start, 24 * n_days, kp_fn=lambda i: 3.0,
                 f107_fn=lambda i: 200.0 if i // 24 == n_days - 1 else 120.0)
    row = _at(omni, _utc(2024, 3, 2, 6))
    assert row["f107_daily"] == pytest.approx(120.0)
    assert row["f107_smoothed_27d"] == pytest.approx(120.0)  # the 200 is not in the mean
    # 2 March's value becomes known at the end of 2 March (+5 min).
    assert _at(omni, _utc(2024, 3, 3, 0, 5))["f107_daily"] == pytest.approx(200.0)


def test_kp_lags_are_the_value_available_n_hours_earlier():
    start = _utc(2026, 1, 1)
    omni = _omni(start, 72, kp_fn=lambda i: float(i // 3), f107_fn=lambda i: 100.0)
    ts = start + timedelta(hours=48, minutes=15)
    row = _at(omni, ts)
    assert row["kp_now"] == pytest.approx(15.0)   # block 45:00-48:00, available 48:05
    assert row["kp_lag3h"] == pytest.approx(14.0)
    assert row["kp_lag6h"] == pytest.approx(13.0)
    assert row["kp_lag12h"] == pytest.approx(11.0)
    assert row["kp_lag24h"] == pytest.approx(7.0)
    assert row["kp_lag48h"] is None  # no block had ended by start + 15 min
    for n in (3, 6, 12, 24):
        assert row[f"kp_lag{n}h"] == _at(omni, ts - timedelta(hours=n))["kp_now"]


def test_f107_smoothed_27d_is_a_trailing_not_centered_mean():
    start = _utc(2026, 1, 1)
    # f107 ramps up by 1 per day; a CENTERED mean at day 30 would include
    # future days and be biased high relative to a trailing mean.
    omni = _omni(start, 24 * 40, kp_fn=lambda i: 3.0, f107_fn=lambda i: float(i // 24))
    row = _at(omni, start + timedelta(days=30))
    assert row["f107_smoothed_27d"] < 30.0
    # Day 29 ends at day 30 00:00 and is available at 00:05, so day 28 is the newest.
    assert row["f107_daily"] == pytest.approx(28.0)
    assert row["f107_smoothed_27d"] == pytest.approx(15.0)  # mean of days 2..28
    row = _at(omni, start + timedelta(days=30, minutes=5))
    assert row["f107_daily"] == pytest.approx(29.0)
    assert row["f107_smoothed_27d"] == pytest.approx(16.0)  # mean of days 3..29


def test_real_gaps_still_give_null():
    day = _utc(2024, 3, 2)
    # Absent rows 06:00-11:59.
    omni = _omni(day, 24, kp_fn=lambda i: 3.0, f107_fn=lambda i: 100.0,
                 drop=lambda t: 6 <= t.hour < 12)
    assert _at(omni, _utc(2024, 3, 2, 7, 5))["solar_wind_speed_now"] == pytest.approx(400.0)
    assert _at(omni, _utc(2024, 3, 2, 7, 10))["solar_wind_speed_now"] is None
    assert _at(omni, _utc(2024, 3, 2, 10, 5))["kp_now"] == pytest.approx(3.0)
    assert _at(omni, _utc(2024, 3, 2, 10, 10))["kp_now"] is None

    # Null-valued (OMNI fill) rows give null, not an older value.
    omni = _omni(day, 24, kp_fn=lambda i: None if 6 <= i < 9 else 3.0, f107_fn=lambda i: 100.0,
                 speed_fn=lambda i: None if i in (8, 9) else 400.0)
    assert _at(omni, _utc(2024, 3, 2, 9, 10))["solar_wind_speed_now"] is None
    assert _at(omni, _utc(2024, 3, 2, 10, 30))["solar_wind_speed_now"] is None
    assert _at(omni, _utc(2024, 3, 2, 11, 5))["solar_wind_speed_now"] == pytest.approx(400.0)
    # The 06:00-09:00 block is all null; the 03:00-06:00 block is only 3 h 10 min old.
    assert _at(omni, _utc(2024, 3, 2, 9, 15))["kp_now"] is None

    # F10.7 with 2 and 3 March absent: 1 March's value lasts exactly 48 h.
    start = _utc(2024, 2, 1)
    omni = _omni(start, 24 * 34, kp_fn=lambda i: 3.0,
                 f107_fn=lambda i: 150.0 if (start + timedelta(hours=i)).date() == date(2024, 3, 1) else 120.0,
                 drop=lambda t: t.month == 3 and t.day in (2, 3))
    row = _at(omni, _utc(2024, 3, 4, 0, 5))
    assert row["f107_daily"] == pytest.approx(150.0)
    assert row["f107_smoothed_27d"] is not None
    row = _at(omni, _utc(2024, 3, 4, 0, 6))
    assert row["f107_daily"] is None
    assert row["f107_smoothed_27d"] is None


def test_missing_omni_coverage_gives_nulls_not_a_crash():
    omni = _omni(_utc(2020, 1, 1), 10, kp_fn=lambda i: 3.0, f107_fn=lambda i: 100.0)
    out = add_spaceweather_features(_labels(_utc(2026, 1, 1)), omni)  # far outside coverage
    for col in SW_COLUMNS:
        assert out[col][0] is None, col


def test_horizon_hours_shifts_the_asof_reference_point():
    start = _utc(2026, 1, 1)
    omni = _omni(start, 72, kp_fn=lambda i: float(i // 3), f107_fn=lambda i: 100.0)
    ts = start + timedelta(hours=48, minutes=15)
    out_h0 = add_spaceweather_features(_labels(ts), omni, horizon_hours=0.0)
    out_h6 = add_spaceweather_features(_labels(ts), omni, horizon_hours=6.0)
    assert out_h0["kp_now"][0] == pytest.approx(15.0)
    assert out_h6["kp_now"][0] == pytest.approx(13.0)
    assert out_h6["kp_lag3h"][0] == pytest.approx(12.0)
    # horizon 6 at ts sees exactly what horizon 0 sees at ts - 6 h
    earlier = add_spaceweather_features(_labels(ts - timedelta(hours=6)), omni)
    assert out_h6.select(SW_COLUMNS).equals(earlier.select(SW_COLUMNS))
    # the target's real window_start must be unchanged on the output
    assert out_h0["window_start"][0] == out_h6["window_start"][0] == ts
