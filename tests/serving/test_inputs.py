"""Freshness limits, statuses and the space-weather fill (PRO-29 AC6, AC7; PRO-34)."""
from __future__ import annotations

import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import polars as pl
import pytest

from propagation.data import spaceweather
from propagation.data.spaceweather import SPACEWEATHER_SCHEMA
from propagation.features.spaceweather import (
    AVAILABILITY_DELAY,
    F107_TOLERANCE,
    KP_TOLERANCE,
    add_spaceweather_features,
)
from propagation.serving.score import (
    FILL_LIMITS,
    LIMITS_S,
    SPACE_WEATHER_INPUTS,
    check_inputs,
    fill_space_weather,
    issue_times,
    score,
)

SWPC_FIXTURES = Path(__file__).parent.parent / "fixtures" / "swpc_live"
SWPC_FILES = {
    "kp": "noaa-planetary-k-index.json",
    "f107": "f107_cm_flux.json",
    "bz_gsm": "rtsw_mag_1m.json",
    "solar_wind_speed": "rtsw_wind_1m.json",
    "dst": "kyoto-dst.json",
}
_SW_FEATURES = [
    "kp_now", "kp_lag3h", "kp_lag6h", "kp_lag12h", "kp_lag24h", "kp_lag48h",
    "f107_daily", "f107_smoothed_27d", "bz_gsm_now", "solar_wind_speed_now", "dst_now",
]


def _utc(*args) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


def _one_spot(ts: datetime) -> pl.DataFrame:
    return pl.DataFrame({"ts": [ts]}, schema={"ts": pl.Datetime("us", "UTC")})


def _frame(start: datetime, end: datetime, **overrides) -> pl.DataFrame:
    n = int((end - start) / timedelta(hours=1)) + 1
    times = [start + timedelta(hours=i) for i in range(n)]
    data = {"time": times}
    for col in SPACE_WEATHER_INPUTS:
        data[col] = overrides.get(col, [1.0] * n)
    return pl.DataFrame(data, schema=SPACEWEATHER_SCHEMA)


def test_limits_are_the_documented_values():
    assert LIMITS_S == {
        "spots": 1800, "kp": 21600, "f107": 172800, "bz_gsm": 21600, "solar_wind_speed": 21600, "dst": 21600,
    }


def test_age_at_limit_is_ok_and_one_second_more_is_too_old():
    now = _utc(2026, 1, 20, 12, 7)
    sw = _frame(_utc(2026, 1, 20, 0), _utc(2026, 1, 20, 12))
    at_limit = check_inputs(_one_spot(now - timedelta(seconds=1800)), sw, now)["spots"]
    assert (at_limit.age_s, at_limit.status) == (1800, "ok")
    over = check_inputs(_one_spot(now - timedelta(seconds=1801)), sw, now)["spots"]
    assert (over.age_s, over.status) == (1801, "too_old")

    # The same rule for a space-weather input: newest Kp 06:07 old -> 6 h + 0 s at 12:07.
    kp_now = _utc(2026, 1, 20, 12, 0)
    sw_kp = _frame(_utc(2026, 1, 20, 0), _utc(2026, 1, 20, 12),
                   kp=[1.0] * 7 + [None] * 6)  # newest Kp at 06:00
    st = check_inputs(_one_spot(kp_now), sw_kp, kp_now)["kp"]
    assert (st.age_s, st.status) == (21600, "ok")
    st = check_inputs(_one_spot(kp_now), sw_kp, kp_now + timedelta(seconds=1))["kp"]
    assert (st.age_s, st.status) == (21601, "too_old")


def test_stale_kp_abstains(live_case):
    now = _utc(2026, 1, 20, 12, 0, 1)
    sw = live_case.space_weather.with_columns(
        pl.when(pl.col("time") > _utc(2026, 1, 20, 6)).then(None).otherwise(pl.col("kp")).alias("kp")
    )
    result = score(live_case.bundle, live_case.spots, sw, now)
    inputs = result.document["inputs"]
    assert inputs["kp"]["age_s"] == 21601
    assert inputs["kp"]["status"] == "too_old"
    assert result.abstained
    assert inputs["abstained"] is True
    assert inputs["abstained_on"] == ["kp"]
    assert result.document["n_cells"] > 0
    assert all(v is None for row in result.document["columns"]["p_open_pct"] for v in row)


def test_missing_space_weather_column_does_not_abstain(live_case):
    sw = live_case.space_weather.with_columns(pl.lit(None, dtype=pl.Float64).alias("dst"))
    result = score(live_case.bundle, live_case.spots, sw, live_case.now)
    inputs = result.document["inputs"]
    assert inputs["dst"]["status"] == "missing"
    assert inputs["dst"]["newest"] is None and inputs["dst"]["age_s"] is None
    assert not result.abstained
    assert inputs["abstained"] is False and inputs["abstained_on"] == []
    assert "dst_now" in inputs["null_features"]
    values = [v for row in result.document["columns"]["p_open_pct"] for v in row]
    assert values and all(isinstance(v, int) for v in values)


def _replay_frame(as_of: datetime) -> pl.DataFrame:
    payloads = {col: json.loads((SWPC_FIXTURES / name).read_text()) for col, name in SWPC_FILES.items()}
    return spaceweather.build_live_frame(payloads, as_of).frame


def _null_features_at(frame: pl.DataFrame, valid_from: datetime) -> list[str]:
    rows = pl.DataFrame({"window_start": [valid_from]}, schema={"window_start": pl.Datetime("us", "UTC")})
    out = add_spaceweather_features(rows, frame)
    return [c for c in _SW_FEATURES if out[c][0] is None]


_HOURLY_INPUTS = ("bz_gsm", "solar_wind_speed", "dst")
_HOURLY_NOW = ("bz_gsm_now", "solar_wind_speed_now", "dst_now")
# The period each input's value describes, as add_spaceweather_features groups it.
_TEST_PERIODS = {
    "kp": ("3h", timedelta(hours=3)),
    "f107": ("1d", timedelta(days=1)),
    "bz_gsm": ("1h", timedelta(hours=1)),
    "solar_wind_speed": ("1h", timedelta(hours=1)),
    "dst": ("1h", timedelta(hours=1)),
}
_RAMP_START = _utc(2026, 12, 20, 0)


def _ramp_frame(end: datetime = _utc(2026, 12, 22, 16)) -> pl.DataFrame:
    """Hourly rows from 2026-12-20 00:00 through `end`: kp = block index mod 9
    over each 3-hour block, f107 = 100 + day index over each UTC day,
    bz_gsm = hour index, solar_wind_speed = 300 + hour index, dst = -hour index."""
    n = int((end - _RAMP_START) / timedelta(hours=1)) + 1
    return pl.DataFrame(
        {
            "time": [_RAMP_START + timedelta(hours=i) for i in range(n)],
            "kp": [float((i // 3) % 9) for i in range(n)],
            "f107": [100.0 + i // 24 for i in range(n)],
            "bz_gsm": [float(i) for i in range(n)],
            "solar_wind_speed": [300.0 + i for i in range(n)],
            "dst": [-float(i) for i in range(n)],
        },
        schema=SPACEWEATHER_SCHEMA,
    )


def _lag(frame: pl.DataFrame, hour: datetime, cols=_HOURLY_INPUTS) -> pl.DataFrame:
    """`cols` null on rows after `hour`, rows kept (an unpublished hour in the live frame)."""
    return frame.with_columns(
        [pl.when(pl.col("time") > hour).then(None).otherwise(pl.col(c)).alias(c) for c in cols]
    )


def _features(frame: pl.DataFrame, t: datetime) -> dict:
    rows = pl.DataFrame({"window_start": [t]}, schema={"window_start": pl.Datetime("us", "UTC")})
    return add_spaceweather_features(rows, frame, horizon_hours=0).select(_SW_FEATURES).row(0, named=True)


def test_fill_limits_are_the_documented_values():
    assert FILL_LIMITS == {
        "kp": timedelta(hours=4),
        "f107": timedelta(hours=48),
        "bz_gsm": timedelta(hours=3),
        "solar_wind_speed": timedelta(hours=3),
        "dst": timedelta(hours=3),
    }
    assert FILL_LIMITS["kp"] is KP_TOLERANCE
    assert FILL_LIMITS["f107"] is F107_TOLERANCE


def test_healthy_live_frame_feeds_the_newest_finished_hour():
    # Ticket scenario 1: since ADR 0012 the features read the newest FINISHED
    # period, so the live frame built at 14:20 (newest hourly row 13:00) feeds
    # every "now" feature and the fill has nothing to write.
    as_of = _utc(2026, 12, 22, 14, 20)
    now, valid_from, _ = issue_times(as_of)
    assert valid_from == _utc(2026, 12, 22, 14, 15)
    frame = _replay_frame(as_of)
    filled_frame, filled = fill_space_weather(frame, valid_from, now)
    assert filled == {name: 0 for name in SPACE_WEATHER_INPUTS}
    for t in (valid_from, as_of):
        got = _features(filled_frame, t)
        assert all(v is not None for v in got.values()), t
        assert got == _features(frame, t)
        assert got["bz_gsm_now"] == 1.155
        assert got["solar_wind_speed_now"] == pytest.approx(310.798333, abs=1e-6)
        assert got["dst_now"] == 19.0
        assert got["f107_daily"] == 84.0
        assert got["f107_smoothed_27d"] == pytest.approx(104.518519, abs=1e-6)
        assert got["kp_now"] == pytest.approx(2 / 3)


@pytest.mark.parametrize(("hour", "n"), [(12, 1), (11, 2)])
def test_hourly_value_up_to_3_hours_old_is_carried(hour, n):
    valid_from, now = _utc(2026, 12, 22, 14, 15), _utc(2026, 12, 22, 14, 20)
    frame = _lag(_ramp_frame(), _utc(2026, 12, 22, hour))
    filled_frame, filled = fill_space_weather(frame, valid_from, now)
    index = 48 + hour
    got = _features(filled_frame, valid_from)
    assert (got["bz_gsm_now"], got["solar_wind_speed_now"], got["dst_now"]) == (
        float(index), 300.0 + index, -float(index)
    )
    bare = _features(frame, valid_from)
    assert all(bare[c] is None for c in _HOURLY_NOW)
    assert filled == {"kp": 0, "f107": 0, "bz_gsm": n, "solar_wind_speed": n, "dst": n}


@pytest.mark.parametrize(
    ("valid_from", "expected", "n"),
    [
        (_utc(2026, 12, 22, 14, 5), 58.0, 3),  # newest value available 11:05: exactly 3 h
        (_utc(2026, 12, 22, 14, 6), None, 0),  # 3 h 1 min
        (_utc(2026, 12, 22, 14, 15), None, 0),  # 3 h 10 min
    ],
)
def test_hourly_fill_limit_is_3_hours_inclusive(valid_from, expected, n):
    now = _utc(2026, 12, 22, 15)
    frame = _lag(_ramp_frame(), _utc(2026, 12, 22, 10))
    filled_frame, filled = fill_space_weather(frame, valid_from, now)
    got = _features(filled_frame, valid_from)
    assert got["bz_gsm_now"] == expected
    if expected is None:
        assert all(got[c] is None for c in _HOURLY_NOW)
    assert filled["bz_gsm"] == n


def test_frame_6_hours_stale_gives_blank_solar_wind():
    # Ticket scenario 3: the newest solar wind row is 6 hours older than the window start.
    valid_from = _utc(2026, 12, 22, 14)
    frame = _lag(_ramp_frame(), _utc(2026, 12, 22, 8))
    filled_frame, filled = fill_space_weather(frame, valid_from, valid_from)
    got = _features(filled_frame, valid_from)
    assert all(got[c] is None for c in _HOURLY_NOW)
    assert filled["bz_gsm"] == 0


def _replay_frame_without_kp(as_of: datetime, stamp: str) -> pl.DataFrame:
    payloads = {col: json.loads((SWPC_FIXTURES / name).read_text()) for col, name in SWPC_FILES.items()}
    payloads["kp"] = [r for r in payloads["kp"] if r["time_tag"] != stamp]
    return spaceweather.build_live_frame(payloads, as_of).frame


@pytest.mark.parametrize(
    ("as_of", "expected", "n"),
    [
        (_utc(2026, 12, 22, 16, 5), 2 / 3, 3),  # block 09:00-12:00 available 12:05: 3 h 55 min
        (_utc(2026, 12, 22, 16, 20), None, 0),  # 4 h 10 min
    ],
)
def test_unpublished_kp_block_is_carried_up_to_4_hours(as_of, expected, n):
    # SWPC has not published the 12:00-15:00 block yet: its rows are null and,
    # without the fill, hide the block before it.
    now, valid_from, _ = issue_times(as_of)
    frame = _replay_frame_without_kp(as_of, "2026-12-22T12:00:00")
    filled_frame, filled = fill_space_weather(frame, valid_from, now)
    got, bare = _features(filled_frame, valid_from), _features(frame, valid_from)
    assert bare["kp_now"] is None
    if expected is None:
        assert got["kp_now"] is None
    else:
        assert got["kp_now"] == pytest.approx(expected)
    assert filled["kp"] == n
    for lag in ("kp_lag3h", "kp_lag6h", "kp_lag12h", "kp_lag24h", "kp_lag48h"):
        assert got[lag] == bare[lag], lag


@pytest.mark.parametrize(
    ("end", "valid_from", "expected", "n"),
    [
        # The 2026-12-20 value became available 2026-12-21 00:05: 38 h 10 min.
        (_utc(2026, 12, 22, 16), _utc(2026, 12, 22, 14, 15), 100.0, 24),
        # 48 h 55 min.
        (_utc(2026, 12, 23, 6), _utc(2026, 12, 23, 1), None, 0),
    ],
)
def test_f107_gap_is_carried_up_to_48_hours(end, valid_from, expected, n):
    frame = _lag(_ramp_frame(end), _utc(2026, 12, 20, 23), cols=("f107",))
    filled_frame, filled = fill_space_weather(frame, valid_from, valid_from + timedelta(minutes=5))
    assert _features(filled_frame, valid_from)["f107_daily"] == expected
    assert filled["f107"] == n


def test_fill_ignores_values_not_available_at_valid_from():
    rng = random.Random(7)
    base = _ramp_frame()
    grid = [_utc(2026, 12, 22, 9) + timedelta(minutes=15 * i) for i in range(24)]  # 09:00 .. 14:45
    for _ in range(200):
        valid_from = rng.choice(grid)
        now = valid_from + timedelta(minutes=rng.randint(0, 14))
        cols = rng.sample(SPACE_WEATHER_INPUTS, rng.randint(1, len(SPACE_WEATHER_INPUTS)))
        frame = _lag(base, _utc(2026, 12, 22, rng.randint(5, 13)), cols=tuple(cols))
        mutated = frame.with_columns(
            [
                pl.when((pl.col("time").dt.truncate(every) + length + AVAILABILITY_DELAY) > valid_from)
                .then(9999.0)
                .otherwise(pl.col(name))
                .alias(name)
                for name, (every, length) in _TEST_PERIODS.items()
            ]
        )
        original = _features(fill_space_weather(frame, valid_from, now)[0], valid_from)
        changed = _features(fill_space_weather(mutated, valid_from, now)[0], valid_from)
        assert changed == original, (valid_from, now, cols)


def test_fill_changes_nothing_when_feeds_are_current():
    now, valid_from = _utc(2026, 1, 20, 12, 7), _utc(2026, 1, 20, 12)
    sw = _frame(_utc(2026, 1, 19, 0), _utc(2026, 1, 20, 12))
    filled_frame, filled = fill_space_weather(sw, valid_from, now)
    assert filled_frame.equals(sw)
    assert filled == {name: 0 for name in SPACE_WEATHER_INPUTS}


def test_fill_leaves_interior_gaps_and_drops_rows_after_now():
    now, valid_from = _utc(2026, 1, 20, 12, 7), _utc(2026, 1, 20, 12)
    n = 16  # 00:00 .. 15:00, rows after now included
    bz = [float(i) for i in range(n)]
    bz[5] = None  # interior gap at 05:00
    bz[10] = bz[11] = bz[12] = None  # trailing gap 10:00..12:00
    sw = _frame(_utc(2026, 1, 20, 0), _utc(2026, 1, 20, 15), bz_gsm=bz)
    filled_frame, filled = fill_space_weather(sw, valid_from, now)
    assert filled_frame["time"].max() == _utc(2026, 1, 20, 12)
    assert filled_frame.filter(pl.col("time") == _utc(2026, 1, 20, 5))["bz_gsm"].item() is None
    # Only 10:00 is available at 12:00 (11:05); 11:00 and 12:00 are not yet.
    assert filled_frame.filter(pl.col("time") >= _utc(2026, 1, 20, 10))["bz_gsm"].to_list() == [9.0, None, None]
    assert filled["bz_gsm"] == 1
    assert filled["kp"] == 0


def test_fill_pads_a_short_file_frame_only_to_the_newest_available_hour():
    now, valid_from = _utc(2026, 1, 20, 12, 7), _utc(2026, 1, 20, 12)
    sw = _frame(_utc(2026, 1, 19, 0), _utc(2026, 1, 20, 9))
    filled_frame, filled = fill_space_weather(sw, valid_from, now)
    assert filled_frame["time"].max() == _utc(2026, 1, 20, 10)
    assert filled_frame.height == sw.height + 1
    pad = filled_frame.filter(pl.col("time") == _utc(2026, 1, 20, 10)).row(0, named=True)
    assert all(pad[c] == 1.0 for c in _HOURLY_INPUTS)
    assert pad["kp"] is None and pad["f107"] is None
    assert filled == {"kp": 0, "f107": 0, "bz_gsm": 1, "solar_wind_speed": 1, "dst": 1}


def test_fill_of_an_empty_frame_is_empty():
    empty = pl.DataFrame(schema=SPACEWEATHER_SCHEMA)
    filled_frame, filled = fill_space_weather(empty, _utc(2026, 1, 20, 12), _utc(2026, 1, 20, 12, 7))
    assert filled_frame.height == 0
    assert filled == {name: 0 for name in SPACE_WEATHER_INPUTS}


def _live_grid_frame(live_case, null_after: datetime | None = None) -> pl.DataFrame:
    """live_case's space weather cut to the live grid at 12:07 (rows through
    11:00), with the hourly inputs null after `null_after`."""
    frame = live_case.space_weather.filter(pl.col("time") <= _utc(2026, 1, 20, 11))
    return frame if null_after is None else _lag(frame, null_after)


def test_score_abstains_when_solar_wind_is_6_hours_stale(live_case):
    sw = _live_grid_frame(live_case, _utc(2026, 1, 20, 6))
    result = score(live_case.bundle, live_case.spots, sw, live_case.now)
    inputs = result.document["inputs"]
    assert inputs["abstained_on"] == ["bz_gsm", "solar_wind_speed", "dst"]
    assert result.abstained
    assert all(v is None for row in result.document["columns"]["p_open_pct"] for v in row)


def test_score_carries_solar_wind_within_3_hours(live_case):
    sw = _live_grid_frame(live_case, _utc(2026, 1, 20, 9))
    result = score(live_case.bundle, live_case.spots, sw, live_case.now)
    inputs = result.document["inputs"]
    assert not result.abstained and inputs["abstained_on"] == []
    assert inputs["null_features"] == []
    for name in _HOURLY_INPUTS:
        assert inputs[name]["filled_hours"] == 1, name


def test_score_blanks_solar_wind_older_than_3_hours(live_case):
    sw = _live_grid_frame(live_case, _utc(2026, 1, 20, 7))
    result = score(live_case.bundle, live_case.spots, sw, live_case.now)
    inputs = result.document["inputs"]
    assert not result.abstained and inputs["abstained_on"] == []
    assert inputs["null_features"] == list(_HOURLY_NOW)
    for name in _HOURLY_INPUTS:
        assert inputs[name]["status"] == "ok", name
        assert inputs[name]["newest"] == "2026-01-20T07:00:00Z", name
        assert inputs[name]["filled_hours"] == 0, name
    values = [v for row in result.document["columns"]["p_open_pct"] for v in row]
    assert values and all(isinstance(v, int) for v in values)
