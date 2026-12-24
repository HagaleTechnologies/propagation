"""Freshness limits, statuses and the space-weather bridge (PRO-29 AC6, AC7)."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import polars as pl

from propagation.data import spaceweather
from propagation.data.spaceweather import SPACEWEATHER_SCHEMA
from propagation.features.spaceweather import add_spaceweather_features
from propagation.serving.score import (
    LIMITS_S,
    SPACE_WEATHER_INPUTS,
    bridge_space_weather,
    check_inputs,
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


def test_bridge_changes_no_feature_on_the_current_live_frame():
    # Since ADR 0012 the features read the newest FINISHED period, so the
    # current live frame already feeds every "now" feature; the rows the
    # bridge appends belong to periods that have not ended by valid_from.
    as_of = _utc(2026, 12, 22, 14, 20)
    now, valid_from, _ = issue_times(as_of)
    assert valid_from == _utc(2026, 12, 22, 14, 15)
    frame = _replay_frame(as_of)
    statuses = check_inputs(_one_spot(now), frame, now)
    assert _null_features_at(frame, valid_from) == []
    bridged, filled = bridge_space_weather(frame, _utc(2026, 12, 22, 14), now, statuses)
    assert _null_features_at(bridged, valid_from) == []
    rows = pl.DataFrame({"window_start": [valid_from]}, schema={"window_start": pl.Datetime("us", "UTC")})
    assert add_spaceweather_features(rows, bridged).select(_SW_FEATURES).equals(
        add_spaceweather_features(rows, frame).select(_SW_FEATURES)
    )
    assert filled == {"kp": 3, "f107": 1, "bz_gsm": 1, "solar_wind_speed": 1, "dst": 1}


def test_bridge_is_a_no_op_when_the_anchor_hour_is_covered():
    now = _utc(2026, 1, 20, 12, 7)
    sw = _frame(_utc(2026, 1, 19, 0), _utc(2026, 1, 20, 12))
    statuses = check_inputs(_one_spot(now), sw, now)
    bridged, filled = bridge_space_weather(sw, _utc(2026, 1, 20, 12), now, statuses)
    assert bridged.equals(sw)
    assert filled == {name: 0 for name in SPACE_WEATHER_INPUTS}


def test_bridge_leaves_interior_gaps_and_drops_rows_after_now():
    now = _utc(2026, 1, 20, 12, 7)
    n = 16  # 00:00 .. 15:00, rows after now included
    bz = [float(i) for i in range(n)]
    bz[5] = None  # interior gap at 05:00
    bz[10] = bz[11] = bz[12] = None  # trailing gap 10:00..12:00 before the anchor
    sw = _frame(_utc(2026, 1, 20, 0), _utc(2026, 1, 20, 15), bz_gsm=bz)
    statuses = check_inputs(_one_spot(now), sw, now)
    assert statuses["bz_gsm"].newest == _utc(2026, 1, 20, 9)
    bridged, filled = bridge_space_weather(sw, _utc(2026, 1, 20, 12), now, statuses)
    assert bridged["time"].max() == _utc(2026, 1, 20, 12)
    assert bridged.filter(pl.col("time") == _utc(2026, 1, 20, 5))["bz_gsm"].item() is None
    assert bridged.filter(pl.col("time") >= _utc(2026, 1, 20, 10))["bz_gsm"].to_list() == [9.0, 9.0, 9.0]
    assert filled["bz_gsm"] == 3
    assert filled["kp"] == 0
