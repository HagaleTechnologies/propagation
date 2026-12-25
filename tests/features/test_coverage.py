"""PRO-42: space-weather null shares of a feature matrix (ADR 0014)."""
import json
import math

import polars as pl

from propagation.features.coverage import (
    format_coverage,
    space_weather_block,
    spaceweather_coverage,
    write_coverage_json,
)
from propagation.features.matrix import FEATURE_COLUMNS, SPACEWEATHER_COLUMNS

_ELEVEN = [
    "kp_now", "kp_lag3h", "kp_lag6h", "kp_lag12h", "kp_lag24h", "kp_lag48h",
    "f107_daily", "f107_smoothed_27d", "bz_gsm_now", "solar_wind_speed_now", "dst_now",
]


def _frame(rows: int, nulls: dict[str, int] | None = None) -> pl.DataFrame:
    nulls = nulls or {}
    data = {
        col: [None] * nulls.get(col, 0) + [1.0] * (rows - nulls.get(col, 0))
        for col in SPACEWEATHER_COLUMNS
    }
    data["unrelated"] = [None] * rows
    return pl.DataFrame(data, schema={**dict.fromkeys(data, pl.Float64)})


def test_spaceweather_columns_are_the_eleven_matrix_features():
    assert SPACEWEATHER_COLUMNS == _ELEVEN
    assert len(FEATURE_COLUMNS) == 74
    i = FEATURE_COLUMNS.index("kp_now")
    assert FEATURE_COLUMNS[i:i + len(_ELEVEN)] == _ELEVEN


def test_null_share_per_space_weather_column():
    m = _frame(4, {"kp_now": 1, "bz_gsm_now": 4})
    entry = spaceweather_coverage(m, "train", 3.0)
    expected = dict.fromkeys(_ELEVEN, 0.0)
    expected.update(kp_now=0.25, bz_gsm_now=1.0)
    assert entry == {"matrix": "train", "horizon_hours": 3.0, "rows": 4, "null_share": expected}
    assert list(entry["null_share"]) == _ELEVEN


def test_absent_columns_and_empty_matrices_give_no_shares():
    only_window = pl.DataFrame({"window_start": [1, 2, 3]})
    entry = spaceweather_coverage(only_window, "eval", 0.0)
    assert entry["rows"] == 3 and entry["null_share"] == {}
    empty = _frame(0)
    entry = spaceweather_coverage(empty, "eval", 0.0)
    assert entry["rows"] == 0 and entry["null_share"] == {}


def test_shares_keep_six_significant_digits():
    assert spaceweather_coverage(_frame(3, {"kp_now": 1}), "t", 0)["null_share"]["kp_now"] == 0.333333
    big = spaceweather_coverage(_frame(300_000, {"kp_now": 1}), "t", 0)
    assert big["null_share"]["kp_now"] == 3.33333e-06


def test_format_coverage_lists_every_feature():
    shares = dict.fromkeys(_ELEVEN, 0.0)
    shares.update(kp_now=0.0717449, bz_gsm_now=1.0)
    line = format_coverage({"matrix": "train", "horizon_hours": 0.0, "rows": 2258, "null_share": shares})
    assert line == (
        "space weather null share, train h=0h, 2,258 rows: kp_now 7.17%, kp_lag3h 0.00%, "
        "kp_lag6h 0.00%, kp_lag12h 0.00%, kp_lag24h 0.00%, kp_lag48h 0.00%, f107_daily 0.00%, "
        "f107_smoothed_27d 0.00%, bz_gsm_now 100.00%, solar_wind_speed_now 0.00%, dst_now 0.00%"
    )
    tiny = spaceweather_coverage(_frame(300_000, {"kp_now": 1}), "eval", 900 / 3600)
    line = format_coverage(tiny)
    assert line.startswith("space weather null share, eval h=0.25h, 300,000 rows: kp_now <0.01%, ")
    assert all(f"{col} " in line for col in _ELEVEN)
    assert format_coverage(
        {"matrix": "eval", "horizon_hours": 3.0, "rows": 12, "null_share": {}}
    ) == "space weather null share, eval h=3h, 12 rows: no space-weather columns"
    assert format_coverage(
        {"matrix": "train", "horizon_hours": 0.0, "rows": 0, "null_share": {}}
    ) == "space weather null share, train h=0h: no rows"


def test_coverage_json_is_written_atomically_and_json_safe(tmp_path):
    entry = spaceweather_coverage(_frame(4, {"dst_now": 1}), "train", 0.0)
    block = space_weather_block((2025, 2026), [entry])
    assert block["omni2_years"] == [2025, 2026]
    assert space_weather_block((2022, 2024), [])["omni2_years"] == [2022, 2023, 2024]
    path = tmp_path / "a" / "b.json"
    write_coverage_json(path, block)
    assert json.loads(path.read_text()) == block
    json.dumps(block, allow_nan=False)
    assert all(math.isfinite(v) and 0 <= v <= 1 for v in entry["null_share"].values())
    assert list(path.parent.glob("*.tmp")) == []
