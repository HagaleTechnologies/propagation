"""Reading hourly spot files (PRO-29 AC8)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import polars as pl
import pytest

from propagation.data.schema import SPOT_SCHEMA
from propagation.data.spaceweather import SPACEWEATHER_SCHEMA
from propagation.serving.score import (
    HISTORY_LOOKBACK,
    live_feature_matrix,
    live_labels,
    prepare_spots,
    read_spot_files,
)

NOW = datetime(2026, 1, 20, 12, 7, tzinfo=timezone.utc)
VALID_FROM = datetime(2026, 1, 20, 12, 0, tzinfo=timezone.utc)
START = VALID_FROM - HISTORY_LOOKBACK  # 2026-01-19 11:30


def _spots(rows: list[tuple]) -> pl.DataFrame:
    """rows: (ts, band, dx_call, de_call, dx_grid, de_grid)."""
    return pl.DataFrame(
        {
            "source": ["pskreporter"] * len(rows),
            "ts": [r[0] for r in rows],
            "band": [r[1] for r in rows],
            "mode": ["FT8"] * len(rows),
            "freq_hz": [14_074_000] * len(rows),
            "dx_call": [r[2] for r in rows],
            "de_call": [r[3] for r in rows],
            "dx_grid": [r[4] for r in rows],
            "de_grid": [r[5] for r in rows],
            "snr_db": [-10] * len(rows),
        },
        schema={k: v for k, v in SPOT_SCHEMA.items() if k in {
            "source", "ts", "band", "mode", "freq_hz", "dx_call", "de_call", "dx_grid", "de_grid", "snr_db"}},
    )


def _write(df: pl.DataFrame, path) -> None:
    df.write_parquet(path)


def test_reads_only_hourly_files_in_the_window(tmp_path):
    ok = _spots([(datetime(2026, 1, 20, 11, 10, tzinfo=timezone.utc), "20m", "A", "B", "FN42", "JO22")])
    _write(ok, tmp_path / "pskreporter-2026-01-20T11.parquet")
    first = _spots([(datetime(2026, 1, 19, 11, 40, tzinfo=timezone.utc), "20m", "C", "D", "FN42", "JO22")])
    _write(first, tmp_path / "rbn-2026-01-19T11.parquet")  # the hour of START: read
    # Not opened: outside the hours, or a name that is not an hourly spot file.
    garbage = b"not parquet"
    (tmp_path / "pskreporter-2026-01-19T10.parquet").write_bytes(garbage)
    (tmp_path / "pskreporter-2026-01-20T13.parquet").write_bytes(garbage)
    (tmp_path / "notes.parquet").write_bytes(garbage)
    (tmp_path / "pskreporter-2026-01-20T12.csv").write_bytes(garbage)
    (tmp_path / "PSKreporter-2026-01-20T12.parquet").write_bytes(garbage)
    (tmp_path / "pskreporter-2026-01-20T12.parquet.tmp").write_bytes(garbage)
    # 2026-01-20T12 is missing on purpose: not an error.
    spots, n_files = read_spot_files(tmp_path, START, NOW, ["20m"])
    assert n_files == 2
    assert sorted(spots["dx_call"].to_list()) == ["A", "C"]
    assert spots.schema == pl.Schema(SPOT_SCHEMA)


def test_drops_rows_after_now_before_the_window_and_off_bundle_bands(tmp_path):
    rows = [
        (datetime(2026, 1, 20, 12, 5, tzinfo=timezone.utc), "20m", "KEEP1", "R", "FN42", "JO22"),
        (NOW, "20m", "KEEP2", "R", "FN42", "JO22"),
        (NOW + timedelta(seconds=1), "20m", "LATE", "R", "FN42", "JO22"),
        (datetime(2026, 1, 20, 12, 5, tzinfo=timezone.utc), "40m", "OFFBAND", "R", "FN42", "JO22"),
    ]
    _write(_spots(rows), tmp_path / "pskreporter-2026-01-20T12.parquet")
    early = [
        (START - timedelta(seconds=1), "20m", "EARLY", "R", "FN42", "JO22"),
        (START, "20m", "KEEP3", "R", "FN42", "JO22"),
    ]
    _write(_spots(early), tmp_path / "pskreporter-2026-01-19T11.parquet")
    spots, _ = read_spot_files(tmp_path, START, NOW, ["20m", "15m"])
    assert sorted(spots["dx_call"].to_list()) == ["KEEP1", "KEEP2", "KEEP3"]

    # score() re-applies the same filter on whatever frame it is given.
    every = pl.concat([_spots(rows), _spots(early)])
    every = every.with_columns([pl.lit(None, dtype=t).alias(c) for c, t in SPOT_SCHEMA.items()
                                if c not in every.columns]).select(list(SPOT_SCHEMA))
    kept = prepare_spots(every, VALID_FROM, NOW, ["20m", "15m"])
    assert sorted(kept["dx_call"].to_list()) == ["KEEP1", "KEEP2", "KEEP3"]


def test_refuses_a_file_without_spot_columns(tmp_path):
    bad = _spots([(datetime(2026, 1, 20, 11, 10, tzinfo=timezone.utc), "20m", "A", "B", "FN42", "JO22")]).drop("ts")
    _write(bad, tmp_path / "pskreporter-2026-01-20T11.parquet")
    with pytest.raises(ValueError, match=r"spot file pskreporter-2026-01-20T11\.parquet: missing columns \['ts'\]"):
        read_spot_files(tmp_path, START, NOW, ["20m"])


def test_history_reaches_24h30m_back(tmp_path):
    yesterday = VALID_FROM - timedelta(hours=24)  # 2026-01-19 12:00
    rows = [
        # The receiver R1 (field JO) is heard from only at 11:45 yesterday ...
        (yesterday - timedelta(minutes=15), "20m", "T9", "R1", "PM95", "JO22"),
        # ... while T1 (field FN) transmits in yesterday's 12:00 window, heard elsewhere.
        (yesterday + timedelta(minutes=3), "20m", "T1", "R2", "FN42", "QF22"),
        # Today, something keeps spots fresh.
        (NOW - timedelta(minutes=2), "20m", "T1", "R2", "FN42", "QF22"),
    ]
    for row in rows:  # each row lies in its own hour
        _write(_spots([row]), tmp_path / f"pskreporter-{row[0]:%Y-%m-%dT%H}.parquet")
    spots, _ = read_spot_files(tmp_path, START, NOW, ["20m"])
    assert spots.height == 3
    labels = live_labels(prepare_spots(spots, VALID_FROM, NOW, ["20m"]), ["20m"])
    cells = pl.DataFrame({"tx_field": ["FN"], "rx_field": ["JO"], "band": ["20m"]})
    sw = pl.DataFrame({"time": [VALID_FROM - timedelta(hours=h) for h in range(48, -1, -1)]},
                      schema={"time": SPACEWEATHER_SCHEMA["time"]}).with_columns(
        [pl.lit(1.0).alias(c) for c in ("kp", "f107", "bz_gsm", "solar_wind_speed", "dst")])
    matrix = live_feature_matrix(cells, labels, sw, VALID_FROM, 0)
    assert matrix["same_hour_yesterday_open"].to_list() == [0]

    # With a 24-hour read window the 11:45 evidence is lost and the value is null.
    short, _ = read_spot_files(tmp_path, VALID_FROM - timedelta(hours=24), NOW, ["20m"])
    short_labels = live_labels(short, ["20m"])
    short_matrix = live_feature_matrix(cells, short_labels, sw, VALID_FROM, 0)
    assert short_matrix["same_hour_yesterday_open"].to_list() == [None]
