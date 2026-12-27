"""PRO-36 AC4/AC5: the bounded (24h-chunked) history path equals the
unchunked body exactly at every chunk edge the slicing could get wrong."""
import random
import re
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import polars as pl

from propagation.features import history
from propagation.features.history import add_history_features

T0 = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
DAY = timedelta(hours=24)


def _row(at, tx, rx, band, n_spots, snr, open_=1):
    return {
        "window_start": at, "tx_field": tx, "rx_field": rx, "band": band,
        "n_spots": n_spots, "snr_ft8eq_p50": snr, "open": open_,
    }


def _frame(rows):
    return pl.DataFrame(
        rows,
        schema={"window_start": pl.Datetime("us", "UTC"), "tx_field": pl.Utf8, "rx_field": pl.Utf8,
                "band": pl.Utf8, "n_spots": pl.Int64, "snr_ft8eq_p50": pl.Float64, "open": pl.Int64},
    )


def _targets(times, tx="FN", rx="DM", band="20m"):
    return _frame([_row(t, tx, rx, band, 0, None) for t in sorted(times)])


def _count_body_calls(monkeypatch):
    calls = []
    real = history._history_body

    def spy(*args, **kwargs):
        calls.append(args[1].height)
        return real(*args, **kwargs)

    monkeypatch.setattr(history, "_history_body", spy)
    return calls


def _assert_bounded_equals_unchunked(monkeypatch, full_history, targets, horizon_hours=0.0, min_chunks=2):
    ref = add_history_features(full_history, targets, horizon_hours, bounded=False)
    calls = _count_body_calls(monkeypatch)
    got = add_history_features(full_history, targets, horizon_hours, bounded=True)
    assert len(calls) >= min_chunks, f"expected >= {min_chunks} chunks, body ran {len(calls)} times"
    assert got.schema == ref.schema
    assert got.columns == ref.columns
    assert got.height == ref.height
    assert got.equals(ref)
    return got


def test_chunk_boundary_target_equals_unchunked(monkeypatch):
    # Chunks start at the earliest target (T0), so T0 + 24h is a chunk edge.
    edge = T0 + DAY
    targets = pl.concat([
        _targets([T0, edge, edge + timedelta(minutes=15), T0 + 2 * DAY]),
        _targets([edge], tx="FN", rx="DN", band="17m"),
    ]).sort("window_start")
    hist = _frame([
        _row(edge - timedelta(minutes=25), "FN", "DM", "20m", 3, 4.0),
        _row(edge - timedelta(minutes=45), "FN", "DN", "20m", 2, -6.0),
        _row(edge - timedelta(minutes=30), "DM", "FN", "20m", 5, 1.0),
        _row(edge - timedelta(hours=2), "FN", "DM", "17m", 7, 9.0),
        _row(edge, "FN", "DM", "20m", 11, 2.0),
        _row(edge + timedelta(minutes=5), "FN", "EM", "20m", 1, 3.5),
        _row(T0 + timedelta(hours=23), "FN", "DM", "15m", 2, -1.0),
    ])
    got = _assert_bounded_equals_unchunked(monkeypatch, hist, targets)
    at_edge = got.filter((pl.col("window_start") == edge) & (pl.col("band") == "20m"))
    assert at_edge["same_cell_n_1h"][0] == 3


def test_history_row_at_lookback_edge_equals_unchunked(monkeypatch):
    # The second chunk starts at T0 + 24h; its history slice starts at T0,
    # inclusive. A history row exactly at T0 must count in the 24h window
    # and feed the same-hour-yesterday lookup.
    edge = T0 + DAY
    targets = _targets([T0, edge])
    hist = _frame([
        _row(T0, "FN", "DM", "20m", 6, 5.0, open_=1),
        _row(T0 - timedelta(minutes=15), "FN", "DM", "20m", 100, 5.0, open_=0),
    ])
    got = _assert_bounded_equals_unchunked(monkeypatch, hist, targets)
    at_edge = got.filter(pl.col("window_start") == edge)
    assert at_edge["same_cell_n_24h"][0] == 6
    assert at_edge["same_hour_yesterday_open"][0] == 1


def test_lookback_edge_across_dst_change_equals_unchunked(monkeypatch):
    # America/New_York springs forward on 2024-03-10, so noon on March 9
    # and noon on March 10 are 23 elapsed hours apart. The history row at
    # 11:00 on March 9 is exactly 24 elapsed hours before the second target:
    # the rolling 24h window and the yesterday lookup both reach it.
    tz = "America/New_York"
    first = datetime(2024, 3, 9, 12, 0, tzinfo=ZoneInfo(tz))
    second = datetime(2024, 3, 10, 12, 0, tzinfo=ZoneInfo(tz))
    at_edge_row = datetime(2024, 3, 9, 11, 0, tzinfo=ZoneInfo(tz))
    assert second - first == timedelta(hours=24)  # wall-clock
    assert second.astimezone(UTC) - at_edge_row.astimezone(UTC) == timedelta(hours=24)  # elapsed

    def local(frame):
        return frame.with_columns(pl.col("window_start").dt.convert_time_zone(tz))

    targets = local(_targets([first, second]))
    hist = local(_frame([_row(at_edge_row, "FN", "DM", "20m", 6, 5.0, open_=1)]))
    got = _assert_bounded_equals_unchunked(monkeypatch, hist, targets, min_chunks=1)
    at_edge = got.filter(pl.col("window_start") == second)
    assert at_edge["same_cell_n_24h"][0] == 6
    assert at_edge["same_hour_yesterday_open"][0] == 1
    assert got.schema["window_start"] == pl.Datetime("us", tz)


def test_duplicate_history_rows_across_boundary_equals_unchunked(monkeypatch):
    edge = T0 + DAY
    targets = pl.concat([
        _targets([T0 + timedelta(hours=1), edge, edge + timedelta(hours=1)]),
        _targets([edge + timedelta(hours=1)], rx="EM"),
    ]).sort("window_start")
    before, after = edge - timedelta(minutes=30), edge + timedelta(minutes=15)
    hist = _frame([
        _row(before, "FN", "DM", "20m", 4, 2.0),
        _row(before, "FN", "DM", "20m", 9, -3.0),
        _row(after, "FN", "DM", "20m", 1, None),
        _row(after, "FN", "DM", "20m", 5, 7.5),
        _row(after, "FN", "DN", "20m", 2, 1.0),
        _row(after, "FN", "DN", "20m", 3, 0.5),
    ])
    _assert_bounded_equals_unchunked(monkeypatch, hist, targets)


def test_duplicate_target_keys_multiplicity_equals_unchunked(monkeypatch):
    edge = T0 + DAY
    targets = _targets([T0, edge + timedelta(hours=2), edge + timedelta(hours=2)])
    hist = _frame([
        _row(T0 + timedelta(hours=2), "FN", "DM", "20m", 1, 3.0, open_=1),
        _row(T0 + timedelta(hours=2), "FN", "DM", "20m", 2, 4.0, open_=0),
        _row(edge + timedelta(hours=1), "FN", "DM", "20m", 3, 5.0),
    ])
    got = _assert_bounded_equals_unchunked(monkeypatch, hist, targets)
    # 2 duplicate targets x 2 yesterday rows fan out to 4, plus the T0 target.
    assert got.height == 5


def test_horizon_shift_straddling_boundary_equals_unchunked(monkeypatch):
    # With a 3h horizon the anchors sit 3h earlier: targets at T0+3h and
    # T0+27h anchor at T0 and T0+24h, a chunk edge.
    targets = _targets([T0 + timedelta(hours=3), T0 + timedelta(hours=27), T0 + timedelta(hours=26)])
    hist = _frame([
        _row(T0 + timedelta(hours=23, minutes=30), "FN", "DM", "20m", 2, 1.0),
        _row(T0 + timedelta(hours=24, minutes=30), "FN", "DM", "20m", 8, 6.0),
        _row(T0, "FN", "DM", "20m", 4, -2.0),
        _row(T0 + timedelta(hours=22), "FN", "EN", "20m", 1, 0.0),
        _row(T0 + timedelta(hours=22), "DM", "FN", "17m", 3, 2.0),
    ])
    _assert_bounded_equals_unchunked(monkeypatch, hist, targets, horizon_hours=3.0)


def test_empty_history_multiple_chunks_equals_unchunked(monkeypatch):
    targets = _targets([T0, T0 + timedelta(hours=30), T0 + timedelta(hours=60)])
    got = _assert_bounded_equals_unchunked(monkeypatch, _frame([]), targets, min_chunks=3)
    assert got["same_cell_n_24h"].to_list() == [0, 0, 0]
    assert got["same_cell_snr_24h"].null_count() == 3


def test_null_snr_and_buffer_boundary_equals_unchunked(monkeypatch):
    edge = T0 + DAY
    targets = _targets([T0, edge])
    hist = _frame([
        _row(edge - timedelta(minutes=20), "FN", "DM", "20m", 3, None),  # last available row
        _row(edge - timedelta(minutes=19), "FN", "DM", "20m", 50, 1.0),  # inside the buffer
        _row(edge - timedelta(minutes=40), "FN", "DM", "20m", 2, 4.0),
        _row(edge - timedelta(minutes=10), "FN", "DN", "20m", 7, None),
        _row(edge - timedelta(hours=3), "FN", "DM", "17m", 1, None),
    ])
    got = _assert_bounded_equals_unchunked(monkeypatch, hist, targets)
    at_edge = got.filter(pl.col("window_start") == edge)
    assert at_edge["same_cell_n_1h"][0] == 5
    assert at_edge["same_cell_snr_1h"][0] == 4.0


def test_seam_neighbors_across_boundary_equals_unchunked(monkeypatch):
    edge = T0 + DAY
    targets = pl.concat([
        _targets([T0 + timedelta(hours=1), edge + timedelta(hours=1)], tx="FN", rx="AA"),
        _targets([edge + timedelta(hours=1)], tx="FN", rx="RB"),
    ]).sort("window_start")
    hist = _frame([
        _row(edge - timedelta(minutes=30), "FN", "RA", "20m", 4, 2.0),
        _row(edge + timedelta(minutes=10), "FN", "RB", "20m", 5, 3.0),
        _row(edge - timedelta(hours=2), "FN", "AB", "20m", 6, -1.0),
        _row(edge + timedelta(minutes=20), "FN", "BA", "20m", 1, None),
        _row(T0 + timedelta(minutes=10), "FN", "AA", "20m", 2, 8.0),
    ])
    got = _assert_bounded_equals_unchunked(monkeypatch, hist, targets)
    aa = got.filter((pl.col("rx_field") == "AA") & (pl.col("window_start") == edge + timedelta(hours=1)))
    assert aa["adjacent_cell_n_3h"][0] == 4 + 5 + 6 + 1


def test_single_chunk_degenerate_equals_unchunked(monkeypatch):
    targets = _targets([T0, T0 + timedelta(hours=5), T0 + timedelta(hours=23, minutes=45)])
    hist = _frame([
        _row(T0 - timedelta(hours=2), "FN", "DM", "20m", 3, 1.0),
        _row(T0 + timedelta(hours=4), "FN", "DM", "20m", 2, 2.0),
    ])
    ref = add_history_features(hist, targets, bounded=False)
    calls = _count_body_calls(monkeypatch)
    got = add_history_features(hist, targets, bounded=True)
    assert calls == [3]
    assert got.schema == ref.schema
    assert got.equals(ref)


def test_many_keys_over_several_days_equals_unchunked(monkeypatch):
    rng = random.Random(7)
    fields = ["FN", "FM", "EN", "DM", "DN", "AA", "RA", "IO"]
    bands = ["20m", "17m", "15m"]
    rows = []
    for _ in range(600):
        at = T0 + timedelta(minutes=15 * rng.randrange(0, 4 * 24 * 4))
        snr = None if rng.random() < 0.2 else float(rng.randrange(-20, 20)) / 2
        rows.append(_row(at, rng.choice(fields), rng.choice(fields), rng.choice(bands),
                         rng.randrange(0, 6), snr, rng.randrange(0, 2)))
    hist = _frame(rows)
    targets = hist.sample(fraction=0.5, seed=3).sort("window_start")
    _assert_bounded_equals_unchunked(monkeypatch, hist, targets, min_chunks=3)


def test_max_lookback_constant_covers_lookbacks():
    def parse(window: str) -> timedelta:
        value, unit = re.fullmatch(r"(\d+)([mhd])", window).groups()
        return timedelta(**{{"m": "minutes", "h": "hours", "d": "days"}[unit]: int(value)})

    longest = max(parse(w) for w in history._LOOKBACKS.values())
    assert history._MAX_LOOKBACK >= longest
    assert history._MAX_LOOKBACK >= timedelta(hours=24)  # same-hour-yesterday lookup
    assert history._MAX_LOOKBACK >= timedelta(minutes=history.AVAIL_BUFFER_MIN)


def test_unsorted_targets_take_unchunked_path(monkeypatch):
    times = [T0 + timedelta(hours=h) for h in (0, 30, 5, 50, 26, 1)]
    targets = _frame([_row(t, "FN", "DM" if i % 2 else "DN", "20m", 0, None) for i, t in enumerate(times)])
    assert not targets["window_start"].is_sorted()
    hist = _frame([
        _row(T0 + timedelta(hours=h), "FN", rx, "20m", h % 4 + 1, float(h % 5))
        for h in range(0, 50, 3) for rx in ("DM", "DN", "EM")
    ])
    ref = add_history_features(hist, targets, bounded=False)
    calls = _count_body_calls(monkeypatch)
    got = add_history_features(hist, targets, bounded=True)
    assert calls == [targets.height]
    assert got.equals(ref)
    assert got["window_start"].to_list() == targets["window_start"].to_list()
    assert got["rx_field"].to_list() == targets["rx_field"].to_list()


def test_null_window_start_target_takes_unchunked_path(monkeypatch):
    targets = pl.concat([
        _frame([_row(None, "FN", "DM", "20m", 0, None)]),
        _targets([T0, T0 + timedelta(hours=30)]),
    ])
    hist = _frame([_row(T0 + timedelta(hours=20), "FN", "DM", "20m", 2, 1.0)])
    ref = add_history_features(hist, targets, bounded=False)
    calls = _count_body_calls(monkeypatch)
    got = add_history_features(hist, targets, bounded=True)
    assert calls == [3]
    assert got.height == 3
    assert got.equals(ref)
