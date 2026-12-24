"""Which cells a live surface lists, in what order, with what numbers (PRO-29 AC9)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import polars as pl

from propagation.serving.score import active_cells, to_pct

VALID_FROM = datetime(2026, 1, 20, 12, 0, tzinfo=timezone.utc)


def _labels(rows: list[tuple]) -> pl.DataFrame:
    """rows: (window_start, tx_field, rx_field, band)."""
    return pl.DataFrame(
        rows, schema={"window_start": pl.Datetime("us", "UTC"), "tx_field": pl.Utf8,
                      "rx_field": pl.Utf8, "band": pl.Utf8}, orient="row",
    ).with_columns(pl.lit(1, dtype=pl.Int8).alias("open"))


def test_active_window_bounds():
    labels = _labels([
        (VALID_FROM - timedelta(hours=24, minutes=15), "AA", "BB", "20m"),  # too old
        (VALID_FROM - timedelta(hours=24), "CC", "DD", "20m"),  # first window in
        (VALID_FROM, "EE", "FF", "20m"),  # the valid_from window itself
        (VALID_FROM + timedelta(minutes=15), "GG", "HH", "20m"),  # after: never seen live
    ])
    cells = active_cells(labels, VALID_FROM)
    assert cells.rows() == [("CC", "DD", "20m"), ("EE", "FF", "20m")]


def test_cells_sort_by_band_order_then_fields():
    t = VALID_FROM - timedelta(hours=1)
    labels = _labels([
        (t, "JO", "FN", "10m"), (t, "FN", "JO", "15m"), (t, "AA", "ZZ", "20m"),
        (t, "FN", "AA", "15m"), (t, "FN", "AA", "40m"), (VALID_FROM, "FN", "AA", "15m"),
        (t, "EM", "IO", "20m"),
    ])
    cells = active_cells(labels, VALID_FROM)
    assert cells.rows() == [
        ("FN", "AA", "40m"), ("AA", "ZZ", "20m"), ("EM", "IO", "20m"),
        ("FN", "AA", "15m"), ("FN", "JO", "15m"), ("JO", "FN", "10m"),
    ]


def test_pct_rounds_half_up():
    p = pl.Series([0.125, 0.375, 0.5, 0.0, 1.0, None, 0.004, 0.996], dtype=pl.Float64)
    assert to_pct(p).to_list() == [13, 38, 50, 0, 100, None, 0, 100]
