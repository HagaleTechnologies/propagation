"""Space-weather null shares of a feature matrix (PRO-42, ADR 0014).

Metric: for one feature matrix and one space-weather feature,
`null_share = (rows where the feature is null) / (rows in the matrix)`. A row
is one label row (path cell x 15-minute window), so busy paths weigh more
than quiet ones. Shares are rounded to 6 significant digits, so a single null
in millions of rows stays above 0. The features are
`propagation.features.matrix.SPACEWEATHER_COLUMNS`.

The share measures presence, not completeness: `f107_smoothed_27d` stays
non-null while its 27-day window holds fewer than 27 days, so read it
together with `f107_daily`. The lead-in year
(`propagation.data.spaceweather.omni2_year_range`) fixes the short window at
the start of a range; a short window at the end of a live range remains and
only `f107_daily`'s share reveals it.

One block shape serves every script output (bundle manifest
`training.space_weather`, acceptance reports, `spaceweather_coverage.json`):
`{"omni2_years": [y0, ..., y1], "matrices": [{"matrix", "horizon_hours",
"rows", "null_share"}]}`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import polars as pl

from propagation.features.matrix import SPACEWEATHER_COLUMNS


def _share(nulls: int, rows: int) -> float:
    return float(f"{nulls / rows:.6g}")


def spaceweather_coverage(matrix: pl.DataFrame, name: str, horizon_hours: float) -> dict[str, Any]:
    """The null share of each space-weather column present in `matrix`, in
    SPACEWEATHER_COLUMNS order. Absent columns are skipped; an empty matrix
    gives no shares. Reads null counts only, so the matrix is not copied."""
    rows = matrix.height
    cols = [c for c in SPACEWEATHER_COLUMNS if c in matrix.columns]
    null_share: dict[str, float] = {}
    if rows and cols:
        counts = matrix.select(pl.col(c).null_count() for c in cols).row(0, named=True)
        null_share = {c: _share(int(counts[c]), rows) for c in cols}
    return {
        "matrix": name,
        "horizon_hours": float(horizon_hours),
        "rows": rows,
        "null_share": null_share,
    }


def _pct(share: float) -> str:
    if 0 < share < 0.00005:
        return "<0.01%"
    return f"{share:.2%}"


def format_coverage(entry: dict[str, Any]) -> str:
    """One line for a `spaceweather_coverage` entry (ADR 0014's wording)."""
    head = f"space weather null share, {entry['matrix']} h={entry['horizon_hours']:g}h"
    rows = entry["rows"]
    if rows == 0:
        return f"{head}: no rows"
    shares = entry["null_share"]
    if not shares:
        return f"{head}, {rows:,} rows: no space-weather columns"
    body = ", ".join(f"{col} {_pct(share)}" for col, share in shares.items())
    return f"{head}, {rows:,} rows: {body}"


def space_weather_block(omni2_years: tuple[int, int], matrices: list[dict[str, Any]]) -> dict[str, Any]:
    """The recorded block: every OMNI2 year fetched (inclusive range) and one
    entry per feature matrix."""
    y0, y1 = omni2_years
    return {"omni2_years": list(range(y0, y1 + 1)), "matrices": list(matrices)}


def write_coverage_json(path: Path, block: dict[str, Any]) -> None:
    """Write `block` as JSON through a `.tmp` sibling and os.replace, so a
    reader never sees a partial file. NaN or infinity raise ValueError."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(block, allow_nan=False, indent=2) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
