"""Per-cell confidence tiers for the v1 prediction surface (PRO-27).

`contracts/prediction-surface.v1.schema.json` requires an integer
`confidence` from 0 to 2 per cell, computed from training label density.
`n_labels` is the number of training label rows (positive and negative) for
the cell `(tx_field, rx_field, band)`. Tier 0 below the low cut point or for
a cell absent from the table, tier 1 below the high cut point, tier 2 at or
above it. The rule and the default cut points are documented in
docs/SPEC-contract-notes.md "Model identity and confidence tiers".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import polars as pl

from propagation.data.schema import SUPPORTED_BANDS
from propagation.features.history import BAND_ORDER

DEFAULT_CUT_POINTS: tuple[int, int] = (100, 1000)
CELL_KEY: tuple[str, str, str] = ("tx_field", "rx_field", "band")
_TABLE_SCHEMA = {"tx_field": pl.Utf8, "rx_field": pl.Utf8, "band": pl.Utf8, "n_labels": pl.Int64}
_COUNT_COL = "__confidence_n_labels"


def _check_cut_points(cut_points: Any) -> tuple[int, int]:
    if not isinstance(cut_points, (tuple, list)) or len(cut_points) != 2:
        raise ValueError(f"cut_points must be two integers, got {cut_points!r}")
    low, high = cut_points
    if any(isinstance(v, bool) or not isinstance(v, int) for v in (low, high)):
        raise ValueError(f"cut_points must be two integers, got {cut_points!r}")
    if not 0 < low < high:
        raise ValueError(f"cut_points must satisfy 0 < low < high, got {cut_points!r}")
    return (low, high)


@dataclass(frozen=True, eq=False)
class ConfidenceTiers:
    table: pl.DataFrame
    cut_points: tuple[int, int] = DEFAULT_CUT_POINTS

    def __post_init__(self) -> None:
        object.__setattr__(self, "cut_points", _check_cut_points(self.cut_points))
        if list(self.table.columns) != list(_TABLE_SCHEMA):
            raise ValueError(f"confidence table columns must be {list(_TABLE_SCHEMA)}, got {self.table.columns}")
        try:
            table = self.table.cast(_TABLE_SCHEMA, strict=True)
        except Exception as exc:  # polars raises several error types on a bad cast
            raise ValueError(f"confidence table has the wrong column types: {exc}") from exc
        if table.null_count().sum_horizontal().item() > 0:
            raise ValueError("confidence table must not hold nulls")
        if table.select(pl.struct(list(CELL_KEY)).is_duplicated().any()).item():
            raise ValueError("confidence table has duplicate (tx_field, rx_field, band) cells")
        if table.height and table["n_labels"].min() < 0:
            raise ValueError("confidence table n_labels must be >= 0")
        unknown = set(table["band"].unique().to_list()) - SUPPORTED_BANDS
        if unknown:
            raise ValueError(f"confidence table has unsupported bands {sorted(unknown)}")
        object.__setattr__(self, "table", table)

    @classmethod
    def from_labels(
        cls, labels: pl.DataFrame, cut_points: tuple[int, int] = DEFAULT_CUT_POINTS
    ) -> "ConfidenceTiers":
        """Count label rows per cell. Pass the unsampled TRAINING labels only
        (train folds; docs/SPEC-labeling.md), never evaluation labels."""
        band_rank = {b: i for i, b in enumerate(BAND_ORDER)}
        counts = (
            labels.group_by(list(CELL_KEY))
            .len(name="n_labels")
            .with_columns(pl.col("n_labels").cast(pl.Int64))
            .with_columns(pl.col("band").replace_strict(band_rank, default=len(BAND_ORDER)).alias("__rank"))
            .sort(["__rank", "tx_field", "rx_field"])
            .drop("__rank")
            .select(list(_TABLE_SCHEMA))
        )
        return cls(counts, cut_points)

    def assign(self, cells: pl.DataFrame) -> pl.DataFrame:
        """Add `confidence` (Int8: 0, 1 or 2), keeping row order and height."""
        low, high = self.cut_points
        lookup = self.table.rename({"n_labels": _COUNT_COL})
        joined = cells.join(lookup, on=list(CELL_KEY), how="left", maintain_order="left")
        n = pl.col(_COUNT_COL)
        return joined.with_columns(
            pl.when(n.is_null() | (n < low)).then(0).when(n < high).then(1).otherwise(2)
            .cast(pl.Int8).alias("confidence")
        ).drop(_COUNT_COL)

    def tier_counts(self) -> dict[int, int]:
        tiers = self.assign(self.table.select(list(CELL_KEY)))["confidence"]
        return {t: int((tiers == t).sum()) for t in (0, 1, 2)}

    def to_dict(self) -> dict[str, list]:
        return {c: self.table[c].to_list() for c in _TABLE_SCHEMA}

    @classmethod
    def from_dict(cls, d: Any, cut_points: Any) -> "ConfidenceTiers":
        if not isinstance(d, dict) or set(d) != set(_TABLE_SCHEMA):
            raise ValueError(f"confidence table must be an object with keys {list(_TABLE_SCHEMA)}")
        cols = [d[c] for c in _TABLE_SCHEMA]
        if not all(isinstance(c, list) for c in cols) or len({len(c) for c in cols}) != 1:
            raise ValueError("confidence table columns must be lists of equal length")
        if not all(isinstance(v, str) for c in cols[:3] for v in c):
            raise ValueError("confidence table tx_field, rx_field and band must be strings")
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in cols[3]):
            raise ValueError("confidence table n_labels must be integers")
        table = pl.DataFrame({c: d[c] for c in _TABLE_SCHEMA}, schema=_TABLE_SCHEMA)
        if not isinstance(cut_points, (list, tuple)):
            raise ValueError(f"cut_points must be two integers, got {cut_points!r}")
        return cls(table, tuple(cut_points))
