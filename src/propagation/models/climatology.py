from __future__ import annotations

import polars as pl


class ClimatologyModel:
    """M-0 baseline (ARCHITECTURE.md sec 5): historical open-rate per
    (tx_field, rx_field, band, hour_of_day).

    Scope note: ARCHITECTURE groups by (path-cell, band, hour-of-day, month) at
    similar smoothed SSN. M0 trains on a single band/month, where month and SSN
    have no variation to group on — those dimensions become meaningful once
    multi-year history accumulates (M3). This class implements the reduced
    grouping M0 can actually exercise; widen it when month/SSN history exists.
    """

    def __init__(self) -> None:
        self._rates: pl.DataFrame | None = None
        self._global_rate: float = 0.5

    def fit(self, train_labels: pl.DataFrame) -> "ClimatologyModel":
        working = train_labels.with_columns(pl.col("window_start").dt.hour().alias("hour_of_day"))
        self._global_rate = float(working["open"].cast(pl.Float64).mean())
        self._rates = (
            working.group_by(["tx_field", "rx_field", "band", "hour_of_day"])
            .agg(pl.col("open").cast(pl.Float64).mean().alias("p_open"))
        )
        return self

    COUNT_COLUMNS = ("tx_field", "rx_field", "band", "hour_of_day", "n", "n_open")

    @classmethod
    def from_counts(cls, counts: pl.DataFrame) -> "ClimatologyModel":
        """The model `fit` would give on the labels these counts came from.

        `counts` has one row per (tx_field, rx_field, band, hour_of_day) with
        `n` labels and `n_open` open labels. Rows from several days may repeat
        a group; they are summed again. Raises ValueError on missing columns,
        no rows, or a total `n` of 0 (an empty label frame makes `fit` fail
        too, with a TypeError)."""
        missing = [c for c in cls.COUNT_COLUMNS if c not in counts.columns]
        if missing:
            raise ValueError(f"label counts lack columns {missing}")
        if counts.height == 0:
            raise ValueError("label counts have no rows")
        total_n = int(counts["n"].cast(pl.Int64).sum())
        if total_n <= 0:
            raise ValueError("label counts total n is 0")
        total_open = int(counts["n_open"].cast(pl.Int64).sum())
        model = cls()
        model._global_rate = total_open / total_n
        model._rates = (
            counts.with_columns(pl.col("hour_of_day").cast(pl.Int8))
            .group_by(["tx_field", "rx_field", "band", "hour_of_day"])
            .agg(
                pl.col("n").cast(pl.Int64).sum().alias("_n"),
                pl.col("n_open").cast(pl.Int64).sum().alias("_n_open"),
            )
            .filter(pl.col("_n") > 0)
            .select(
                "tx_field", "rx_field", "band", "hour_of_day",
                (pl.col("_n_open").cast(pl.Float64) / pl.col("_n").cast(pl.Float64)).alias("p_open"),
            )
        )
        return model

    def predict(self, cells: pl.DataFrame) -> pl.DataFrame:
        if self._rates is None:
            raise RuntimeError("call fit() before predict()")
        working = cells.with_columns(pl.col("window_start").dt.hour().alias("hour_of_day"))
        # maintain_order="left": callers pair predictions with the input by
        # position (propagation.eval.compare.aligned_p_open, PRO-33), and
        # polars does not promise left-join row order unless asked.
        joined = working.join(
            self._rates, on=["tx_field", "rx_field", "band", "hour_of_day"], how="left",
            maintain_order="left",
        )
        return joined.with_columns(pl.col("p_open").fill_null(self._global_rate))
