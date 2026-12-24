"""Daily scoreboard: stored v1 surfaces scored against what happened (PRO-31).

For one UTC day this reads the stored surfaces (the publisher's
`surface-YYYYMMDDTHHMMSSZ.json.gz` files), labels the day's target windows
from the hourly spot files with the same label code evaluation uses
(`serving.score.live_labels`), pairs each surface slot with its label, and
writes one history row per model version, band and horizon. Each row holds
the model's Brier score, clipped log loss, pair count, open rate and
coverage, plus the same measures for climatology on the same pairs and for
P.533 on its own pairs. Every run rewrites a Markdown and a JSON summary for
the last 7 and 30 days.

    python -m propagation.eval.scoreboard --surfaces-dir DIR --spots-dir DIR \\
        --out-dir DIR --day YYYY-MM-DD

Runbook: docs/scoreboard.md. Decisions: docs/DECISIONS/0013-live-scoreboard.md.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import polars as pl

from propagation.contract import Refused, read_document, validate
from propagation.contract.cli import EX_USAGE as EX_USAGE  # re-exported: exit code 64
from propagation.contract.cli import _Parser
from propagation.eval.compare import (
    DEFAULT_DRAWS,
    DEFAULT_RULE,
    DEFAULT_SEED,
    INTERVAL,
    LOG_LOSS_CLIP,
    MIN_DAYS,
    _atomic_write,
    _json_safe,
    day_draw_counts,
    pair_predictions,
    relative_change_interval,
    summarize_pairs,
)
from propagation.features.history import BAND_ORDER
from propagation.models.climatology import ClimatologyModel
from propagation.models.p533 import P533Model, ssn_on_or_before
from propagation.models.p533_build import binary_path
from propagation.serving.publish import SURFACE_RE
from propagation.serving.score import live_labels, read_spot_files

PROG = "python -m propagation.eval.scoreboard"
HISTORY_NAME = "scoreboard.parquet"
SUMMARY_JSON = "summary.json"
SUMMARY_MD = "summary.md"
LOCK_NAME = ".scoreboard.lock"
COUNTS_DIR = "label_counts"
CACHE_DIR = "cache"
P533_CACHE_NAME = "p533_scores.parquet"
SUMMARY_SCHEMA = "propagation.scoreboard-summary.v1"
HISTORY_SCHEMA_VERSION = 1
WINDOWS = (7, 30)
DEFAULT_CLIMATOLOGY_DAYS = 28
LABEL_PAD = timedelta(minutes=30)
WINDOW = timedelta(minutes=15)
WINDOW_S = 900
DAY = timedelta(days=1)

POPULATION = (
    "Scored set: cells (transmit field, receive field, band, 15-minute window) in the "
    "activity-gated label universe, meaning at least one qualifying spot, or an active "
    "monitor and transmitter on that band. A cell with no label is not scored and is not "
    "treated as closed. Scores describe paths where activity was observable, not all paths."
)
WEIGHTS = (
    "Every scored pair weighs 1, the same as scripts/eval_m3.py: the evaluation drivers pass "
    "no weight column (ADR 0011). The scored set is the full unsampled label set."
)

CLIM_NO_HISTORY = "no label history before the day"
P533_NOT_BUILT = "binary not built"
P533_NO_SSN = "no SSN table"
P533_SKIPPED = "skipped (--no-p533)"

BETTER = "better"
WORSE = "worse"
NO_CLEAR = "no clear difference"
ONE_DAY = "one day only"
NOT_ENOUGH = "not enough data"

EX_OK = 0
EX_FAILED = 1
EX_BUSY = 75  # EX_TEMPFAIL: another run holds the lock

KEY = ("window_start", "tx_field", "rx_field", "band")
CELL = ("tx_field", "rx_field", "band")
MODEL_KEY = ("model_id", "model_version", "trained_through")
ROW_KEY = ("day", *MODEL_KEY, "band", "horizon_s")
_NAME_FORMAT = "%Y%m%dT%H%M%SZ"
_TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
_BAND_RANK = {b: i for i, b in enumerate(BAND_ORDER)}

HISTORY_SCHEMA: dict[str, Any] = {
    "day": pl.Date,
    "model_id": pl.Utf8,
    "model_version": pl.Utf8,
    "trained_through": pl.Utf8,
    "band": pl.Utf8,
    "horizon_s": pl.Int64,
    "n_surfaces": pl.Int64,
    "n_windows": pl.Int64,
    "n_slots": pl.Int64,
    "n_null_slots": pl.Int64,
    "coverage": pl.Float64,
    "n_labeled": pl.Int64,
    "n_pairs": pl.Int64,
    "n_open": pl.Int64,
    "open_rate": pl.Float64,
    "brier_sum": pl.Float64,
    "log_loss_sum": pl.Float64,
    "brier": pl.Float64,
    "log_loss": pl.Float64,
    "clim_brier_sum": pl.Float64,
    "clim_log_loss_sum": pl.Float64,
    "clim_brier": pl.Float64,
    "clim_log_loss": pl.Float64,
    "clim_reason": pl.Utf8,
    "clim_fit_days": pl.Int64,
    "clim_fit_rows": pl.Int64,
    "p533_n_pairs": pl.Int64,
    "p533_n_open": pl.Int64,
    "p533_model_brier_sum": pl.Float64,
    "p533_model_log_loss_sum": pl.Float64,
    "p533_brier_sum": pl.Float64,
    "p533_log_loss_sum": pl.Float64,
    "p533_model_brier": pl.Float64,
    "p533_model_log_loss": pl.Float64,
    "p533_brier": pl.Float64,
    "p533_log_loss": pl.Float64,
    "p533_ssn": pl.Float64,
    "p533_reason": pl.Utf8,
    "p533_ssn_month": pl.Utf8,
    "day_surfaces": pl.Int64,
    "day_surfaces_invalid": pl.Int64,
    "spot_files": pl.Int64,
    "day_labels": pl.Int64,
    "scored_at": pl.Datetime("us", "UTC"),
    "schema_version": pl.Int32,
}
_COUNTS_SCHEMA: dict[str, Any] = {
    "tx_field": pl.Utf8,
    "rx_field": pl.Utf8,
    "band": pl.Utf8,
    "hour_of_day": pl.Int8,
    "n": pl.Int64,
    "n_open": pl.Int64,
}


class ScoreboardError(Exception):
    """An input error, a refused re-score or a bad history file: exit 1."""


# ---------------------------------------------------------------------------
# Surfaces
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SurfaceSlots:
    """One stored surface reduced to its slots with a target in the day:
    columns tx_field, rx_field, band and one Int16 column `h<seconds>` per
    kept horizon (p_open_pct, null where the model abstained)."""

    model: tuple[str, str, str]
    valid_from: datetime
    horizons: tuple[int, ...]
    frame: pl.DataFrame


@dataclass
class DaySlots:
    day: date
    surfaces: list[SurfaceSlots] = field(default_factory=list)
    n_read: int = 0
    n_invalid: int = 0
    first_valid_from: datetime | None = None
    last_valid_from: datetime | None = None
    skipped_horizons: tuple[int, ...] = ()

    @property
    def bands(self) -> list[str]:
        present: set[str] = set()
        for s in self.surfaces:
            present.update(s.frame["band"].unique().to_list())
        return sorted(present, key=lambda b: (_BAND_RANK.get(b, len(BAND_ORDER)), b))


def _day_start(day: date) -> datetime:
    return datetime.combine(day, time(0), tzinfo=timezone.utc)


def _parse_utc(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.strptime(value, _TIME_FORMAT).replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def surface_range(day: date) -> tuple[datetime, datetime]:
    """valid_from range whose slots can target `day`: D - 24 h to D 23:45 (D1)."""
    start = _day_start(day)
    return start - DAY, start + DAY - WINDOW


def read_day_slots(surfaces_dir: Path | str, day: date) -> DaySlots:
    """Top-level `SURFACE_RE` files with a name time from D - 24 h to D 23:45,
    read with `read_document` and checked with `validate` (no `now`). A file
    that fails either, or whose content `valid_from` differs from its name,
    is skipped and counted in `n_invalid` (D16)."""
    lo, hi = surface_range(day)
    start = _day_start(day)
    out = DaySlots(day=day)
    skipped: set[int] = set()
    for path in sorted(Path(surfaces_dir).iterdir()):
        m = SURFACE_RE.match(path.name)
        if m is None or not path.is_file():
            continue
        name_time = datetime.strptime(m.group(1), _NAME_FORMAT).replace(tzinfo=timezone.utc)
        if not lo <= name_time <= hi:
            continue
        try:
            document = read_document(path)
        except (Refused, OSError):
            out.n_invalid += 1
            continue
        if validate(document) or not isinstance(document, dict):
            out.n_invalid += 1
            continue
        valid_from = _parse_utc(document.get("valid_from"))
        if valid_from != name_time:
            out.n_invalid += 1
            continue
        model = document["model"]
        key = (str(model["id"]), str(model["version"]), str(model["trained_through"]))
        columns = document["columns"]
        rows = columns["p_open_pct"]
        kept: list[int] = []
        series: list[pl.Series] = []
        for j, h in enumerate(document["horizons_s"]):
            target = valid_from + timedelta(seconds=int(h))
            if not start <= target < start + DAY:
                continue
            if int(h) % WINDOW_S != 0:
                skipped.add(int(h))
                continue
            kept.append(int(h))
            series.append(pl.Series(f"h{int(h)}", [row[j] for row in rows], dtype=pl.Int16))
        out.n_read += 1
        if out.first_valid_from is None or valid_from < out.first_valid_from:
            out.first_valid_from = valid_from
        if out.last_valid_from is None or valid_from > out.last_valid_from:
            out.last_valid_from = valid_from
        if not kept:
            continue
        frame = pl.DataFrame({
            "tx_field": pl.Series(columns["tx_field"], dtype=pl.Utf8),
            "rx_field": pl.Series(columns["rx_field"], dtype=pl.Utf8),
            "band": pl.Series(columns["band"], dtype=pl.Utf8),
        }).with_columns(series)
        out.surfaces.append(SurfaceSlots(key, valid_from, tuple(kept), frame))
    out.skipped_horizons = tuple(sorted(skipped))
    return out


# ---------------------------------------------------------------------------
# Labels and climatology
# ---------------------------------------------------------------------------


def label_day(spots_dir: Path | str, day: date, bands: Sequence[str]) -> tuple[pl.DataFrame, int]:
    """Labels for the windows inside `day`, built by `live_labels` from spots
    read from D - 30 min to D + 1 day + 30 min, so receiver uptime at the day's
    edges sees the same evidence as inside it (D2). Returns the labels and the
    number of spot files read. Raises ValueError for an unreadable spot file."""
    start = _day_start(day)
    spots, n_files = read_spot_files(spots_dir, start - LABEL_PAD, start + DAY + LABEL_PAD, bands)
    labels = live_labels(spots, list(bands))
    labels = labels.filter(
        (pl.col("window_start") >= start) & (pl.col("window_start") < start + DAY)
    )
    return labels, n_files


def label_counts(labels: pl.DataFrame) -> pl.DataFrame:
    """(tx_field, rx_field, band, hour_of_day, n, n_open) of a label frame (D8)."""
    if labels.height == 0:
        return pl.DataFrame(schema=_COUNTS_SCHEMA)
    return (
        labels.with_columns(pl.col("window_start").dt.hour().cast(pl.Int8).alias("hour_of_day"))
        .group_by(["tx_field", "rx_field", "band", "hour_of_day"])
        .agg(
            pl.len().cast(pl.Int64).alias("n"),
            pl.col("open").cast(pl.Int64).sum().alias("n_open"),
        )
        .sort(["band", "tx_field", "rx_field", "hour_of_day"])
        .select([pl.col(c).cast(t) for c, t in _COUNTS_SCHEMA.items()])
    )


def _atomic_parquet(frame: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    try:
        frame.write_parquet(tmp)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def counts_path(out_dir: Path | str, day: date) -> Path:
    return Path(out_dir) / COUNTS_DIR / f"{day.isoformat()}.parquet"


@dataclass
class Baseline:
    """A baseline model for one run, or None with the reason it is empty."""

    model: Any = None
    reason: str | None = None
    fit_days: int | None = None
    fit_rows: int | None = None
    ssn_month: str | None = None
    ssn: float | None = None


def climatology_lag_days(horizon_s: int) -> int:
    """Whole days to drop before `day` so climatology for horizon `horizon_s`
    learns only from days that ended by the earliest `valid_from` it scores.
    The earliest window of D is D 00:00, from valid_from D 00:00 - h, so a day d
    may enter only when d + 1 day <= D 00:00 - h: ceil(h / 1 day) days."""
    return max(0, -(-int(horizon_s) // int(DAY.total_seconds())))


def load_climatology(
    out_dir: Path | str, spots_dir: Path | str, day: date, bands: Sequence[str], n_days: int,
    *, lag_days: int = 0,
) -> tuple[Baseline, list[str]]:
    """`ClimatologyModel.from_counts` over the label counts of the `n_days`
    days before `day - lag_days` (never `day` itself; `lag_days` comes from
    `climatology_lag_days`). A missing count file is labeled from the spot
    directory and written; a day with no spot files is skipped; a spot-file
    error on such a day skips it with a warning line (D8)."""
    warnings: list[str] = []
    frames: list[pl.DataFrame] = []
    for back in range(n_days + lag_days, lag_days, -1):
        d = day - timedelta(days=back)
        path = counts_path(out_dir, d)
        if path.is_file():
            try:
                frames.append(pl.read_parquet(path))
                continue
            except (OSError, pl.exceptions.PolarsError) as exc:
                warnings.append(f"climatology relabels {d.isoformat()}: unreadable counts ({exc})")
        try:
            labels, n_files = label_day(spots_dir, d, bands)
        except ValueError as exc:
            warnings.append(f"climatology skips {d.isoformat()}: {exc}")
            continue
        if n_files == 0 or labels.height == 0:
            continue  # nothing cached: a later run labels this day again
        counts = label_counts(labels)
        _atomic_parquet(counts, path)
        frames.append(counts)
    frames = [f for f in frames if f.height]
    if not frames:
        return Baseline(reason=CLIM_NO_HISTORY, fit_days=0, fit_rows=0), warnings
    counts = pl.concat([f.select([pl.col(c).cast(t) for c, t in _COUNTS_SCHEMA.items()])
                        for f in frames])
    total = int(counts["n"].sum())
    if total == 0:
        return Baseline(reason=CLIM_NO_HISTORY, fit_days=0, fit_rows=0), warnings
    model = ClimatologyModel.from_counts(counts)
    return Baseline(model=model, fit_days=len(frames), fit_rows=total), warnings


def _p533_binary_exists() -> bool:
    try:
        return binary_path().exists()
    except FileNotFoundError:
        return False


def load_p533(
    day: date,
    cache_dir: Path | str,
    *,
    skip: bool,
    workers: int | None,
    binary_exists: Callable[[], bool] | None = None,
    ssn_lookup: Callable[[str, Path], tuple[str, float]] = ssn_on_or_before,
) -> Baseline:
    """P.533 for the day's month, or an empty baseline with its reason (D9)."""
    if skip:
        return Baseline(reason=P533_SKIPPED)
    exists = binary_exists or _p533_binary_exists
    if not exists():
        return Baseline(reason=P533_NOT_BUILT)
    cache_dir = Path(cache_dir)
    month = f"{day.year:04d}-{day.month:02d}"
    try:
        used, ssn = ssn_lookup(month, cache_dir)
    except (KeyError, httpx.HTTPError, OSError, ValueError, TypeError):
        return Baseline(reason=P533_NO_SSN)
    model = P533Model({month: float(ssn)}, max_workers=workers,
                      cache_path=cache_dir / P533_CACHE_NAME)
    return Baseline(model=model, ssn_month=used, ssn=float(ssn))


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def _mean(total: float | None, n: int | None) -> float | None:
    if total is None or not n:
        return None
    return float(total) / n


def _sums_by_band(
    pairs: pl.DataFrame, p: dict[str, pl.Series], models: list[str], horizon_s: int
) -> dict[str, dict[str, float]]:
    """{band: {n, n_open, brier_<m>, log_loss_<m>}} over rows where every
    model in `models` has a value (compare.summarize_pairs, unit weights)."""
    if pairs.height == 0:
        return {}
    paired = pair_predictions(pairs, {m: p[m] for m in models})
    summary = summarize_pairs(paired, models, horizon_hours=horizon_s / 3600, weight_col=None)
    out: dict[str, dict[str, float]] = {}
    for row in summary.daily.iter_rows(named=True):
        out[row["band"]] = row
    return out


def score_day(
    slots: DaySlots,
    labels: pl.DataFrame,
    climatology: Baseline | Mapping[int, Baseline],
    p533: Baseline,
    *,
    day: date,
    scored_at: datetime,
    spot_files: int,
) -> pl.DataFrame:
    """One row per (model_id, model_version, trained_through, band, horizon_s)
    with the D14 columns (D3 to D7, D12). Slots join labels on window, tx
    field, rx field and band; a slot with no label is unscored, never closed.
    `climatology` is one baseline for every horizon, or one per horizon
    (`_run` cuts each off at its horizon's earliest `valid_from`)."""
    label_frame = labels.select(
        pl.col("window_start").cast(pl.Datetime("us", "UTC")),
        *[pl.col(c).cast(pl.Utf8) for c in CELL],
        pl.col("open").cast(pl.Boolean),
    )
    groups: dict[tuple[str, str, str], list[SurfaceSlots]] = {}
    for s in slots.surfaces:
        groups.setdefault(s.model, []).append(s)
    day_common = {
        "day_surfaces": slots.n_read,
        "day_surfaces_invalid": slots.n_invalid,
        "spot_files": spot_files,
        "day_labels": labels.height,
        "scored_at": scored_at,
        "schema_version": HISTORY_SCHEMA_VERSION,
    }
    rows: list[dict[str, Any]] = []
    for model_key in sorted(groups):
        members = groups[model_key]
        horizons = sorted({h for s in members for h in s.horizons})
        for h in horizons:
            clim = climatology[h] if isinstance(climatology, Mapping) else climatology
            parts = [
                s.frame.select(*CELL, pl.col(f"h{h}").alias("pct")).with_columns(
                    pl.lit(s.valid_from + timedelta(seconds=h))
                    .cast(pl.Datetime("us", "UTC")).alias("window_start")
                )
                for s in members if h in s.horizons
            ]
            n_surfaces = len(parts)
            long = pl.concat(parts, how="vertical")
            coverage = (
                long.group_by("band")
                .agg(
                    pl.col("window_start").n_unique().cast(pl.Int64).alias("n_windows"),
                    pl.len().cast(pl.Int64).alias("n_slots"),
                    pl.col("pct").is_null().sum().cast(pl.Int64).alias("n_null_slots"),
                )
            )
            labeled = long.join(label_frame, on=list(KEY), how="inner")
            n_labeled = dict(labeled.group_by("band").len().iter_rows())
            pairs = labeled.filter(pl.col("pct").is_not_null()).sort(list(KEY))
            p: dict[str, pl.Series] = {
                "model": (pairs["pct"].cast(pl.Float64) / 100.0).alias("p_model")
            }
            cells = pairs.select(*KEY)
            if clim.model is not None and pairs.height:
                p["clim"] = clim.model.predict(cells)["p_open"].cast(pl.Float64)
            if p533.model is not None and pairs.height:
                p["p533"] = p533.model.predict(cells)["p_open"].cast(pl.Float64)
            clim_models = ["model", "clim"] if clim.model is not None else ["model"]
            clim_sums = _sums_by_band(pairs, p, clim_models, h)
            p533_sums = (
                _sums_by_band(pairs, p, ["model", "p533"], h) if p533.model is not None else {}
            )
            for cov in coverage.iter_rows(named=True):
                band = cov["band"]
                cs = clim_sums.get(band)
                n_pairs = int(cs["n"]) if cs else 0
                n_open = int(cs["n_open"]) if cs else 0
                brier_sum = float(cs["brier_model"]) if cs else 0.0
                ll_sum = float(cs["log_loss_model"]) if cs else 0.0
                row: dict[str, Any] = {
                    "day": day,
                    "model_id": model_key[0],
                    "model_version": model_key[1],
                    "trained_through": model_key[2],
                    "band": band,
                    "horizon_s": h,
                    "n_surfaces": n_surfaces,
                    "n_windows": cov["n_windows"],
                    "n_slots": cov["n_slots"],
                    "n_null_slots": cov["n_null_slots"],
                    "coverage": 1.0 - cov["n_null_slots"] / cov["n_slots"],
                    "n_labeled": int(n_labeled.get(band, 0)),
                    "n_pairs": n_pairs,
                    "n_open": n_open,
                    "open_rate": _mean(n_open, n_pairs),
                    "brier_sum": brier_sum,
                    "log_loss_sum": ll_sum,
                    "brier": _mean(brier_sum, n_pairs),
                    "log_loss": _mean(ll_sum, n_pairs),
                }
                if clim.model is not None:
                    cb = float(cs["brier_clim"]) if cs else 0.0
                    cl = float(cs["log_loss_clim"]) if cs else 0.0
                    row.update(clim_brier_sum=cb, clim_log_loss_sum=cl,
                               clim_brier=_mean(cb, n_pairs), clim_log_loss=_mean(cl, n_pairs),
                               clim_reason=None)
                else:
                    row.update(clim_brier_sum=None, clim_log_loss_sum=None, clim_brier=None,
                               clim_log_loss=None, clim_reason=clim.reason)
                row.update(clim_fit_days=clim.fit_days, clim_fit_rows=clim.fit_rows)
                if p533.model is not None:
                    ps = p533_sums.get(band)
                    pn = int(ps["n"]) if ps else 0
                    sums = {
                        "p533_model_brier_sum": float(ps["brier_model"]) if ps else 0.0,
                        "p533_model_log_loss_sum": float(ps["log_loss_model"]) if ps else 0.0,
                        "p533_brier_sum": float(ps["brier_p533"]) if ps else 0.0,
                        "p533_log_loss_sum": float(ps["log_loss_p533"]) if ps else 0.0,
                    }
                    row.update(
                        p533_n_pairs=pn,
                        p533_n_open=int(ps["n_open"]) if ps else 0,
                        **sums,
                        p533_model_brier=_mean(sums["p533_model_brier_sum"], pn),
                        p533_model_log_loss=_mean(sums["p533_model_log_loss_sum"], pn),
                        p533_brier=_mean(sums["p533_brier_sum"], pn),
                        p533_log_loss=_mean(sums["p533_log_loss_sum"], pn),
                        p533_ssn=p533.ssn, p533_reason=None, p533_ssn_month=p533.ssn_month,
                    )
                else:
                    row.update(p533_reason=p533.reason)
                row.update(day_common)
                rows.append(row)
    frame = pl.DataFrame(rows, schema=HISTORY_SCHEMA) if rows else pl.DataFrame(
        schema=HISTORY_SCHEMA)
    return sort_history(frame)


def sort_history(frame: pl.DataFrame) -> pl.DataFrame:
    if frame.height == 0:
        return frame
    return (
        frame.with_columns(
            pl.col("band").replace_strict(_BAND_RANK, default=len(BAND_ORDER),
                                          return_dtype=pl.Int64).alias("_rank")
        )
        .sort(["day", "model_id", "model_version", "trained_through", "_rank", "band",
               "horizon_s"])
        .drop("_rank")
    )


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------


def read_history(out_dir: Path | str) -> pl.DataFrame | None:
    """The stored history, or None. Raises ScoreboardError when its
    schema_version is not HISTORY_SCHEMA_VERSION."""
    path = Path(out_dir) / HISTORY_NAME
    if not path.exists():
        return None
    try:
        history = pl.read_parquet(path)
    except (OSError, pl.exceptions.PolarsError) as exc:
        raise ScoreboardError(f"{path}: unreadable history ({exc})") from exc
    if "schema_version" not in history.columns:
        raise ScoreboardError(f"{path}: history has no schema_version column")
    versions = set(history["schema_version"].unique().to_list())
    if history.height and versions != {HISTORY_SCHEMA_VERSION}:
        raise ScoreboardError(
            f"{path}: history schema_version {sorted(versions, key=str)} is not "
            f"{HISTORY_SCHEMA_VERSION}"
        )
    missing = [c for c in HISTORY_SCHEMA if c not in history.columns]
    if missing:
        raise ScoreboardError(f"{path}: history lacks columns {missing}")
    return history.select([pl.col(c).cast(t) for c, t in HISTORY_SCHEMA.items()])


def less_data_message(
    history: pl.DataFrame | None, day: date, n_surfaces: int, n_files: int
) -> str | None:
    """The refusal when `day` is stored and this run found fewer surfaces or
    fewer spot files than the stored rows recorded (D13), else None."""
    if history is None:
        return None
    old = history.filter(pl.col("day") == day)
    if old.height == 0:
        return None
    old_surfaces = int(old["day_surfaces"].max())
    old_files = int(old["spot_files"].max())
    if n_surfaces >= old_surfaces and n_files >= old_files:
        return None
    return (
        f"{day.isoformat()} was scored from {old_surfaces} surfaces and {old_files} spot files; "
        f"this run found {n_surfaces} surfaces and {n_files} spot files. History unchanged. "
        f"Pass --allow-less-data to replace it."
    )


def write_history(
    out_dir: Path | str, rows: pl.DataFrame, day: date, *, allow_less_data: bool
) -> tuple[pl.DataFrame, int]:
    """Replace `day`'s rows in the history with `rows` and write it
    atomically. Returns the new history and the number of rows replaced."""
    out_dir = Path(out_dir)
    old = read_history(out_dir)
    if not allow_less_data and rows.height:
        message = less_data_message(old, day, int(rows["day_surfaces"][0]),
                                    int(rows["spot_files"][0]))
        if message:
            raise ScoreboardError(message)
    rows = rows.select([pl.col(c).cast(t) for c, t in HISTORY_SCHEMA.items()])
    if old is None:
        replaced, kept = 0, rows.clear()
    else:
        replaced = old.filter(pl.col("day") == day).height
        kept = old.filter(pl.col("day") != day)
    history = sort_history(pl.concat([kept, rows], how="vertical"))
    _atomic_parquet(history, out_dir / HISTORY_NAME)
    return history, replaced


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------


def _enough(n_pairs: int, n_open: int) -> bool:
    rule = DEFAULT_RULE
    return (n_pairs >= rule.min_pairs and n_open >= rule.min_open
            and n_pairs - n_open >= rule.min_closed)


_DRAWS_CACHE: dict[int, np.ndarray] = {}


def _draws(n_days: int) -> np.ndarray:
    if n_days not in _DRAWS_CACHE:
        _DRAWS_CACHE[n_days] = day_draw_counts(n_days, DEFAULT_SEED, DEFAULT_DRAWS)
    return _DRAWS_CACHE[n_days]


def _block(g: pl.DataFrame, n_col: str, open_col: str, model_b: str, model_l: str,
           base_b: str, base_l: str, reason: str | None) -> dict[str, Any]:
    n_days = g.height
    n_pairs = int(g[n_col].sum()) if n_days else 0
    n_open = int(g[open_col].sum()) if n_days else 0
    enough = _enough(n_pairs, n_open)
    out: dict[str, Any] = {
        "n_days": n_days, "n_pairs": n_pairs, "n_open": n_open, "n_closed": n_pairs - n_open,
        "enough_data": enough, "model_brier": None, "brier": None, "model_log_loss": None,
        "log_loss": None, "rel_brier": None, "ci_low": None, "ci_high": None,
        "rel_log_loss": None, "verdict": None, "reason": reason if n_days == 0 else None,
    }
    if n_days == 0:
        return out
    mb, bb = float(g[model_b].sum()), float(g[base_b].sum())
    ml, bl = float(g[model_l].sum()), float(g[base_l].sum())
    out.update(model_brier=_mean(mb, n_pairs), brier=_mean(bb, n_pairs),
               model_log_loss=_mean(ml, n_pairs), log_loss=_mean(bl, n_pairs),
               rel_log_loss=(ml / bl - 1.0) if bl > 0 else None)
    point, lo, hi = relative_change_interval(
        g[model_b].to_numpy().astype(np.float64), g[base_b].to_numpy().astype(np.float64),
        _draws(n_days), INTERVAL,
    )
    out.update(rel_brier=point, ci_low=lo, ci_high=hi)
    if not enough:
        out["verdict"] = NOT_ENOUGH
    elif n_days == 1:
        out["verdict"] = ONE_DAY
    elif not math.isnan(hi) and hi < 0:
        out["verdict"] = BETTER
    elif not math.isnan(lo) and lo > 0:
        out["verdict"] = WORSE
    else:
        out["verdict"] = NO_CLEAR
    return out


def _first_reason(g: pl.DataFrame, col: str) -> str | None:
    values = [v for v in g[col].to_list() if v]
    return values[-1] if values else None


def summarize(history: pl.DataFrame, days: int) -> dict[str, Any]:
    """One summary window: the `days` days ending at the newest day in the
    history, pooled per model version, band and horizon (D10, D11)."""
    if history.height == 0:
        return {"days": days, "first_day": None, "last_day": None, "n_days_with_rows": 0,
                "warnings": [], "rows": []}
    last_day = history["day"].max()
    first_day = last_day - timedelta(days=days - 1)
    win = sort_history(history.filter(
        (pl.col("day") >= first_day) & (pl.col("day") <= last_day)))
    n_days = win["day"].n_unique()
    warnings = []
    if n_days < MIN_DAYS:
        warnings.append(
            f"{n_days} UTC days with scores (fewer than {MIN_DAYS}). The intervals are unreliable."
        )
    keys = (
        win.select(*MODEL_KEY, "band", "horizon_s").unique(maintain_order=True).rows()
    )
    rows: list[dict[str, Any]] = []
    for mid, mver, trained, band, h in keys:
        g = win.filter(
            (pl.col("model_id") == mid) & (pl.col("model_version") == mver)
            & (pl.col("trained_through") == trained) & (pl.col("band") == band)
            & (pl.col("horizon_s") == h)
        ).sort("day")
        n_pairs = int(g["n_pairs"].sum())
        n_open = int(g["n_open"].sum())
        n_slots = int(g["n_slots"].sum())
        n_null = int(g["n_null_slots"].sum())
        clim = g.filter(pl.col("clim_brier_sum").is_not_null())
        p533 = g.filter(pl.col("p533_n_pairs").is_not_null())
        rows.append({
            "model_id": mid, "model_version": mver, "trained_through": trained,
            "band": band, "horizon_s": int(h),
            "n_days": g.height, "n_pairs": n_pairs, "n_open": n_open,
            "n_closed": n_pairs - n_open, "open_rate": _mean(n_open, n_pairs),
            "coverage": (1.0 - n_null / n_slots) if n_slots else None,
            "n_slots": n_slots, "n_null_slots": n_null,
            "enough_data": _enough(n_pairs, n_open),
            "brier": _mean(float(g["brier_sum"].sum()), n_pairs),
            "log_loss": _mean(float(g["log_loss_sum"].sum()), n_pairs),
            "climatology": _block(clim, "n_pairs", "n_open", "brier_sum", "log_loss_sum",
                                  "clim_brier_sum", "clim_log_loss_sum",
                                  _first_reason(g, "clim_reason")),
            "p533": _block(p533, "p533_n_pairs", "p533_n_open", "p533_model_brier_sum",
                           "p533_model_log_loss_sum", "p533_brier_sum", "p533_log_loss_sum",
                           _first_reason(g, "p533_reason")),
        })
    return {"days": days, "first_day": first_day.isoformat(), "last_day": last_day.isoformat(),
            "n_days_with_rows": n_days, "warnings": warnings, "rows": rows}


def summary_document(history: pl.DataFrame) -> dict[str, Any]:
    """The summary.json document. Carries no clock time, so the same history
    always gives the same bytes."""
    last = history["day"].max() if history.height else None
    return _json_safe({
        "schema": SUMMARY_SCHEMA,
        "history": HISTORY_NAME,
        "last_day": last.isoformat() if last else None,
        "population": POPULATION,
        "weights": WEIGHTS,
        "log_loss_clip": list(LOG_LOSS_CLIP),
        "thin_rule": {"min_pairs": DEFAULT_RULE.min_pairs, "min_open": DEFAULT_RULE.min_open,
                      "min_closed": DEFAULT_RULE.min_closed},
        "mark": {"measure": "brier", "interval": INTERVAL, "unit": "utc_day",
                 "seed": DEFAULT_SEED, "n_draws": DEFAULT_DRAWS},
        "windows": {f"{d}d": summarize(history, d) for d in WINDOWS},
    })


def _fmt_h(h: int) -> str:
    return f"{h / 3600:g}h"


def _fmt_score(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


def _fmt_pct(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.1f}%"


def _fmt_mark(block: dict[str, Any]) -> str:
    verdict = block["verdict"]
    if verdict in (BETTER, WORSE, NO_CLEAR):
        def pct(v: float | None) -> str:
            return "?" if v is None else f"{100 * v:+.1f}%"
        return (f"{verdict}, {pct(block['rel_brier'])} [{pct(block['ci_low'])}, "
                f"{pct(block['ci_high'])}]")
    if verdict == ONE_DAY:
        rel = block["rel_brier"]
        return ONE_DAY if rel is None else f"{ONE_DAY}, {100 * rel:+.1f}%"
    return verdict or "-"


def _model_title(key: tuple[str, str, str]) -> str:
    return f"{key[0]} {key[1]}, trained through {key[2]}"


def render_markdown(document: dict[str, Any]) -> str:
    """summary.md from the summary.json document."""
    lo, hi = document["log_loss_clip"]
    rule = document["thin_rule"]
    lines = [
        "# Propagation scoreboard",
        "",
        f"History: {document['history']}, newest day {document['last_day'] or '-'}.",
        "",
        document["population"],
        "",
        document["weights"],
        "",
        f"Log loss is clipped to [{lo:g}, {hi:g}], the range cqdx's comparison protocol uses. "
        "headline_table.csv keeps its own log loss.",
        "",
        "A mark compares the model's Brier score with a baseline's on the same pairs. It is "
        "\"better\" or \"worse\" when the 95% interval of the relative change, from resampling "
        "whole UTC days, lies below or above zero, and \"no clear difference\" otherwise. "
        f"A row with fewer than {rule['min_pairs']:,} pairs, {rule['min_open']:,} open or "
        f"{rule['min_closed']:,} closed shows \"{NOT_ENOUGH}\" and no mark.",
    ]
    for name in (f"{d}d" for d in WINDOWS):
        win = document["windows"][name]
        lines += ["", f"## Last {win['days']} days: {win['first_day'] or '-'} to "
                      f"{win['last_day'] or '-'}"]
        for w in win["warnings"]:
            lines += ["", f"Warning: {w}"]
        if not win["rows"]:
            lines += ["", "No scored rows."]
            continue
        groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for r in win["rows"]:
            groups.setdefault((r["model_id"], r["model_version"], r["trained_through"]),
                              []).append(r)
        for key in sorted(groups):
            rows = groups[key]
            lines += ["", f"### {_model_title(key)}"]
            lines += _clim_table(rows)
            lines += _p533_table(rows)
    return "\n".join(lines) + "\n"


def _empty_line(name: str, rows: list[dict[str, Any]], block: str) -> list[str] | None:
    if all(r[block]["n_days"] == 0 for r in rows):
        reasons = sorted({r[block]["reason"] for r in rows if r[block]["reason"]})
        return ["", f"{name}: empty ({'; '.join(reasons) or 'no rows'})."]
    return None


def _clim_table(rows: list[dict[str, Any]]) -> list[str]:
    empty = _empty_line("Climatology", rows, "climatology")
    out = ["", "Model and climatology, same pairs:", "",
           "| band | horizon | days | pairs | open | closed | open rate | coverage | Brier model "
           "| Brier climatology | log loss model | log loss climatology | vs climatology |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        c = r["climatology"]
        # Counts, open rate and the thin rule come from the days that were
        # compared; with no climatology day, from the model's own days.
        shown = c if c["n_days"] else r
        thin = not shown["enough_data"]
        rate = _mean(shown["n_open"], shown["n_pairs"])
        open_rate = "-" if rate is None else f"{rate:.2f}"
        if thin:
            scores = ["-"] * 4
            mark = NOT_ENOUGH
        elif c["n_days"] == 0:
            scores = [_fmt_score(r["brier"]), "-", _fmt_score(r["log_loss"]), "-"]
            mark = "-"
        else:
            scores = [_fmt_score(c["model_brier"]), _fmt_score(c["brier"]),
                      _fmt_score(c["model_log_loss"]), _fmt_score(c["log_loss"])]
            mark = _fmt_mark(c)
        out.append(
            f"| {r['band']} | {_fmt_h(r['horizon_s'])} | {shown['n_days']} | "
            f"{shown['n_pairs']:,} | {shown['n_open']:,} | {shown['n_closed']:,} | {open_rate} | "
            f"{_fmt_pct(r['coverage'])} | " + " | ".join(scores) + f" | {mark} |"
        )
    if empty:
        out += empty
    return out


def _p533_table(rows: list[dict[str, Any]]) -> list[str]:
    empty = _empty_line("P.533", rows, "p533")
    if empty:
        return empty
    out = ["", "Model and P.533, pairs where P.533 gave a value:", "",
           "| band | horizon | days | pairs | open | closed | Brier model | Brier P.533 "
           "| log loss model | log loss P.533 | vs P.533 |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        b = r["p533"]
        if b["n_days"] == 0:
            scores, mark = ["-"] * 4, f"empty ({b['reason'] or '-'})"
        elif not b["enough_data"]:
            scores, mark = ["-"] * 4, NOT_ENOUGH
        else:
            scores = [_fmt_score(b["model_brier"]), _fmt_score(b["brier"]),
                      _fmt_score(b["model_log_loss"]), _fmt_score(b["log_loss"])]
            mark = _fmt_mark(b)
        out.append(
            f"| {r['band']} | {_fmt_h(r['horizon_s'])} | {b['n_days']} | {b['n_pairs']:,} | "
            f"{b['n_open']:,} | {b['n_closed']:,} | " + " | ".join(scores) + f" | {mark} |"
        )
    return out


def write_summaries(out_dir: Path | str, history: pl.DataFrame) -> dict[str, Any]:
    out_dir = Path(out_dir)
    document = summary_document(history)
    _atomic_write(out_dir / SUMMARY_JSON,
                  json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n")
    _atomic_write(out_dir / SUMMARY_MD, render_markdown(document))
    return document


# ---------------------------------------------------------------------------
# Command
# ---------------------------------------------------------------------------


def _day_arg(value: str) -> date:
    try:
        if len(value) != 10:
            raise ValueError
        return date.fromisoformat(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"--day needs YYYY-MM-DD: {value!r}") from None


def _parser() -> _Parser:
    p = _Parser(prog=PROG, description="Score one UTC day of stored surfaces (PRO-31).")
    p.add_argument("--surfaces-dir", required=True, type=Path)
    p.add_argument("--spots-dir", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--day", required=True, type=_day_arg)
    p.add_argument("--climatology-days", type=int, default=DEFAULT_CLIMATOLOGY_DAYS)
    p.add_argument("--no-p533", action="store_true")
    p.add_argument("--p533-workers", type=int, default=None)
    p.add_argument("--allow-less-data", action="store_true")
    return p


def _fmt_time(t: datetime | None) -> str:
    return "-" if t is None else t.strftime(_TIME_FORMAT)


def _report_lines(rows: pl.DataFrame) -> list[str]:
    lines: list[str] = []
    if rows.height == 0:
        return lines
    for key in rows.select(*MODEL_KEY).unique(maintain_order=True).rows():
        g = rows.filter((pl.col("model_id") == key[0]) & (pl.col("model_version") == key[1])
                        & (pl.col("trained_through") == key[2]))
        lines.append(f"  {_model_title(key)}")
        lines.append("    band  horizon  windows  coverage    pairs  open rate  Brier   "
                     "climatology  P.533 pairs  P.533")
        for r in g.iter_rows(named=True):
            open_rate = "-" if r["open_rate"] is None else f"{r['open_rate']:.2f}"
            p533_pairs = "-" if r["p533_n_pairs"] is None else f"{r['p533_n_pairs']:,}"
            lines.append(
                f"    {r['band']:<5} {_fmt_h(r['horizon_s']):<8} {r['n_windows']:>7}  "
                f"{_fmt_pct(r['coverage']):>8} {r['n_pairs']:>8,}  {open_rate:>9}  "
                f"{_fmt_score(r['brier']):<7} {_fmt_score(r['clim_brier']):>11}  "
                f"{p533_pairs:>11}  {_fmt_score(r['p533_brier'])}"
            )
    return lines


def _failed(message: str) -> int:
    print(f"failed: {message}", file=sys.stderr)
    return EX_FAILED


def main(
    argv: Sequence[str] | None = None,
    *,
    clock: Callable[[], datetime] | None = None,
    p533_loader: Callable[..., Baseline] | None = None,
) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    now = (clock or (lambda: datetime.now(timezone.utc)))()
    day: date = args.day
    if _day_start(day) + DAY + LABEL_PAD > now:
        parser.error(
            f"--day {day.isoformat()} is not over: its labels need spots until "
            f"{_fmt_time(_day_start(day) + DAY + LABEL_PAD)}"
        )
    if args.climatology_days < 1:
        parser.error("--climatology-days must be at least 1")
    if args.p533_workers is not None and args.p533_workers < 1:
        parser.error("--p533-workers must be at least 1")
    loader = p533_loader or load_p533
    out_dir: Path = args.out_dir
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        lock_file = open(out_dir / LOCK_NAME, "a")
    except OSError as exc:
        return _failed(f"cannot use --out-dir {out_dir}: {exc}")
    with lock_file:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"busy: another scoreboard run holds {out_dir / LOCK_NAME}; "
                  "nothing was read or written")
            return EX_BUSY
        try:
            return _run(args, day, now, loader)
        except ScoreboardError as exc:
            return _failed(str(exc))
        except OSError as exc:
            return _failed(f"write error: {exc}")


def _run(args: argparse.Namespace, day: date, now: datetime,
         loader: Callable[..., Baseline]) -> int:
    out_dir: Path = args.out_dir
    try:
        slots = read_day_slots(args.surfaces_dir, day)
    except OSError as exc:
        raise ScoreboardError(f"cannot read --surfaces-dir {args.surfaces_dir}: {exc}") from exc
    lo, hi = surface_range(day)
    if slots.n_read == 0:
        extra = f" ({slots.n_invalid} invalid)" if slots.n_invalid else ""
        raise ScoreboardError(
            f"no surfaces with valid_from from {_fmt_time(lo)} to {_fmt_time(hi)} in "
            f"{args.surfaces_dir}{extra}"
        )
    # Every band, not only the slots' bands: label_counts/<day>.parquet is
    # reused by later days, which may score bands this day's surfaces lack.
    bands = list(BAND_ORDER)
    try:
        labels, n_files = label_day(args.spots_dir, day, bands)
    except ValueError as exc:
        raise ScoreboardError(str(exc)) from exc
    except OSError as exc:
        raise ScoreboardError(f"cannot read --spots-dir {args.spots_dir}: {exc}") from exc
    if n_files == 0:
        raise ScoreboardError(f"no spot files for {day.isoformat()} in {args.spots_dir}")
    history = read_history(out_dir)
    if not args.allow_less_data:
        message = less_data_message(history, day, slots.n_read, n_files)
        if message:
            raise ScoreboardError(message)
    # One climatology per issue-day lag: a +h forecast for D 00:00 has
    # valid_from D 00:00 - h, so its baseline must not learn from labels after that.
    horizons = sorted({h for s in slots.surfaces for h in s.horizons})
    by_lag: dict[int, Baseline] = {}
    clim_warnings: list[str] = []
    for lag in sorted({climatology_lag_days(h) for h in horizons} or {0}):
        by_lag[lag], warns = load_climatology(
            out_dir, args.spots_dir, day, bands, args.climatology_days, lag_days=lag)
        clim_warnings += [w for w in warns if w not in clim_warnings]
    climatology = {h: by_lag[climatology_lag_days(h)] for h in horizons}
    p533 = loader(day, out_dir / CACHE_DIR, skip=args.no_p533, workers=args.p533_workers)
    rows = score_day(slots, labels, climatology, p533, day=day,
                     scored_at=now.astimezone(timezone.utc), spot_files=n_files)
    _atomic_parquet(label_counts(labels), counts_path(out_dir, day))
    history, replaced = write_history(out_dir, rows, day, allow_less_data=True)
    write_summaries(out_dir, history)

    state = f"replaced {replaced}" if replaced else "new day"
    print(f"scored: {day.isoformat()} ({rows.height} rows; {state})")
    for h in slots.skipped_horizons:
        print(f"  warning: horizon {h} s is not a multiple of {WINDOW_S} s; not scored")
    for w in clim_warnings:
        print(f"  warning: {w}")
    print(f"  surfaces: {slots.n_read} read, {slots.n_invalid} invalid, valid_from "
          f"{_fmt_time(slots.first_valid_from)} to {_fmt_time(slots.last_valid_from)}")
    print(f"  spots: {n_files} files, {labels.height:,} labels in the day")
    for lag, clim in by_lag.items():
        hs = [h for h in horizons if climatology_lag_days(h) == lag]
        which = "" if len(by_lag) == 1 else f" for horizons {_fmt_h(hs[0])} to {_fmt_h(hs[-1])}"
        if clim.model is not None:
            print(f"  climatology{which}: {clim.fit_days} days before "
                  f"{(day - timedelta(days=lag)).isoformat()}, {clim.fit_rows:,} label rows")
        else:
            print(f"  climatology{which}: empty ({clim.reason})")
    if p533.model is not None:
        print(f"  p533: SSN {p533.ssn:g} from {p533.ssn_month}")
    else:
        print(f"  p533: empty ({p533.reason})")
    for line in _report_lines(rows):
        print(line)
    print(f"wrote {HISTORY_NAME}, {SUMMARY_JSON}, {SUMMARY_MD} in {out_dir}")
    return EX_OK


if __name__ == "__main__":
    sys.exit(main())
