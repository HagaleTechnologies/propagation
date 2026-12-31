"""Live scorer (PRO-29): recent spots + space weather + a model bundle -> one
v1 prediction-surface file.

    python -m propagation.serving.score --bundle DIR --spots-dir DIR \
        --space-weather PATH|live --out PATH [--now TIME]

Exit codes: 0 scored and written; 2 written but abstained (every
`p_open_pct` null); 1 failed and nothing written; 64 usage error.

Horizon convention. Evaluation fixes the label time and shifts features
back: a row at `window_start` scored at horizon h takes space weather and
history as of `window_start - h` (`build_feature_matrix(...,
horizon_hours=h/3600)`). Live, the issue time is fixed at `valid_from` and
the target window moves forward: the scorer builds target rows at
`window_start = valid_from + h` and passes the same `horizon_hours`, so time
and solar features belong to the target window `valid_from + h`, and history
and space weather belong to the issue time `valid_from`. Features come only
from `build_feature_matrix`: a run builds the full matrix for its first
horizon and, for each later horizon, recomputes only `window_start` and the
time and solar columns with the same builders (`retarget_feature_matrix`; a
horizon off the 900 s grid is built in full). Labels come only from
`build_receiver_uptime`, `build_universe` and `build_labels`: there is
no second feature path.

Cells. A surface lists every cell on the bundle's bands that was in the
activity-gated universe in some window from `valid_from - 24 h` through the
`valid_from` window. That population differs from the evaluation population
(docs/REVIEW-FINDINGS.md R2); docs/SPEC-contract-notes.md "Live surfaces"
states the shift.

The caller passes hygiene-checked, deduped spots (`read_spot_files` dedups;
the PSK Reporter collector writes hygiene-checked files). Spot rows after
`now`, before `valid_from - 24 h 30 min` or off the bundle's bands are
dropped before any label is built. Operator notes are in docs/serving.md.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import re
import sys
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import polars as pl

from propagation.contract import SCHEMA_ID, validate
from propagation.contract.cli import EX_USAGE, _now_arg, _Parser
from propagation.data.dedup import dedup_spots
from propagation.data.schema import SPOT_SCHEMA, normalize_spot_columns
from propagation.data.spaceweather import SPACEWEATHER_SCHEMA, FeedStatus, fetch_swpc_live
from propagation.features.history import BAND_ORDER
from propagation.features.labels import build_labels
from propagation.features.matrix import FEATURE_COLUMNS, build_feature_matrix, retarget_feature_matrix
from propagation.features.spaceweather import AVAILABILITY_DELAY, F107_TOLERANCE, KP_TOLERANCE
from propagation.features.universe import build_universe
from propagation.features.uptime import build_receiver_uptime
from propagation.models.bundle import ModelBundle

PROG = "python -m propagation.serving.score"

# Freshness limit per input, in seconds (docs/serving.md "Freshness limits").
LIMITS_S: dict[str, int] = {
    "spots": 1800,
    "kp": 21600,
    "f107": 172800,
    "bz_gsm": 21600,
    "solar_wind_speed": 21600,
    "dst": 21600,
}
INPUT_ORDER: tuple[str, ...] = ("spots", "kp", "f107", "bz_gsm", "solar_wind_speed", "dst")
SPACE_WEATHER_INPUTS: tuple[str, ...] = INPUT_ORDER[1:]

WINDOW = timedelta(minutes=15)
# Horizons on this grid shift exactly under horizon_hours = h / 3600, so their
# features can reuse one base build (pinned by test_every_multiple_of_900_shifts_exactly).
_REUSE_GRID_S = 900
ACTIVE_LOOKBACK = timedelta(hours=24)
# Labels at valid_from - 24 h (same_hour_yesterday_open) need receiver uptime
# evidence from 30 minutes before that window (features/uptime.py padding).
HISTORY_LOOKBACK = timedelta(hours=24, minutes=30)
VALID_FOR = timedelta(minutes=30)
_HOUR = timedelta(hours=1)
# How long the scorer carries an input's newest value over hours its feed
# has not published yet (docs/DECISIONS/0017-live-space-weather-fill-limits.md).
# Measured like the feature tolerances: from the value's availability time
# (period end + AVAILABILITY_DELAY) to valid_from, inclusive. Kp and F10.7
# use their training tolerances; solar wind and Dst get 3 hours (owner
# decision on PRO-34, 2026-12-30) against the 1-hour training tolerance.
HOURLY_FILL_LIMIT = timedelta(hours=3)
FILL_LIMITS: dict[str, timedelta] = {
    "kp": KP_TOLERANCE,
    "f107": F107_TOLERANCE,
    "bz_gsm": HOURLY_FILL_LIMIT,
    "solar_wind_speed": HOURLY_FILL_LIMIT,
    "dst": HOURLY_FILL_LIMIT,
}
# The period each value describes, as add_spaceweather_features groups it.
_PERIODS: dict[str, tuple[str, timedelta]] = {
    "kp": ("3h", timedelta(hours=3)),
    "f107": ("1d", timedelta(days=1)),
    "bz_gsm": ("1h", _HOUR),
    "solar_wind_speed": ("1h", _HOUR),
    "dst": ("1h", _HOUR),
}

CELL_KEY = ["tx_field", "rx_field", "band"]
REFERENCE = {"cell_scheme": "maidenhead-field", "snr": "ft8eq-2500hz-100w"}
SPOT_FILE_RE = re.compile(r"^[a-z0-9_]+-(\d{4}-\d{2}-\d{2}T\d{2})\.parquet$")
REQUIRED_SPOT_COLUMNS: tuple[str, ...] = (
    "source", "ts", "band", "mode", "dx_call", "de_call", "dx_grid", "de_grid",
)
SPACE_WEATHER_FEATURES: tuple[str, ...] = tuple(
    c for c in FEATURE_COLUMNS if c.startswith(SPACE_WEATHER_INPUTS)
)
_MAX_PRINTED_PROBLEMS = 20

_LABEL_SCHEMA: dict[str, Any] = {
    "window_start": pl.Datetime("us", "UTC"),
    "tx_field": pl.Utf8,
    "rx_field": pl.Utf8,
    "band": pl.Utf8,
    "open": pl.Int8,
    "n_spots": pl.UInt32,
    "n_monitors": pl.UInt32,
    "n_tx_stations": pl.UInt32,
    "evidence_tier": pl.Utf8,
    "snr_ft8eq_p50": pl.Float64,
}


@dataclass(frozen=True)
class InputStatus:
    """Freshness of one input at the scoring time."""

    newest: datetime | None
    age_s: int | None
    limit_s: int
    status: str  # "ok", "too_old" or "missing"
    error: str | None = None  # a live feed's one-line error, when it failed

    def as_dict(self) -> dict[str, Any]:
        return {
            "newest": _fmt(self.newest) if self.newest is not None else None,
            "age_s": self.age_s,
            "limit_s": self.limit_s,
            "status": self.status,
        }


@dataclass(frozen=True)
class ScoreResult:
    document: dict[str, Any]
    probabilities: pl.DataFrame  # cell keys, confidence, one Float64 p_<h> per horizon
    abstained: bool


# --- times ---------------------------------------------------------------


def _to_utc_seconds(now: datetime) -> datetime:
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    return now.astimezone(timezone.utc).replace(microsecond=0)


def _fmt(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _floor_hour(t: datetime) -> datetime:
    return t.replace(minute=0, second=0, microsecond=0)


def issue_times(now: datetime) -> tuple[datetime, datetime, datetime]:
    """(generated_at, valid_from, valid_until): `now` cut to whole seconds,
    `now` floored to the quarter hour, and 30 minutes after that."""
    now = _to_utc_seconds(now)
    valid_from = now.replace(minute=now.minute - now.minute % 15, second=0)
    return now, valid_from, valid_from + VALID_FOR


# --- spots ---------------------------------------------------------------


def _normalize_spot_frame(df: pl.DataFrame) -> pl.DataFrame:
    """Pad to SPOT_SCHEMA and apply scripts/eval_m3.py's dtype casts."""
    df = normalize_spot_columns(df)
    ts = pl.col("ts")
    if getattr(df.schema["ts"], "time_zone", None) is None:
        ts = ts.dt.replace_time_zone("UTC")
    return df.with_columns(
        ts.cast(pl.Datetime("us", "UTC")),
        pl.col("freq_hz").cast(pl.Int64),
        pl.col("snr_db").cast(pl.Int16),
        pl.col("tx_dbm").cast(pl.Int16),
        pl.col("band").cast(pl.Utf8).str.to_lowercase(),
        pl.col("mode").cast(pl.Utf8).str.to_uppercase(),
    ).cast({k: v for k, v in SPOT_SCHEMA.items() if k not in ("ts",)})


def prepare_spots(
    spots: pl.DataFrame, valid_from: datetime, now: datetime, bands: Sequence[str]
) -> pl.DataFrame:
    """Rows with `valid_from - 24h30m <= ts <= now` on `bands`, in a fixed
    order (so the input row order never changes the output)."""
    now = _to_utc_seconds(now)
    start = valid_from - HISTORY_LOOKBACK
    return spots.filter(
        (pl.col("ts") <= now) & (pl.col("ts") >= start) & pl.col("band").is_in(list(bands))
    ).sort(["ts", "band", "dx_call", "de_call", "mode", "source"], nulls_last=True)


def read_spot_files(
    spots_dir: Path | str, start: datetime, now: datetime, bands: Sequence[str]
) -> tuple[pl.DataFrame, int]:
    """Hourly spot files `<source>-YYYY-MM-DDTHH.parquet` whose hour lies from
    the hour of `start` to the hour of `now`; other names and hours are never
    opened and a missing hour is not an error. Returns the deduped rows inside
    `[start, now]` on `bands`, and the number of files read. A file without
    the spot columns raises ValueError naming the file."""
    now = _to_utc_seconds(now)
    first, last = _floor_hour(start.astimezone(timezone.utc)), _floor_hour(now)
    chosen: list[Path] = []
    for path in sorted(Path(spots_dir).iterdir()):
        m = SPOT_FILE_RE.match(path.name)
        if m is None or not path.is_file():
            continue
        hour = datetime.strptime(m.group(1), "%Y-%m-%dT%H").replace(tzinfo=timezone.utc)
        if first <= hour <= last:
            chosen.append(path)
    frames: list[pl.DataFrame] = []
    for path in chosen:
        lazy = pl.scan_parquet(path)
        try:
            columns = lazy.collect_schema().names()
        except (OSError, pl.exceptions.PolarsError) as exc:
            raise ValueError(f"spot file {path.name}: unreadable ({exc})") from exc
        missing = [c for c in REQUIRED_SPOT_COLUMNS if c not in columns]
        if missing:
            raise ValueError(f"spot file {path.name}: missing columns {missing}")
        keep = [c for c in SPOT_SCHEMA if c in columns]
        try:
            df = _normalize_spot_frame(lazy.select(keep).collect())
        except (OSError, pl.exceptions.PolarsError) as exc:
            raise ValueError(f"spot file {path.name}: unreadable ({exc})") from exc
        frames.append(
            df.filter(
                (pl.col("ts") >= start) & (pl.col("ts") <= now) & pl.col("band").is_in(list(bands))
            )
        )
    if not frames:
        return pl.DataFrame(schema=SPOT_SCHEMA), len(chosen)
    return dedup_spots(pl.concat(frames, how="vertical_relaxed")), len(chosen)


# --- labels and cells ----------------------------------------------------


def live_labels(spots: pl.DataFrame, bands: Sequence[str]) -> pl.DataFrame:
    """Per-band labels, concatenated in `bands` order, exactly as training
    (scripts/train_bundle.py) and evaluation (scripts/eval_m3.py) build them."""
    per_band: list[pl.DataFrame] = []
    for band in bands:
        band_spots = spots.filter(pl.col("band") == band)
        if band_spots.height == 0:
            continue
        uptime = build_receiver_uptime(band_spots)
        universe = build_universe(band_spots, uptime)
        labels = build_labels(band_spots, universe)
        if labels.height:
            per_band.append(labels)
    if not per_band:
        return pl.DataFrame(schema=_LABEL_SCHEMA)
    return pl.concat(per_band, how="vertical_relaxed")


def active_cells(labels: pl.DataFrame, valid_from: datetime) -> pl.DataFrame:
    """Distinct (tx_field, rx_field, band) with a label row in a window from
    `valid_from - 24h` through the `valid_from` window, sorted by BAND_ORDER,
    then tx_field, then rx_field."""
    rank = {b: i for i, b in enumerate(BAND_ORDER)}
    lo, hi = valid_from - ACTIVE_LOOKBACK, valid_from + WINDOW
    return (
        labels.filter((pl.col("window_start") >= lo) & (pl.col("window_start") < hi))
        .select(CELL_KEY)
        .unique()
        .with_columns(pl.col("band").replace_strict(rank, default=len(BAND_ORDER)).alias("_rank"))
        .sort(["_rank", "tx_field", "rx_field"])
        .drop("_rank")
    )


def live_feature_matrix(
    cells: pl.DataFrame,
    labels: pl.DataFrame,
    space_weather: pl.DataFrame,
    valid_from: datetime,
    horizon_s: int,
) -> pl.DataFrame:
    """Features for target rows (cell, window_start = valid_from + h) through
    the shared `build_feature_matrix` with `horizon_hours = h / 3600`: time and
    solar on the target window, history and space weather on `valid_from`."""
    target = cells.select(CELL_KEY).with_columns(
        pl.lit(valid_from + timedelta(seconds=horizon_s)).cast(pl.Datetime("us", "UTC")).alias("window_start")
    ).select("window_start", *CELL_KEY)
    return build_feature_matrix(target, full_history=labels, omni=space_weather, horizon_hours=horizon_s / 3600)


def live_feature_matrices(
    cells: pl.DataFrame,
    labels: pl.DataFrame,
    space_weather: pl.DataFrame,
    valid_from: datetime,
    horizons_s: Sequence[int],
) -> Iterator[tuple[int, pl.DataFrame]]:
    """(h, live_feature_matrix(..., h)) for each horizon in order, for one
    run. History and space weather are as of valid_from at every horizon, so
    the first horizon on the 900 s grid is built in full and each later one
    reuses it with window_start, time and solar recomputed on valid_from + h
    (retarget_feature_matrix). A horizon off the grid is built in full: its
    h / 3600 shift can land 1 us after valid_from, and its own build keeps
    that."""
    base: pl.DataFrame | None = None
    for h in horizons_s:
        if h % _REUSE_GRID_S:
            yield h, live_feature_matrix(cells, labels, space_weather, valid_from, h)
        elif base is None:
            base = live_feature_matrix(cells, labels, space_weather, valid_from, h)
            yield h, base
        else:
            yield h, retarget_feature_matrix(base, valid_from + timedelta(seconds=h))


# --- inputs, freshness and the space-weather fill ------------------------


def _status(newest: datetime | None, now: datetime, limit_s: int, error: str | None = None) -> InputStatus:
    if newest is None:
        return InputStatus(None, None, limit_s, "missing", error)
    age_s = math.floor((now - newest).total_seconds())
    return InputStatus(newest, age_s, limit_s, "too_old" if age_s > limit_s else "ok", error)


def _as_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def check_inputs(
    spots: pl.DataFrame,
    space_weather: pl.DataFrame,
    now: datetime,
    feeds: Mapping[str, FeedStatus] | None = None,
) -> dict[str, InputStatus]:
    """Newest value, age, limit and status for each input, in INPUT_ORDER.
    Spot and space-weather rows after `now` are not counted."""
    now = _to_utc_seconds(now)
    out: dict[str, InputStatus] = {}
    spot_ts = spots.filter(pl.col("ts") <= now)["ts"]
    out["spots"] = _status(_as_datetime(spot_ts.max()) if spot_ts.len() else None, now, LIMITS_S["spots"])
    sw = space_weather.filter(pl.col("time") <= now)
    for name in SPACE_WEATHER_INPUTS:
        stamps = sw.filter(pl.col(name).is_not_null())["time"]
        newest = _as_datetime(stamps.max()) if stamps.len() else None
        feed = (feeds or {}).get(name)
        error = feed.error if feed is not None and not feed.ok else None
        out[name] = _status(newest, now, LIMITS_S[name], error)
    return out


def abstains_on(statuses: Mapping[str, InputStatus]) -> list[str]:
    """Inputs that force abstention: spots too old or missing; a space-weather
    input too old. A missing space-weather input only nulls its features."""
    out = []
    for name in INPUT_ORDER:
        st = statuses[name].status
        if st == "too_old" or (name == "spots" and st == "missing"):
            out.append(name)
    return out


def fill_space_weather(
    space_weather: pl.DataFrame,
    valid_from: datetime,
    now: datetime,
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Fill the hours a late feed has not published yet, within FILL_LIMITS.

    A late feed's unpublished hours are null rows, and the feature code reads
    a period with only null rows as null, which hides older values. For each
    input this finds the newest value whose period is available at
    `valid_from` (period end + AVAILABILITY_DELAY at or before it) and writes
    it into the later rows whose periods are also available at `valid_from`.
    It does so only while that value became available no more than the
    input's fill limit before `valid_from` (3 h for Bz, solar wind speed and
    Dst; 4 h for Kp; 48 h for F10.7, inclusive). Past the limit nothing is
    written and the input's features stay null. Interior gaps before the
    newest value and periods not yet available at `valid_from` are left as
    they are, so no value reaches a feature before it was available.

    Rows stamped after `now` are dropped. A frame that ends before the newest
    hour available at `valid_from` (a short Parquet file) gets null rows
    appended through that hour, so file and live frames follow one rule.
    Returns the frame and, per input, the number of hours written: 0 when
    the feeds are current."""
    now = _to_utc_seconds(now)
    frame = space_weather.filter(pl.col("time") <= now).sort("time")
    filled: dict[str, int] = {name: 0 for name in SPACE_WEATHER_INPUTS}
    if frame.height == 0:
        return frame, filled
    newest_available = _floor_hour(valid_from - _HOUR - AVAILABILITY_DELAY)
    last = _as_datetime(frame["time"].max())
    if last is not None and last < newest_available:
        hours = []
        t = last + _HOUR
        while t <= newest_available:
            hours.append(t)
            t += _HOUR
        pad = pl.DataFrame({"time": hours}, schema={"time": SPACEWEATHER_SCHEMA["time"]}).with_columns(
            [pl.lit(None, dtype=SPACEWEATHER_SCHEMA[c]).alias(c) for c in SPACE_WEATHER_INPUTS]
        )
        frame = pl.concat([frame, pad.select(frame.columns)], how="vertical_relaxed")
    for name in SPACE_WEATHER_INPUTS:
        every, length = _PERIODS[name]
        available_at = pl.col("time").dt.truncate(every) + length + AVAILABILITY_DELAY
        readable = available_at <= valid_from
        source = frame.filter(readable & pl.col(name).is_not_null())
        if source.height == 0:
            continue
        newest = source.tail(1).select("time", name, available_at.alias("_available_at"))
        stamp = _as_datetime(newest["time"].item())
        value = newest[name].item()
        stamp_available = _as_datetime(newest["_available_at"].item())
        if stamp is None or stamp_available is None or valid_from - stamp_available > FILL_LIMITS[name]:
            continue
        target = readable & (pl.col("time") > stamp)
        filled[name] = frame.filter(target).height
        frame = frame.with_columns(
            pl.when(target).then(pl.lit(value, dtype=SPACEWEATHER_SCHEMA[name])).otherwise(pl.col(name)).alias(name)
        )
    return frame, filled


# --- the document --------------------------------------------------------


def to_pct(probabilities: pl.Series) -> pl.Series:
    """floor(100 p + 0.5), clamped to 0..100; null stays null."""
    return (
        (probabilities.cast(pl.Float64) * 100 + 0.5).floor().clip(0, 100).cast(pl.Int64)
    )


def _inputs_block(
    statuses: Mapping[str, InputStatus],
    filled: Mapping[str, int],
    abstained_on: list[str],
    n_files: int,
    n_rows: int,
    null_features: list[str] | None,
) -> dict[str, Any]:
    block: dict[str, Any] = {"abstained": bool(abstained_on), "abstained_on": list(abstained_on)}
    spots = statuses["spots"].as_dict()
    spots.update({"files": n_files, "rows": n_rows})
    block["spots"] = spots
    for name in SPACE_WEATHER_INPUTS:
        entry = statuses[name].as_dict()
        entry["filled_hours"] = filled.get(name, 0)
        if statuses[name].error is not None:
            entry["error"] = statuses[name].error
        block[name] = entry
    block["null_features"] = null_features
    return block


def _read_space_weather_frame(space_weather: pl.DataFrame) -> pl.DataFrame:
    missing = [c for c in SPACEWEATHER_SCHEMA if c not in space_weather.columns]
    if missing:
        raise ValueError(f"missing columns {missing}")
    time = pl.col("time")
    if getattr(space_weather.schema["time"], "time_zone", None) is None:
        time = time.dt.replace_time_zone("UTC")
    return space_weather.with_columns(time.cast(SPACEWEATHER_SCHEMA["time"])).select(
        [pl.col(c).cast(t) for c, t in SPACEWEATHER_SCHEMA.items()]
    )


def score(
    bundle: ModelBundle,
    spots: pl.DataFrame,
    space_weather: pl.DataFrame,
    now: datetime,
    *,
    feeds: Mapping[str, FeedStatus] | None = None,
    spot_files: int = 0,
) -> ScoreResult:
    """Score every active cell at every bundle horizon and build the v1
    document (with the additive `inputs` block). Abstains (every
    `p_open_pct` null) when an input fails its freshness rule."""
    generated_at, valid_from, valid_until = issue_times(now)
    bands = list(bundle.bands)
    spots = prepare_spots(spots, valid_from, generated_at, bands)
    space_weather = _read_space_weather_frame(space_weather)
    statuses = check_inputs(spots, space_weather, generated_at, feeds)
    abstained_on = abstains_on(statuses)
    labels = live_labels(spots, bands)
    cells = bundle.assign_confidence(active_cells(labels, valid_from))
    space_weather_filled, filled = fill_space_weather(space_weather, valid_from, generated_at)

    horizons = bundle.horizons_s
    probabilities = cells
    null_features: list[str] | None = None
    if not abstained_on and cells.height:
        all_null: set[str] | None = None
        for h, matrix in live_feature_matrices(cells, labels, space_weather_filled, valid_from, horizons):
            nulls = {c for c in SPACE_WEATHER_FEATURES if matrix[c].null_count() == matrix.height}
            all_null = nulls if all_null is None else all_null & nulls
            predicted = bundle.predict(matrix, h).select(*CELL_KEY, pl.col("p_open").alias(f"p_{h}"))
            probabilities = probabilities.join(predicted, on=CELL_KEY, how="left", maintain_order="left")
        null_features = [c for c in SPACE_WEATHER_FEATURES if c in (all_null or set())]
    else:
        probabilities = probabilities.with_columns(
            [pl.lit(None, dtype=pl.Float64).alias(f"p_{h}") for h in horizons]
        )

    pct = [to_pct(probabilities[f"p_{h}"]).to_list() for h in horizons]
    p_open_pct = [list(row) for row in zip(*pct, strict=True)] if pct and cells.height else []
    document: dict[str, Any] = {
        "schema": SCHEMA_ID,
        "generated_at": _fmt(generated_at),
        "valid_from": _fmt(valid_from),
        "valid_until": _fmt(valid_until),
        "model": dict(bundle.model_ref),
        "reference": dict(REFERENCE),
        "horizons_s": list(horizons),
        "n_cells": cells.height,
        "columns": {
            "tx_field": probabilities["tx_field"].to_list(),
            "rx_field": probabilities["rx_field"].to_list(),
            "band": probabilities["band"].to_list(),
            "p_open_pct": p_open_pct,
            "confidence": [int(c) for c in probabilities["confidence"].to_list()],
        },
        "inputs": _inputs_block(statuses, filled, abstained_on, spot_files, spots.height, null_features),
    }
    return ScoreResult(document=document, probabilities=probabilities, abstained=bool(abstained_on))


# --- files and the command -----------------------------------------------


def read_space_weather(path: Path | str) -> pl.DataFrame:
    """An OMNI2-shaped Parquet frame (SPACEWEATHER_SCHEMA); a naive `time` is
    UTC. A frame with a null or repeated `time` stamp raises ValueError."""
    frame = _read_space_weather_frame(pl.read_parquet(path))
    if frame["time"].null_count():
        raise ValueError("null time stamps")
    repeated = frame["time"].filter(frame["time"].is_duplicated()).unique().sort()
    if repeated.len():
        raise ValueError(f"repeated time stamps, first {_fmt(repeated[0])}")
    return frame


def write_surface(document: dict[str, Any], path: Path | str) -> None:
    """Compact JSON (gzip when the name ends .gz), written to a temporary file
    beside `path` and renamed into place."""
    path = Path(path)
    data = json.dumps(document, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if path.name.endswith(".gz"):
        data = gzip.compress(data, mtime=0)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        # mkstemp creates the file 0600; give it the mode a plain open() would.
        umask = os.umask(0)
        os.umask(umask)
        os.fchmod(fd, 0o666 & ~umask)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def _hms(seconds: int | None) -> str:
    if seconds is None:
        return "-"
    sign = "-" if seconds < 0 else ""
    s = abs(seconds)
    return f"{sign}{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def _summary_lines(path: str, result: ScoreResult) -> list[str]:
    doc = result.document
    inputs = doc["inputs"]
    model = doc["model"]
    lines = [
        f"{'abstained' if result.abstained else 'scored'}: {path}",
        f"  model {model['id']} version {model['version']}, trained through {model['trained_through']}",
        f"  valid {doc['valid_from']} to {doc['valid_until']}, generated {doc['generated_at']}",
        f"  {doc['n_cells']} cells x {len(doc['horizons_s'])} horizons "
        f"(horizons_s {', '.join(str(h) for h in doc['horizons_s'])})",
        f"  {'input':<16} {'status':<8} {'newest':<20}{'age':>11}{'limit':>10}",
    ]
    for name in INPUT_ORDER:
        entry = inputs[name]
        if name == "spots":
            extra = f"{entry['files']} files, {entry['rows']:,} rows"
        else:
            parts = []
            if entry["filled_hours"]:
                parts.append(f"filled {entry['filled_hours']} h")
            if "error" in entry:
                parts.append(f"error: {entry['error']}")
            extra = "; ".join(parts)
        row = (
            f"  {name:<16} {entry['status']:<8} {entry['newest'] or '-':<20}"
            f"{_hms(entry['age_s']):>11}{_hms(entry['limit_s']):>10}"
        )
        lines.append(f"{row}  {extra}" if extra else row)
    if inputs["null_features"]:
        lines.append(f"  null features: {', '.join(inputs['null_features'])}")
    if result.abstained:
        lines.append(f"  every p_open_pct is null: abstained on {', '.join(inputs['abstained_on'])}")
    return lines


def _build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog=PROG, description="Score recent spots into one v1 prediction-surface file.")
    parser.add_argument("--bundle", required=True, help="model bundle directory")
    parser.add_argument("--spots-dir", required=True, help="directory of hourly <source>-YYYY-MM-DDTHH.parquet files")
    parser.add_argument("--space-weather", required=True,
                        help="OMNI2-shaped Parquet frame, or 'live' for NOAA SWPC's feeds")
    parser.add_argument("--out", required=True, help="the surface file; a name ending .gz is gzipped")
    parser.add_argument("--now", type=_now_arg, default=None,
                        help="RFC 3339 time with an offset, or 'now' (default: the system clock)")
    return parser


class ScoreInputError(Exception):
    """An input could not be read; the message is the `failed:` text `main`
    prints (it may name a local path)."""


def _fail(message: str) -> int:
    print(f"failed: {message}", file=sys.stderr)
    return 1


def run_score(
    bundle_dir: Path | str, spots_dir: Path | str, space_weather: Path | str, now: datetime
) -> ScoreResult:
    """Load the bundle, read space weather (a Parquet path, or "live" for
    SWPC's feeds) and the spot files, and score at `now`. A missing or broken
    input raises ScoreInputError with the message `main` prints after
    `failed: `. The document is not validated here."""
    now = _to_utc_seconds(now)
    _, valid_from, _ = issue_times(now)

    try:
        bundle = ModelBundle.load(bundle_dir)
    except (ValueError, OSError) as exc:
        raise ScoreInputError(f"bundle {bundle_dir}: {exc}") from exc

    feeds: Mapping[str, FeedStatus] | None = None
    if str(space_weather) == "live":
        live = fetch_swpc_live(now)
        frame, feeds = live.frame, live.feeds
    else:
        try:
            frame = read_space_weather(space_weather)
        except (ValueError, OSError, pl.exceptions.PolarsError) as exc:
            raise ScoreInputError(f"space weather {space_weather}: {exc}") from exc

    try:
        spots, n_files = read_spot_files(spots_dir, valid_from - HISTORY_LOOKBACK, now, bundle.bands)
    except ValueError as exc:
        raise ScoreInputError(str(exc)) from exc
    except OSError as exc:
        raise ScoreInputError(f"spot directory {spots_dir}: {exc}") from exc

    return score(bundle, spots, frame, now, feeds=feeds, spot_files=n_files)


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    now = _to_utc_seconds(args.now or datetime.now(timezone.utc))

    try:
        result = run_score(args.bundle, args.spots_dir, args.space_weather, now)
    except ScoreInputError as exc:
        return _fail(str(exc))

    problems = validate(result.document, now)
    if problems:
        print(f"failed: the surface breaks the contract ({len(problems)} problems)", file=sys.stderr)
        for p in problems[:_MAX_PRINTED_PROBLEMS]:
            print(f"  {p}", file=sys.stderr)
        return 1

    try:
        write_surface(result.document, args.out)
    except OSError as exc:
        return _fail(f"writing {args.out}: {exc}")

    for line in _summary_lines(args.out, result):
        print(line)
    return 2 if result.abstained else 0


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = [
    "EX_USAGE",
    "FILL_LIMITS",
    "HOURLY_FILL_LIMIT",
    "INPUT_ORDER",
    "LIMITS_S",
    "InputStatus",
    "ScoreInputError",
    "ScoreResult",
    "abstains_on",
    "active_cells",
    "check_inputs",
    "fill_space_weather",
    "issue_times",
    "live_feature_matrix",
    "live_feature_matrices",
    "live_labels",
    "main",
    "prepare_spots",
    "read_space_weather",
    "read_spot_files",
    "run_score",
    "score",
    "to_pct",
    "write_surface",
]
