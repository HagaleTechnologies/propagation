#!/usr/bin/env python3
"""PRO-29: time the live scorer on a synthetic case and record its peak memory.

    OMP_NUM_THREADS=<CPU quota> uv run python scripts/bench_score.py --work-dir DIR

Builds hourly spot files, an OMNI2-shaped space-weather frame and a model
bundle whose boosters are production-size (one fixed-size LightGBM booster,
no early stopping, shared by every horizon: prediction cost depends on tree
count and depth, not on which features the trees split on). Then runs
`python -m propagation.serving.score` in a child process, validates the file
it wrote, and prints the environment and one record line:

    cells=<n> horizons=<k> spots=<n> trees=<n> wall_s=<x> peak_rss_mib=<y> exit=<c> problems=<n>

The generators (`synthetic_spots`, `write_hourly_spot_files`,
`synthetic_space_weather`, `pick_fields`) are also the test fixtures'
data source (tests/serving/conftest.py). Spots follow a per-cell bias plus a
diurnal term per band, so a model trained on them learns real structure.
Results are recorded in docs/serving.md "Benchmark".
"""
from __future__ import annotations

import argparse
import os
import platform
import resource
import string
import subprocess
import sys
import time
from datetime import date, datetime, timedelta, timezone
from importlib import metadata
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.isotonic import IsotonicRegression

from propagation.contract import read_document, validate
from propagation.contract.cli import _now_arg
from propagation.data.dedup import dedup_spots
from propagation.data.schema import SPOT_SCHEMA
from propagation.data.spaceweather import SPACEWEATHER_SCHEMA
from propagation.features.matrix import FEATURE_COLUMNS
from propagation.models.bundle import ModelBundle
from propagation.models.calibration import IsotonicCalibrator
from propagation.models.confidence import ConfidenceTiers
from propagation.models.gbt import _LGB_PARAMS, GBTModel
from propagation.serving.score import HISTORY_LOOKBACK, issue_times

WINDOW = timedelta(minutes=15)
_FIELD_LETTERS = string.ascii_uppercase[:18]  # Maidenhead fields run AA..RR
_BAND_FREQ_HZ = {
    "160m": 1_840_000, "80m": 3_573_000, "60m": 5_357_000, "40m": 7_074_000, "30m": 10_136_000,
    "20m": 14_074_000, "17m": 18_100_000, "15m": 21_074_000, "12m": 24_915_000, "10m": 28_074_000,
    "6m": 50_313_000,
}
_BAND_PEAK_HOUR = {"20m": 15.0, "15m": 13.0, "10m": 12.0, "40m": 2.0, "80m": 1.0}


def pick_fields(n: int, seed: int) -> list[str]:
    """`n` distinct Maidenhead fields, sorted."""
    every = [a + b for a in _FIELD_LETTERS for b in _FIELD_LETTERS]
    if not 0 < n <= len(every):
        raise ValueError(f"n must be from 1 to {len(every)}, got {n}")
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(every, size=n, replace=False).tolist())


def _stations(fields: list[str], per_field: int, prefix: str) -> tuple[list[str], list[str], list[str]]:
    calls, grids, of_field = [], [], []
    for i, field in enumerate(fields):
        for s in range(per_field):
            calls.append(f"{prefix}{i:03d}{s}")
            grids.append(f"{field}{(i * 7 + s * 3) % 10}{(i * 3 + s * 7) % 10}")
            of_field.append(field)
    return calls, grids, of_field


def synthetic_spots(
    start: datetime,
    end: datetime,
    tx_fields: list[str],
    rx_fields: list[str],
    bands: list[str],
    stations_per_field: int = 1,
    seed: int = 0,
) -> pl.DataFrame:
    """One FT8 spot per open station pair per 15-minute window from `start`
    (inclusive) to `end` (exclusive), deduped and sorted by `ts`. A pair is
    open with probability sigmoid(cell_bias + 1.5 cos(2 pi (hour - peak_band) / 24))."""
    rng = np.random.default_rng(seed)
    tx_calls, tx_grids, tx_of = _stations(tx_fields, stations_per_field, "T")
    rx_calls, rx_grids, rx_of = _stations(rx_fields, stations_per_field, "R")
    n_tx, n_rx = len(tx_calls), len(rx_calls)
    tx_idx = np.repeat(np.arange(n_tx), n_rx)
    rx_idx = np.tile(np.arange(n_rx), n_tx)
    n_windows = int((end - start) / WINDOW)
    window_s = np.arange(n_windows, dtype=np.int64) * int(WINDOW.total_seconds())
    start_us = int(start.timestamp()) * 1_000_000
    hours = ((start.hour * 3600 + start.minute * 60 + window_s) % 86400) / 3600.0
    tx_field_idx = {f: i for i, f in enumerate(tx_fields)}
    rx_field_idx = {f: i for i, f in enumerate(rx_fields)}
    tx_cell = np.array([tx_field_idx[f] for f in tx_of])[tx_idx]
    rx_cell = np.array([rx_field_idx[f] for f in rx_of])[rx_idx]

    frames = []
    for band in bands:
        bias = rng.normal(0.0, 1.5, size=(len(tx_fields), len(rx_fields)))[tx_cell, rx_cell]
        peak = _BAND_PEAK_HOUR.get(band, 12.0)
        diurnal = 1.5 * np.cos(2 * np.pi * (hours - peak) / 24.0)
        logits = bias[:, None] + diurnal[None, :]
        p = 1.0 / (1.0 + np.exp(-logits))
        is_open = rng.random(p.shape) < p
        pair, win = np.nonzero(is_open)
        n = pair.size
        offsets = rng.integers(0, int(WINDOW.total_seconds()), size=n)
        ts_us = start_us + (window_s[win] + offsets) * 1_000_000
        snr = (rng.normal(-8.0, 6.0, size=n) + 2.0 * bias[pair]).round().clip(-30, 20).astype(np.int16)
        frames.append(pl.DataFrame({
            "source": pl.Series(["pskreporter"] * n, dtype=pl.Utf8),
            "ts": pl.Series(ts_us, dtype=pl.Int64).cast(pl.Datetime("us", "UTC")),
            "band": pl.Series([band] * n, dtype=pl.Utf8),
            "mode": pl.Series(["FT8"] * n, dtype=pl.Utf8),
            "freq_hz": pl.Series([_BAND_FREQ_HZ.get(band, 14_074_000)] * n, dtype=pl.Int64),
            "dx_call": pl.Series(np.array(tx_calls, dtype=object)[tx_idx[pair]].tolist(), dtype=pl.Utf8),
            "de_call": pl.Series(np.array(rx_calls, dtype=object)[rx_idx[pair]].tolist(), dtype=pl.Utf8),
            "dx_grid": pl.Series(np.array(tx_grids, dtype=object)[tx_idx[pair]].tolist(), dtype=pl.Utf8),
            "de_grid": pl.Series(np.array(rx_grids, dtype=object)[rx_idx[pair]].tolist(), dtype=pl.Utf8),
            "snr_db": pl.Series(snr, dtype=pl.Int16),
        }))
    spots = pl.concat(frames) if frames else pl.DataFrame(schema=SPOT_SCHEMA)
    missing = [c for c in SPOT_SCHEMA if c not in spots.columns]
    spots = spots.with_columns([pl.lit(None, dtype=SPOT_SCHEMA[c]).alias(c) for c in missing])
    spots = spots.select([pl.col(c).cast(t) for c, t in SPOT_SCHEMA.items()])
    return dedup_spots(spots.sort(["ts", "band", "dx_call", "de_call"]))


def write_hourly_spot_files(spots: pl.DataFrame, out_dir: Path | str, source: str = "pskreporter") -> list[Path]:
    """One `<source>-YYYY-MM-DDTHH.parquet` file per UTC hour that has spots."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    hourly = spots.with_columns(pl.col("ts").dt.truncate("1h").alias("_hour"))
    for (hour,), part in hourly.group_by(["_hour"], maintain_order=True):
        path = out_dir / f"{source}-{hour:%Y-%m-%dT%H}.parquet"
        part.drop("_hour").write_parquet(path)
        paths.append(path)
    return sorted(paths)


def synthetic_space_weather(start: datetime, end: datetime, seed: int = 0) -> pl.DataFrame:
    """Hourly SPACEWEATHER_SCHEMA rows from `start` to `end` inclusive: Kp in
    thirds repeated over each 3-hour block, F10.7 repeated over each UTC day."""
    rng = np.random.default_rng(seed)
    first = start.replace(minute=0, second=0, microsecond=0)
    n = int((end - first) / timedelta(hours=1)) + 1
    times = [first + timedelta(hours=i) for i in range(n)]
    block = {t: (t - datetime(1970, 1, 1, tzinfo=timezone.utc)) // timedelta(hours=3) for t in times}
    kp_by_block = {b: float(rng.integers(0, 22)) / 3 for b in sorted(set(block.values()))}
    day = {t: t.date() for t in times}
    f107_by_day = {d: float(rng.uniform(110.0, 210.0)) for d in sorted(set(day.values()))}
    return pl.DataFrame(
        {
            "time": times,
            "kp": [kp_by_block[block[t]] for t in times],
            "f107": [f107_by_day[day[t]] for t in times],
            "bz_gsm": rng.normal(0.0, 3.0, size=n).round(1),
            "solar_wind_speed": rng.uniform(320.0, 620.0, size=n).round(0),
            "dst": rng.normal(-10.0, 12.0, size=n).round(0),
        },
        schema=SPACEWEATHER_SCHEMA,
    )


def fixed_size_bundle(
    dest: Path, horizons_s: list[int], bands: list[str], tx_fields: list[str], rx_fields: list[str],
    trees: int, seed: int = 0, n_rows: int = 60_000,
) -> ModelBundle:
    """A bundle with one booster of exactly `trees` trees (127 leaves, no early
    stopping) trained on random features with a learnable label, shared by
    every horizon."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_rows, len(FEATURE_COLUMNS)))
    logit = X[:, 0] - 0.5 * X[:, 1] + 0.25 * X[:, 2] * X[:, 3]
    y = (rng.random(n_rows) < 1.0 / (1.0 + np.exp(-logit))).astype(float)
    params = dict(_LGB_PARAMS)
    params["min_data_in_leaf"] = 100
    params["num_leaves"] = 127
    params["learning_rate"] = 0.02
    booster = lgb.train(params, lgb.Dataset(X, label=y, feature_name=list(FEATURE_COLUMNS)), num_boost_round=trees)
    raw = booster.predict(X[: n_rows // 4])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(raw, y[: n_rows // 4])
    calibrator = IsotonicCalibrator.from_sklearn(iso)
    iterations = booster.current_iteration()
    models = {h: GBTModel.from_parts(booster, calibrator, iterations) for h in horizons_s}
    cells = pl.DataFrame(
        [(tx, rx, b) for b in bands for tx in tx_fields for rx in rx_fields],
        schema={"tx_field": pl.Utf8, "rx_field": pl.Utf8, "band": pl.Utf8}, orient="row",
    )
    table = cells.with_columns(pl.Series("n_labels", rng.integers(0, 600, size=cells.height), dtype=pl.Int64))
    bundle = ModelBundle(
        model_id="gbt", version="bench", trained_through=date(2026, 1, 18), models=models,
        bands=bands, sources=["omni2", "pskreporter"], confidence=ConfidenceTiers(table),
    )
    bundle.save(dest)
    return bundle


def _environment() -> list[str]:
    lines = [
        f"python {platform.python_version()}, polars {metadata.version('polars')}, "
        f"lightgbm {metadata.version('lightgbm')}",
        f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', 'unset')}",
    ]
    cpu_max = Path("/sys/fs/cgroup/cpu.max")
    if cpu_max.is_file():
        lines.append(f"cpu.max {cpu_max.read_text().strip()}")
    lines.append(f"os.cpu_count {os.cpu_count()}, load average {' '.join(f'{x:.2f}' for x in os.getloadavg())}")
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="PRO-29: benchmark the live scorer on a synthetic case")
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--tx-fields", type=int, default=100)
    ap.add_argument("--rx-fields", type=int, default=100)
    ap.add_argument("--bands", default="20m,15m")
    ap.add_argument("--horizons", default="0,3600,10800,21600,43200,86400")
    ap.add_argument("--trees", type=int, default=2000)
    ap.add_argument("--now", type=_now_arg, default=_now_arg("2026-01-20T12:07:00Z"))
    ap.add_argument("--stations-per-field", type=int, default=1)
    args = ap.parse_args(argv)

    bands = [b.strip() for b in args.bands.split(",") if b.strip()]
    horizons = sorted(int(h) for h in args.horizons.split(","))
    now = args.now
    _, valid_from, _ = issue_times(now)
    work = args.work_dir
    work.mkdir(parents=True, exist_ok=True)
    tx_fields = pick_fields(args.tx_fields, seed=1)
    rx_fields = pick_fields(args.rx_fields, seed=2)

    t0 = time.perf_counter()
    start = (valid_from - HISTORY_LOOKBACK - timedelta(hours=1)).replace(minute=0)
    spots = synthetic_spots(start, now, tx_fields, rx_fields, bands, args.stations_per_field, seed=3)
    spots = spots.filter(pl.col("ts") <= now)
    spots_dir = work / "spots"
    write_hourly_spot_files(spots, spots_dir)
    sw_path = work / "space_weather.parquet"
    synthetic_space_weather(start - timedelta(days=30), valid_from.replace(minute=0), seed=4).write_parquet(sw_path)
    bundle_dir = work / "bundle"
    if bundle_dir.exists():
        raise SystemExit(f"{bundle_dir} already exists; pass an empty --work-dir")
    fixed_size_bundle(bundle_dir, horizons, bands, tx_fields, rx_fields, args.trees)
    print(f"inputs built in {time.perf_counter() - t0:.1f} s: {spots.height:,} spots")
    for line in _environment():
        print(line)

    out = work / "surface.json"
    cmd = [
        sys.executable, "-m", "propagation.serving.score", "--bundle", str(bundle_dir),
        "--spots-dir", str(spots_dir), "--space-weather", str(sw_path), "--out", str(out),
        "--now", now.strftime("%Y-%m-%dT%H:%M:%SZ"),
    ]
    t1 = time.perf_counter()
    child = subprocess.run(cmd, capture_output=True, text=True, check=False)
    wall = time.perf_counter() - t1
    peak_kib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    sys.stdout.write(child.stdout)
    sys.stderr.write(child.stderr)

    n_cells, n_problems = 0, -1
    if out.is_file():
        document = read_document(out)
        problems = validate(document, now)
        n_problems = len(problems)
        if isinstance(document, dict):
            n_cells = int(document.get("n_cells", 0))
    print(
        f"cells={n_cells} horizons={len(horizons)} spots={spots.height} trees={args.trees} "
        f"wall_s={wall:.1f} peak_rss_mib={peak_kib / 1024:.0f} exit={child.returncode} problems={n_problems}"
    )
    return 0 if child.returncode in (0, 2) and n_problems == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
