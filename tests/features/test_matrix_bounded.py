"""PRO-36 AC1-AC3: the bounded matrix build equals the current (unchunked)
build, and peaks at no more than half its memory. Each memory leg runs in its
own fresh child process through scripts/measure_step_memory.py, the PRO-32
harness, on the same precreated labels."""
import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from propagation.features.matrix import build_feature_matrix
from propagation.memory import available_memory_mib

SCRIPT = Path(__file__).resolve().parent.parent.parent / "scripts" / "measure_step_memory.py"
_START = dt.datetime(2024, 3, 1, tzinfo=dt.UTC)
_KEY = ["window_start", "tx_field", "rx_field", "band"]
_BAND_WIDE_SNR = ["band_wide_snr_1h", "band_wide_snr_3h", "band_wide_snr_24h"]


def _labels(n_rows: int, seed: int = 36) -> pl.DataFrame:
    """A deterministic label frame of exactly `n_rows`: 2,000 random field
    paths on five bands over 32 days of 15-minute window_start values, ~30%
    null SNR, plus re-drawn copies of 1% of the rows so some
    (window_start, tx_field, rx_field, band) keys repeat.

    SNR sits on the 0.5 dB grid real labels have (`snr_ft8eq` is integer dB
    plus integer offsets, and `snr_ft8eq_p50` is its median). Off that grid
    (e.g. 0.1 dB steps) the current build is not bit-reproducible against
    itself: polars' rolling float sums then differ in the last bits run to run."""
    rng = np.random.default_rng(seed)
    letters = np.array(list("ABCDEFGHIJKLMNOPQR"))
    tx_paths = letters[rng.integers(0, 18, 2000)] + letters[rng.integers(0, 18, 2000)]
    rx_paths = letters[rng.integers(0, 18, 2000)] + letters[rng.integers(0, 18, 2000)]
    bands = np.array(["40m", "20m", "17m", "15m", "10m"])
    n_base = n_rows + n_rows // 20
    path = rng.integers(0, 2000, n_base)
    minutes = 15 * rng.integers(0, 32 * 24 * 4, n_base)
    n_spots = rng.integers(0, 8, n_base)
    snr = np.round(rng.normal(0.0, 8.0, n_base) * 2) / 2
    base = pl.DataFrame({
        "window_start": [_START + dt.timedelta(minutes=int(m)) for m in minutes],
        "tx_field": tx_paths[path],
        "rx_field": rx_paths[path],
        "band": bands[rng.integers(0, 5, n_base)],
        "open": (n_spots > 0).astype(np.int64),
        "n_spots": n_spots.astype(np.int64),
        "snr_ft8eq_p50": np.where((n_spots > 0) & (rng.uniform(size=n_base) > 0.3), snr, np.nan),
    }, schema_overrides={"window_start": pl.Datetime("us", "UTC")}).with_columns(
        pl.col("snr_ft8eq_p50").fill_nan(None)
    )
    dups = base.sample(n=n_base // 100, seed=seed).with_columns(
        pl.col("n_spots") + 1, pl.lit(1, dtype=pl.Int64).alias("open"),
    )
    return pl.concat([base, dups]).sort("window_start", maintain_order=True).head(n_rows)


def _omni() -> pl.DataFrame:
    hours = [_START - dt.timedelta(days=3) + dt.timedelta(hours=h) for h in range(36 * 24)]
    k = len(hours)
    return pl.DataFrame({
        "time": hours,
        "kp": [float(h % 9) for h in range(k)],
        "f107": [150.0] * k,
        "bz_gsm": [float((h % 11) - 5) for h in range(k)],
        "solar_wind_speed": [400.0 + (h % 7) * 10 for h in range(k)],
        "dst": [-10.0 - (h % 5) for h in range(k)],
    }, schema_overrides={"time": pl.Datetime("us", "UTC")})


def _compare_builds(n_rows: int) -> dict:
    """Build the current and bounded matrices on `_labels(n_rows)` and
    summarise how they compare. Runs in a child process (see the test)."""
    labels = _labels(n_rows)
    span = labels["window_start"].max() - labels["window_start"].min()
    omni = _omni()
    current = build_feature_matrix(labels, full_history=labels, omni=omni, bounded=False)
    bounded = build_feature_matrix(labels, full_history=labels, omni=omni, bounded=True)
    same_shape = bounded.schema == current.schema and bounded.height == current.height
    # band_wide_snr_* roll over per-(band, window_start) SNR means, which are
    # not on the 0.5 dB grid; polars' rolling float sums over them differ in
    # the last bits between two runs of the *current* build on identical
    # input, so no build can be bit-equal there. Every other column must be.
    exact = [c for c in current.columns if c not in _BAND_WIDE_SNR]
    return {
        "labels": labels.height,
        "duplicate_keys": bool(labels.select(_KEY).is_duplicated().any()),
        "span_days": span.total_seconds() / 86400,
        "same_schema": bounded.schema == current.schema,
        "same_columns": bounded.columns == current.columns,
        "heights": [current.height, bounded.height],
        "exact_columns_equal": same_shape and bounded.select(exact).equals(current.select(exact)),
        "band_wide_nulls_equal": same_shape and all(
            bounded[c].is_null().equals(current[c].is_null()) for c in _BAND_WIDE_SNR
        ),
        "band_wide_max_abs_diff": max(
            ((bounded[c] - current[c]).abs().max() or 0.0) if same_shape else float("inf")
            for c in _BAND_WIDE_SNR
        ),
    }


def test_bounded_matrix_equals_current_200k():
    # Built in a child: on Linux a child's ru_maxrss starts at its parent's
    # high-water mark, so holding two 200k matrices in the pytest process
    # would inflate every later child-process memory test in the session.
    proc = subprocess.run(
        [sys.executable, __file__, "--compare", "200000"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, f"compare child failed:\n{proc.stdout}\n{proc.stderr}"
    summary = json.loads(proc.stdout.strip().splitlines()[-1])
    print(summary)
    assert summary["labels"] == 200_000
    assert summary["duplicate_keys"], "fixture must repeat target keys"
    assert summary["span_days"] > 20
    assert summary["same_schema"]
    assert summary["same_columns"]
    assert summary["heights"][0] == summary["heights"][1]
    assert summary["exact_columns_equal"]
    assert summary["band_wide_nulls_equal"]
    assert summary["band_wide_max_abs_diff"] <= 1e-9


def _measure(tmp_path: Path, n_spots: int, n_labels: int) -> tuple[float, float, str]:
    env = dict(os.environ, OMP_NUM_THREADS="2")
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--steps", "labels,matrix", "--matrix-impl", "current,bounded",
         "--spots", str(n_spots), "--max-label-rows", str(n_labels), "--workdir", str(tmp_path)],
        capture_output=True, text=True, env=env, check=False,
    )
    assert proc.returncode == 0, f"measurement failed:\n{proc.stdout}\n{proc.stderr}"
    records = [
        dict(field.split("=", 1) for field in ln.split()[1:])
        for ln in proc.stderr.splitlines() if ln.startswith("RESULT ")
    ]
    labels = [r for r in records if r["step"] == "labels"]
    matrix = {r["impl"]: r for r in records if r["step"] == "matrix"}
    assert int(labels[-1]["rows"]) == n_labels
    assert matrix["current"]["rows"] == matrix["bounded"]["rows"]
    return float(matrix["current"]["peak_mib"]), float(matrix["bounded"]["peak_mib"]), proc.stdout


def _assert_ratio(tmp_path: Path, n_spots: int, n_labels: int) -> None:
    peak_current, peak_bounded, table = _measure(tmp_path, n_spots, n_labels)
    ratio = peak_bounded / peak_current
    figures = (
        f"{n_labels:,} labels: current matrix build peak {peak_current:,.1f} MiB, "
        f"bounded matrix build peak {peak_bounded:,.1f} MiB, ratio {ratio:.3f}"
    )
    print(figures)
    print(table)
    assert peak_bounded <= 0.5 * peak_current, figures


def test_matrix_memory_ratio_200k(tmp_path):
    _assert_ratio(tmp_path, n_spots=16_000, n_labels=200_000)


@pytest.mark.slow
def test_matrix_memory_ratio_1m(tmp_path):
    # A precondition, not a skip: on a machine below 6 GiB the opt-in run
    # fails with this message instead of being OOM-killed mid-measurement.
    available = available_memory_mib()
    assert available >= 6 * 1024, (
        f"the current leg peaks near 4.3 GiB at 1M labels; this run needs a 6 GiB memory limit, "
        f"{available:,.0f} MiB available"
    )
    _assert_ratio(tmp_path, n_spots=60_000, n_labels=1_000_000)


if __name__ == "__main__" and sys.argv[1:2] == ["--compare"]:
    print(json.dumps(_compare_builds(int(sys.argv[2]))))
