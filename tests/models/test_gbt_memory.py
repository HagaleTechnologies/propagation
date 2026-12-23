"""PRO-32 AC1/AC2: batch-loaded fit peaks at no more than half the current
(frozen pre-PRO-32) in-memory method on the same Parquet files, each leg
measured in its own fresh child process."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from propagation.features.matrix import FEATURE_COLUMNS
from propagation.memory import available_memory_mib

DRIVER = Path(__file__).parent / "_mem_driver.py"


def _write_matrix(tmp_path: Path, n_rows: int, n_files: int, seed: int = 0) -> list[Path]:
    """`n_rows` synthetic matrix rows (float64 features, int8 `open` that is a
    noisy function of the first feature, unit weights, minute-spaced
    window_start) as `n_files` time-ordered Parquet files, written one file at
    a time so this process never holds the whole matrix."""
    rng = np.random.default_rng(seed)
    start = np.datetime64("2024-03-01T00:00", "us")
    per_file = n_rows // n_files
    paths, lo = [], 0
    for i in range(n_files):
        k = per_file if i < n_files - 1 else n_rows - lo
        data = {c: rng.normal(size=k) for c in FEATURE_COLUMNS}
        p = 1 / (1 + np.exp(-data[FEATURE_COLUMNS[0]]))
        data["open"] = (rng.uniform(size=k) < p).astype(np.int8)
        data["sample_weight"] = np.ones(k)
        times = start + (np.arange(lo, lo + k) * 60_000_000).astype("timedelta64[us]")
        frame = pl.DataFrame(data).with_columns(
            pl.Series("window_start", times).dt.replace_time_zone("UTC")
        )
        path = tmp_path / f"matrix-{i}.parquet"
        frame.write_parquet(path, row_group_size=100_000)
        del frame, data
        paths.append(path)
        lo += k
    return paths


def _run_leg(leg: str, paths: list[Path]) -> dict[str, str]:
    env = dict(os.environ, OMP_NUM_THREADS="2")
    proc = subprocess.run(
        [sys.executable, str(DRIVER), leg, *map(str, paths)],
        capture_output=True, text=True, env=env, check=False,
    )
    assert proc.returncode == 0, f"{leg} leg failed:\n{proc.stdout}\n{proc.stderr}"
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")][-1]
    return dict(field.split("=", 1) for field in line.split()[1:])


def _assert_ratio(tmp_path: Path, n_rows: int) -> None:
    paths = _write_matrix(tmp_path, n_rows, n_files=2)
    legacy = _run_leg("legacy", paths)
    batch = _run_leg("batch", paths)
    peak_legacy, peak_batch = float(legacy["peak_mib"]), float(batch["peak_mib"])
    ratio = peak_batch / peak_legacy
    figures = (
        f"{n_rows:,} rows: legacy in-memory fit peak {peak_legacy:,.1f} MiB "
        f"(best_iter {legacy['best_iter']}), batch Parquet fit peak {peak_batch:,.1f} MiB "
        f"(best_iter {batch['best_iter']}), ratio {ratio:.3f}"
    )
    print(figures)
    assert int(legacy["rows"]) == int(batch["rows"]) == n_rows
    assert peak_batch <= 0.5 * peak_legacy, figures


@pytest.mark.skipif(
    available_memory_mib() < 4 * 1024,
    reason="the legacy leg peaks near 2.5 GB at 1M rows; needs a 4 GiB memory limit",
)
def test_fit_memory_ratio_1m(tmp_path):
    _assert_ratio(tmp_path, 1_000_000)


@pytest.mark.slow
@pytest.mark.skipif(
    available_memory_mib() < 16 * 1024,
    reason="the legacy leg needs about 12 GB at 5M rows; needs a 16 GiB memory limit",
)
def test_fit_memory_ratio_5m_slow(tmp_path):
    _assert_ratio(tmp_path, 5_000_000)
