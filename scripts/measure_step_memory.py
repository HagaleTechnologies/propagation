"""Peak memory of each training-pipeline step, each in a fresh child process (PRO-32).

ADR 0007's RBN retrains died at 17.7 and 20.3 GB without separating the
steps. This script runs label build, `build_feature_matrix`, the frozen
pre-PRO-32 in-memory fit, the batch-loading Parquet fit and P.533 scoring on
fixed-seed synthetic data, one child process per step (peak RSS never goes
down, so steps sharing a process would hide each other), and prints a
markdown table.

    OMP_NUM_THREADS=2 uv run python scripts/measure_step_memory.py
    uv run python scripts/measure_step_memory.py --spots 20000 --steps labels,matrix

Children get OMP_NUM_THREADS=2 unless the caller set it: LightGBM otherwise
spawns one OpenMP thread per visible core, regardless of a cgroup CPU quota.
Intermediate files go to `--workdir` (default: a fresh system temp dir).
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

STEPS = ["labels", "matrix", "fit-legacy", "fit-batch", "p533"]
TABLE_HEADER = "| step | rows | peak_mib | mib_per_1k_rows | wall_s |"
_MONTH_START = dt.datetime(2024, 3, 1, tzinfo=dt.UTC)
_MONTH_MINUTES = 31 * 24 * 60


# --- frozen pre-PRO-32 fit (the "current method" the memory tests compare to) ---

def fit_legacy(parquet_paths: list[str | Path]):
    """The pre-PRO-32 `GBTModel.fit` algorithm, frozen: read the whole matrix,
    sort by window_start, split the 15% time tail, copy both parts to numpy,
    train with early stopping on the tail, fit isotonic on the tail. Parameters
    come from the package so they stay in sync. Returns `(booster, best_iter)`."""
    import lightgbm as lgb
    import polars as pl
    from sklearn.isotonic import IsotonicRegression

    from propagation.features.matrix import FEATURE_COLUMNS
    from propagation.models.gbt import _CALIBRATION_TAIL_FRACTION, _LGB_PARAMS

    df = pl.concat([pl.read_parquet(p) for p in parquet_paths], how="vertical_relaxed")
    df = df.sort("window_start")
    n = df.height
    n_tail = max(1, int(n * _CALIBRATION_TAIL_FRACTION))
    fit_part, tail_part = df.head(n - n_tail), df.tail(n_tail)
    X_fit = fit_part.select(FEATURE_COLUMNS).to_numpy()
    y_fit = fit_part["open"].cast(float).to_numpy()
    w_fit = fit_part["sample_weight"].to_numpy()
    X_tail = tail_part.select(FEATURE_COLUMNS).to_numpy()
    y_tail = tail_part["open"].cast(float).to_numpy()
    w_tail = tail_part["sample_weight"].to_numpy()
    train_set = lgb.Dataset(X_fit, label=y_fit, weight=w_fit, feature_name=FEATURE_COLUMNS)
    valid_set = lgb.Dataset(X_tail, label=y_tail, weight=w_tail, reference=train_set)
    booster = lgb.train(
        _LGB_PARAMS, train_set, num_boost_round=2000, valid_sets=[valid_set],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    best = booster.best_iteration if booster.best_iteration > 0 else booster.current_iteration()
    raw_tail = booster.predict(X_tail, num_iteration=best)
    IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(
        raw_tail, y_tail, sample_weight=w_tail
    )
    return booster, best


# --- synthetic inputs ---

def synthetic_spots(n_spots: int, seed: int = 0):
    """Spots shaped like the canonical schema over March 2024 on 20m: 60%
    WSPR, 40% CW, 300 transmitters and 150 receivers on random 4-char grids."""
    import numpy as np
    import polars as pl

    from propagation.data.schema import SPOT_SCHEMA, normalize_spot_columns

    rng = np.random.default_rng(seed)
    letters = np.array(list("ABCDEFGHIJKLMNOPQR"))

    def grids(k: int) -> np.ndarray:
        a, b = letters[rng.integers(0, 18, k)], letters[rng.integers(0, 18, k)]
        c, d = rng.integers(0, 10, k), rng.integers(0, 10, k)
        return np.array([f"{w}{x}{y}{z}" for w, x, y, z in zip(a, b, c, d, strict=True)])

    tx_grid, rx_grid = grids(300), grids(150)
    tx = rng.integers(0, 300, n_spots)
    rx = rng.integers(0, 150, n_spots)
    is_wspr = rng.uniform(size=n_spots) < 0.6
    minutes = np.sort(rng.integers(0, _MONTH_MINUTES, n_spots))
    ts = [_MONTH_START + dt.timedelta(minutes=int(m)) for m in minutes]
    frame = pl.DataFrame({
        "source": np.where(is_wspr, "wsprnet", "rbn"),
        "ts": ts,
        "band": ["20m"] * n_spots,
        "mode": np.where(is_wspr, "WSPR", "CW"),
        "freq_hz": np.where(is_wspr, 14_097_100, 14_025_000).astype(np.int64),
        "dx_call": [f"TX{i}" for i in tx],
        "de_call": [f"RX{i}" for i in rx],
        "dx_grid": tx_grid[tx],
        "de_grid": rx_grid[rx],
        "snr_db": rng.integers(-28, 30, n_spots).astype(np.int16),
        "tx_dbm": np.where(is_wspr, 23, 0).astype(np.int16),
    })
    frame = frame.with_columns(
        pl.col("dx_grid").str.slice(0, 2).alias("dx_field"),
        pl.col("de_grid").str.slice(0, 2).alias("de_field"),
    )
    return normalize_spot_columns(frame).cast(SPOT_SCHEMA)


def synthetic_omni():
    import polars as pl

    hours = [_MONTH_START - dt.timedelta(days=3) + dt.timedelta(hours=h)
             for h in range((31 + 4) * 24)]
    k = len(hours)
    return pl.DataFrame({
        "time": hours,
        "kp": [float(h % 9) for h in range(k)],
        "f107": [150.0] * k,
        "bz_gsm": [float((h % 11) - 5) for h in range(k)],
        "solar_wind_speed": [400.0 + (h % 7) * 10 for h in range(k)],
        "dst": [-10.0 - (h % 5) for h in range(k)],
    }, schema_overrides={"time": pl.Datetime("us", "UTC")})


def build_labels_from_spots(spots):
    from propagation.features.labels import build_labels
    from propagation.features.universe import build_universe
    from propagation.features.uptime import build_receiver_uptime

    uptime = build_receiver_uptime(spots)
    universe = build_universe(spots, uptime)
    return build_labels(spots, universe)


def synthetic_p533_frame(n_rows: int, seed: int = 0):
    """`n_rows` scoring rows over 5 tx x 4 rx fields x 24 hours of one month:
    480 unique (path, month, hour) keys, so subprocess time stays bounded."""
    import numpy as np
    import polars as pl

    rng = np.random.default_rng(seed)
    tx_fields = np.array(["FN", "EM", "DM", "IO", "JN"])
    rx_fields = np.array(["PM", "QF", "KP", "GG"])
    minutes = np.sort(rng.integers(0, _MONTH_MINUTES, n_rows))
    return pl.DataFrame({
        "window_start": [_MONTH_START + dt.timedelta(minutes=int(m)) for m in minutes],
        "tx_field": tx_fields[rng.integers(0, 5, n_rows)],
        "rx_field": rx_fields[rng.integers(0, 4, n_rows)],
        "band": ["20m"] * n_rows,
    }, schema_overrides={"window_start": pl.Datetime("us", "UTC")})


# --- child side ---

def _result_line(step: str, rows: int, wall_s: float) -> str:
    from propagation.memory import peak_rss_mib

    return f"RESULT step={step} rows={rows} peak_mib={peak_rss_mib():.1f} wall_s={wall_s:.2f}"


def run_step(step: str, workdir: Path, n_spots: int, p533_rows: int) -> str:
    """Run one step in this process and return its RESULT line."""
    import polars as pl

    labels_path = workdir / "labels.parquet"
    matrix_path = workdir / "matrix.parquet"
    if step == "labels":
        spots = synthetic_spots(n_spots)
        t0 = time.perf_counter()
        labels = build_labels_from_spots(spots)
        wall = time.perf_counter() - t0
        labels.write_parquet(labels_path)
        return _result_line(step, labels.height, wall)
    if step == "matrix":
        if not labels_path.exists():
            build_labels_from_spots(synthetic_spots(n_spots)).write_parquet(labels_path)
        labels = pl.read_parquet(labels_path)
        t0 = time.perf_counter()
        matrix = build_feature_matrix_for(labels)
        wall = time.perf_counter() - t0
        matrix.write_parquet(matrix_path)
        return _result_line(step, matrix.height, wall)
    if step in ("fit-legacy", "fit-batch"):
        if not matrix_path.exists():
            raise SystemExit(f"{step} needs {matrix_path}: run the matrix step first")
        rows = int(pl.scan_parquet(matrix_path).select(pl.len()).collect().item())
        t0 = time.perf_counter()
        if step == "fit-legacy":
            fit_legacy([matrix_path])
        else:
            from propagation.models.gbt import GBTModel

            GBTModel().fit(parquet_paths=[matrix_path])
        return _result_line(step, rows, time.perf_counter() - t0)
    if step == "p533":
        from propagation.models.p533 import P533Model

        frame = synthetic_p533_frame(p533_rows)
        model = P533Model(
            ssn_by_month={"2024-03": 80.0}, cache_path=workdir / "p533.parquet", max_workers=2
        )
        t0 = time.perf_counter()
        model.predict(frame)
        return _result_line(step, frame.height, time.perf_counter() - t0)
    raise SystemExit(f"unknown step {step!r}; choose from {STEPS}")


def build_feature_matrix_for(labels):
    import polars as pl

    from propagation.features.matrix import build_feature_matrix

    return build_feature_matrix(
        labels, full_history=labels, omni=synthetic_omni(), horizon_hours=0.0
    ).with_columns(pl.lit(1.0).alias("sample_weight"))


# --- parent side ---

def parse_result(stdout: str) -> dict[str, str]:
    """The `key=value` fields of the last `RESULT ...` line in `stdout`."""
    lines = [ln for ln in stdout.splitlines() if ln.startswith("RESULT ")]
    if not lines:
        raise RuntimeError(f"child printed no RESULT line; stdout was:\n{stdout}")
    return dict(field.split("=", 1) for field in lines[-1].split()[1:])


def run_child(cmd: list[str], env: dict[str, str] | None = None) -> dict[str, str]:
    """Run `cmd` as a fresh child process and return its parsed RESULT line."""
    child_env = dict(os.environ if env is None else env)
    child_env.setdefault("OMP_NUM_THREADS", "2")
    proc = subprocess.run(cmd, capture_output=True, text=True, env=child_env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"child {cmd!r} exited {proc.returncode}:\n{proc.stdout}\n{proc.stderr}"
        )
    return parse_result(proc.stdout)


def format_table(records: list[dict[str, str]]) -> str:
    """Markdown table of step records (`step`, `rows`, `peak_mib`, `wall_s`)."""
    lines = [TABLE_HEADER, "|---|---:|---:|---:|---:|"]
    for rec in records:
        rows = int(rec["rows"])
        peak = float(rec["peak_mib"])
        per_1k = peak / (rows / 1000) if rows else float("nan")
        lines.append(
            f"| {rec['step']} | {rows:,} | {peak:,.1f} | {per_1k:,.2f} | "
            f"{float(rec['wall_s']):,.2f} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", default=",".join(STEPS),
                        help=f"comma-separated subset of {STEPS}")
    parser.add_argument("--spots", type=int, default=50_000,
                        help="synthetic spots for the label build (default 50,000)")
    parser.add_argument("--p533-rows", type=int, default=500_000)
    parser.add_argument("--workdir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None, help="also write the table here")
    parser.add_argument("--step", default=None, help=argparse.SUPPRESS)  # child mode
    args = parser.parse_args(argv)

    if args.step is not None:
        if args.workdir is None:
            raise SystemExit("--step needs --workdir")
        print(run_step(args.step, args.workdir, args.spots, args.p533_rows), flush=True)
        return

    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    unknown = [s for s in steps if s not in STEPS]
    if unknown:
        raise SystemExit(f"unknown steps {unknown}; choose from {STEPS}")
    workdir = args.workdir or Path(tempfile.mkdtemp(prefix="measure-step-memory-"))
    workdir.mkdir(parents=True, exist_ok=True)
    records = []
    for step in steps:
        print(f"running {step} in a child process...", file=sys.stderr)
        rec = run_child([
            sys.executable, str(Path(__file__).resolve()), "--step", step,
            "--workdir", str(workdir), "--spots", str(args.spots),
            "--p533-rows", str(args.p533_rows),
        ])
        print(f"  {rec}", file=sys.stderr)
        records.append(rec)
    table = format_table(records)
    print(table)
    if args.out is not None:
        args.out.write_text(table + "\n")


if __name__ == "__main__":
    main()
