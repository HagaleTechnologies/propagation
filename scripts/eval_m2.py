"""M2 acceptance artifact: climatology + P.533 + LightGBM headline reports,
storm/quiet slices, blocked time-series CV.

Usage:
    uv run python scripts/eval_m2.py --band 20m \
        --train-months 2024-01 2024-02 2024-03 --eval-months 2024-05 \
        --data-dir data

Re-derives full, unsampled labels across every requested month the same
way scripts/eval_m1.py's _build_labels does (the lake's train partition is
downsampled 3:1; a fresh ClimatologyModel fit needs the full set).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from propagation.data.spaceweather import fetch_omni2_range, omni2_year_range
from propagation.data.wsprnet import download_wsprnet_archive, extract_wsprnet
from propagation.eval.compare import (
    AdoptionRule,
    DEFAULT_SEED,
    aligned_p_open,
    compare_models,
    format_comparison,
    pair_predictions,
    summarize_pairs,
    write_comparison,
)
from propagation.eval.report import write_headline_report
from propagation.eval.splits import blocked_cv_gap_hours
from propagation.eval.stratify import fetch_definitive_kp, tag_storm_windows
from propagation.features.coverage import (
    format_coverage,
    space_weather_block,
    spaceweather_coverage,
    write_coverage_json,
)
from propagation.features.matrix import build_feature_matrix
from propagation.features.universe import build_universe
from propagation.features.labels import build_labels
from propagation.features.uptime import build_receiver_uptime
from propagation.models.climatology import ClimatologyModel
from propagation.models.gbt import GBTModel
from propagation.models.p533 import P533Model, ssn_by_month


def _build_labels_for_month(archive: Path, band: str) -> pl.DataFrame:
    extract = extract_wsprnet(archive, band=band)
    uptime = build_receiver_uptime(extract.spots)
    universe = build_universe(extract.spots, uptime)
    return build_labels(extract.spots, universe)


def _build_labels_for_months(archives: dict[str, Path], band: str) -> pl.DataFrame:
    return pl.concat([_build_labels_for_month(a, band) for a in archives.values()])


def enforce_blocked_cv_gap(
    train_labels: pl.DataFrame,
    eval_labels: pl.DataFrame,
    max_horizon_hours: float = 3.0,
    max_ar_lookback_hours: float = 24.0,
) -> None:
    """docs/SPEC-labeling.md sec 6 rule 1: train and eval windows must be
    separated by >= blocked_cv_gap_hours(...) or the split leaks AR/horizon
    information across the boundary. Raises ValueError if violated (this
    also catches out-of-order/overlapping train/eval months, since the
    resulting gap is <= 0 < required)."""
    train_end = train_labels["window_start"].max()
    eval_start = eval_labels["window_start"].min()
    required_gap_hours = blocked_cv_gap_hours(max_horizon_hours, max_ar_lookback_hours)
    actual_gap_hours = (eval_start - train_end).total_seconds() / 3600.0
    if actual_gap_hours < required_gap_hours:
        raise ValueError(
            f"blocked-CV gap violation: eval window starts only {actual_gap_hours:.2f}h "
            f"after train window ends, but docs/SPEC-labeling.md sec 6 rule 1 requires "
            f">= {required_gap_hours:.2f}h (blocked_cv_gap_hours(max_horizon_hours="
            f"{max_horizon_hours}, max_ar_lookback_hours={max_ar_lookback_hours})) to "
            f"avoid train/eval leakage. Choose train/eval months with a sufficient gap."
        )


def write_three_model_slice_reports(
    models: dict[str, object], labels: pl.DataFrame, out_dir: Path, *, seed: int = DEFAULT_SEED,
) -> dict[str, dict[str, dict]]:
    """Same pattern as scripts/eval_m1.py::write_slice_reports, extended to
    three models. `labels` must carry `open` and `is_storm`.

    PRO-33: each slice also gets comparison_table.csv and comparison.json
    (propagation.eval.compare): every model scored on the cells all of them
    predicted, with a day-level 95% interval. Only `overall` carries the
    adoption verdict. headline_table.csv is unchanged (each model on its own
    non-null rows)."""
    out_dir = Path(out_dir)
    slices = {
        "overall": labels,
        "storm": labels.filter(pl.col("is_storm")),
        "quiet": labels.filter(~pl.col("is_storm")),
    }
    results: dict[str, dict[str, dict]] = {}
    for slice_name, sl in slices.items():
        results[slice_name] = {}
        slice_dir = out_dir / slice_name
        p_open: dict[str, pl.Series] = {}
        for model_name, model in models.items():
            raw = model.predict(sl)
            p_open[model_name] = aligned_p_open(sl, raw, model_name)
            pred = raw.drop_nulls("p_open")
            if pred.height == 0:
                print(f"{model_name} abstained on all {sl.height} rows in slice {slice_name!r} — skipping")
                continue
            results[slice_name][model_name] = write_headline_report(
                y_true=pred["open"].cast(pl.Float64).to_numpy(),
                y_prob=pred["p_open"].to_numpy(),
                model_name=model_name,
                out_dir=slice_dir,
            )
        summary = summarize_pairs(pair_predictions(sl, p_open), list(models), horizon_hours=0.0)
        report = compare_models(
            summary, seed=seed,
            rule=AdoptionRule() if slice_name == "overall" else None, label=slice_name,
        )
        write_comparison(report, slice_dir)
        print(format_comparison(report))
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="M2 GBT-vs-P.533-vs-climatology headline eval")
    ap.add_argument("--band", default="20m")
    ap.add_argument("--train-months", nargs="+", required=True, help="YYYY-MM, e.g. 2024-01 2024-02 2024-03")
    ap.add_argument("--eval-months", nargs="+", required=True, help="YYYY-MM, held-out, e.g. 2024-05")
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    args = ap.parse_args()

    raw_dir = args.data_dir / "raw"

    def _archive_path(ym: str) -> Path:
        y, m = ym.split("-")
        return raw_dir / f"wsprspots-{y}-{m}.csv.gz"

    train_archives, eval_archives = {}, {}
    for ym in args.train_months:
        p = _archive_path(ym)
        if not p.exists():
            y, m = ym.split("-")
            print(f"downloading {p.name}...")
            download_wsprnet_archive(int(y), int(m), p)
        train_archives[ym] = p
    for ym in args.eval_months:
        p = _archive_path(ym)
        if not p.exists():
            y, m = ym.split("-")
            print(f"downloading {p.name}...")
            download_wsprnet_archive(int(y), int(m), p)
        eval_archives[ym] = p

    train_labels = _build_labels_for_months(train_archives, args.band)
    eval_labels = _build_labels_for_months(eval_archives, args.band)
    enforce_blocked_cv_gap(train_labels, eval_labels)

    cache_dir = args.data_dir / "cache"
    omni_years = omni2_year_range(list(args.train_months) + list(args.eval_months))
    omni = fetch_omni2_range(*omni_years, cache_dir=cache_dir)

    train_matrix = build_feature_matrix(train_labels, full_history=train_labels, omni=omni)
    eval_matrix = build_feature_matrix(eval_labels, full_history=eval_labels, omni=omni)
    coverage = [
        spaceweather_coverage(train_matrix, "train", 0.0),
        spaceweather_coverage(eval_matrix, "eval", 0.0),
    ]
    for entry in coverage:
        print(format_coverage(entry))
    train_matrix = train_matrix.with_columns(pl.lit(1.0).alias("sample_weight"))

    eval_month_keys = list(args.eval_months)
    kp = fetch_definitive_kp(cache_dir)
    eval_tagged = tag_storm_windows(eval_matrix, kp)

    models = {
        "climatology": ClimatologyModel().fit(train_labels),
        "p533": P533Model(ssn_by_month=ssn_by_month(eval_month_keys, cache_dir)),
        "gbt": GBTModel().fit(train_matrix),
    }

    out_dir = args.data_dir / "reports" / "m2"
    results = write_three_model_slice_reports(models, eval_tagged, out_dir)
    for slice_name, per_model in results.items():
        print(f"{slice_name}: {per_model}")
    print(f"wrote {out_dir}/{{overall,storm,quiet}}/headline_table.csv")
    print(f"wrote {out_dir}/{{overall,storm,quiet}}/comparison_table.csv and comparison.json")
    coverage_path = out_dir / "spaceweather_coverage.json"
    write_coverage_json(coverage_path, space_weather_block(omni_years, coverage))
    print(f"wrote {coverage_path}")


if __name__ == "__main__":
    main()
