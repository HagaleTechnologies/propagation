"""PRO-27 training command: train one GBTModel per horizon on WSPRnet spots
up to an inclusive training end date, and save them as a versioned,
pickle-free model bundle (propagation.models.bundle).

Usage:
    uv run python scripts/train_bundle.py --bands 20m --horizons 0 3 \
        --train-months 2026-01 --train-end 2026-01-20 --data-dir data

    --train-end is an inclusive UTC date. Spots at or after the following
    midnight UTC are dropped before receiver uptime, the label universe or
    any label is built, so no later spot can shape a training label (uptime
    pads each spot 30 min before its window, so labeling first and trimming
    afterwards would leak). The bundle's model.trained_through is the date
    of the latest training label, calibration tail included, which is the
    requested end date unless the data ends earlier.

    The bundle goes to <out-dir>/gbt-<version> (default out-dir
    <data-dir>/bundles, default version the UTC run date as YYYY.MM.DD). An
    existing destination is never overwritten: one version is one training
    run. Monthly WSPRnet archives are read from <data-dir>/raw and downloaded
    when missing, as the evaluation scripts do; OMNI2 comes from
    <data-dir>/cache.

    OMNI2 is read from the year before the earliest training month, a cached
    year that has not settled (copy downloaded before 1 April of the next
    year) is downloaded again, and each horizon's space-weather null shares
    are printed and stored in the manifest's training.space_weather
    (docs/DECISIONS/0014-omni2-lead-in-year-and-cache-finality.md).
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
import sys
from collections import Counter
from pathlib import Path

import polars as pl

from propagation.data.schema import SUPPORTED_BANDS
from propagation.data.spaceweather import fetch_omni2_range, omni2_year_range
from propagation.data.wsprnet import download_wsprnet_archive, extract_wsprnet_bands
from propagation.features.coverage import format_coverage, space_weather_block, spaceweather_coverage
from propagation.features.history import BAND_ORDER
from propagation.features.labels import build_labels
from propagation.features.matrix import build_feature_matrix
from propagation.features.universe import build_universe
from propagation.features.uptime import build_receiver_uptime
from propagation.models.bundle import ModelBundle
from propagation.models.confidence import ConfidenceTiers
from propagation.models.gbt import GBTModel

_VERSION_RE = re.compile(r"^[0-9A-Za-z._-]{1,64}$")
_MAX_HORIZON_S = 24 * 3600


class UsageError(ValueError):
    """A flag value the command refuses before reading any data (exit 2)."""


def _utc_today() -> dt.date:
    return dt.datetime.now(dt.UTC).date()


def _parse_date(value: str) -> dt.date:
    try:
        return dt.datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected YYYY-MM-DD, got '{value}'") from None


def _parse_month(value: str) -> str:
    try:
        dt.datetime.strptime(value, "%Y-%m")
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected YYYY-MM, got '{value}'") from None
    if not re.fullmatch(r"\d{4}-\d{2}", value):
        raise argparse.ArgumentTypeError(f"expected YYYY-MM, got '{value}'")
    return value


def _fmt_hours(hours: float) -> str:
    return f"{hours:g}"


def _horizon_seconds(hours: list[float]) -> list[int]:
    """Hours -> sorted unique integer seconds; each must be a whole number of
    seconds from 0 to 24 h, and no horizon may repeat."""
    out: list[int] = []
    for h in hours:
        seconds = h * 3600
        rounded = round(seconds)
        if not (0 <= seconds <= _MAX_HORIZON_S) or abs(seconds - rounded) > 1e-6:
            raise UsageError(f"--horizons {_fmt_hours(h)} must be a whole number of seconds from 0 to 24 hours.")
        if rounded in out:
            raise UsageError(f"--horizons {_fmt_hours(h)} is repeated.")
        out.append(rounded)
    return sorted(out)


def _archive_path(raw_dir: Path, ym: str) -> Path:
    y, m = ym.split("-")
    return raw_dir / f"wsprspots-{y}-{m}.csv.gz"


def build_training_labels(
    archives: dict[str, Path], bands: list[str], cutoff: dt.datetime
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Labels from every archive's spots strictly before `cutoff`, and the
    per-source count of those spots. The cut happens on spots, before
    uptime/universe/labels are built, so no later spot can shape a label."""
    per_band: list[pl.DataFrame] = []
    n_by_source: Counter[str] = Counter()
    for ym, archive in archives.items():
        extracts = extract_wsprnet_bands(archive, bands=bands)
        month_counts: Counter[str] = Counter()
        for band in bands:
            extract = extracts.get(band)
            if extract is None:
                continue
            spots = extract.spots.filter(pl.col("ts") < cutoff)
            if spots.height == 0:
                continue
            for source, n in spots.group_by("source").len().iter_rows():
                month_counts[source] += n
            uptime = build_receiver_uptime(spots)
            universe = build_universe(spots, uptime)
            labels = build_labels(spots, universe)
            if labels.height:
                per_band.append(labels)
        n_by_source.update(month_counts)
        by_source = ", ".join(f"{s}={n}" for s, n in sorted(month_counts.items()))
        print(f"{ym}: {sum(month_counts.values())} spots before {cutoff:%Y-%m-%dT%H:%MZ} ({by_source or 'none'})")
    if not per_band:
        return pl.DataFrame(), dict(n_by_source)
    return pl.concat(per_band, how="vertical_relaxed"), dict(sorted(n_by_source.items()))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="PRO-27: train GBT models and save a versioned model bundle")
    ap.add_argument("--bands", nargs="+", required=True, help=" ".join(BAND_ORDER))
    ap.add_argument("--horizons", nargs="+", type=float, required=True, help="hours, e.g. 0 3")
    ap.add_argument("--train-months", nargs="+", type=_parse_month, required=True, help="YYYY-MM")
    ap.add_argument(
        "--train-end", type=_parse_date, required=True,
        help="YYYY-MM-DD, inclusive UTC date; later spots are dropped before labeling",
    )
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--out-dir", type=Path, default=None, help="default <data-dir>/bundles")
    ap.add_argument("--version", default=None, help="default: UTC run date as YYYY.MM.DD")
    args = ap.parse_args(argv)

    train_end: dt.date = args.train_end
    out_dir: Path = args.out_dir if args.out_dir is not None else args.data_dir / "bundles"
    version = args.version if args.version is not None else _utc_today().strftime("%Y.%m.%d")
    try:
        bad_bands = [b for b in args.bands if b not in SUPPORTED_BANDS]
        if bad_bands:
            raise UsageError(f"unsupported band {bad_bands[0]}; choose from {' '.join(BAND_ORDER)}.")
        bands = sorted(set(args.bands), key=BAND_ORDER.index)
        horizons_s = _horizon_seconds(args.horizons)
        if len(set(args.train_months)) != len(args.train_months):
            raise UsageError("--train-months lists a month more than once.")
        for ym in args.train_months:
            y, m = (int(p) for p in ym.split("-"))
            if dt.date(y, m, 1) > train_end:
                raise UsageError(f"--train-months {ym} starts after --train-end {train_end.isoformat()}.")
        if not _VERSION_RE.match(version) or not version[0].isalnum():
            raise UsageError(
                f"--version {version!r} must be 1 to 64 characters from letters, digits, '.', '_', '-', "
                "starting with a letter or digit."
            )
        dest = out_dir / f"{GBTModel.model_id}-{version}"
        if dest.exists() or dest.is_symlink():
            raise UsageError(f"{dest} already exists. Pass --version to write a new bundle.")
    except UsageError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    raw_dir = args.data_dir / "raw"
    archives: dict[str, Path] = {}
    for ym in sorted(args.train_months):
        p = _archive_path(raw_dir, ym)
        if not p.exists():
            y, m = ym.split("-")
            print(f"downloading {p.name}...")
            download_wsprnet_archive(int(y), int(m), p)
        archives[ym] = p

    cutoff = dt.datetime.combine(train_end + dt.timedelta(days=1), dt.time(0), tzinfo=dt.UTC)
    labels, n_spots_by_source = build_training_labels(archives, bands, cutoff)
    if labels.height == 0:
        print(
            f"Error: no training labels on or before {train_end.isoformat()} for bands {' '.join(bands)}.",
            file=sys.stderr,
        )
        return 1

    trained_through: dt.date = labels["window_start"].max().date()
    if trained_through > train_end:
        print(
            f"Error: training labels reach {trained_through.isoformat()}, after --train-end "
            f"{train_end.isoformat()}; refusing to write a bundle.",
            file=sys.stderr,
        )
        return 1
    labeled_bands = [b for b in bands if b in set(labels["band"].unique().to_list())]
    for b in bands:
        if b not in labeled_bands:
            print(f"Note: band {b} has no training labels on or before {train_end.isoformat()}; left out of the bundle.")
    n_cells = labels.select(["tx_field", "rx_field", "band"]).unique().height
    print(f"training labels: {labels.height} rows over {n_cells} cells, trained through {trained_through.isoformat()}")
    if trained_through < train_end:
        print(
            f"Note: the latest training data is {trained_through.isoformat()}, before --train-end "
            f"{train_end.isoformat()}; the bundle records trained_through {trained_through.isoformat()}."
        )

    omni_years = omni2_year_range(args.train_months)
    omni = fetch_omni2_range(*omni_years, cache_dir=args.data_dir / "cache")
    omni = omni.filter(pl.col("time") < cutoff)

    confidence = ConfidenceTiers.from_labels(labels)

    models: dict[int, GBTModel] = {}
    coverage: list[dict] = []
    for h_s in horizons_s:
        matrix = build_feature_matrix(
            labels, full_history=labels, omni=omni, horizon_hours=h_s / 3600
        ).with_columns(pl.lit(1.0).alias("sample_weight"))
        coverage.append(spaceweather_coverage(matrix, "train", h_s / 3600))
        print(format_coverage(coverage[-1]))
        model = GBTModel().fit(matrix)
        del matrix
        models[h_s] = model
        print(
            f"h={_fmt_hours(h_s / 3600)}h: {model.num_trees} trees (early-stopping round "
            f"{model.best_iteration}), {model.calibrator.x_thresholds.size} calibrator thresholds"
        )

    bundle = ModelBundle(
        model_id=GBTModel.model_id,
        version=version,
        trained_through=trained_through,
        models=models,
        bands=labeled_bands,
        sources=sorted({*n_spots_by_source, "omni2"}),
        confidence=confidence,
        training={
            "train_months": sorted(args.train_months),
            "requested_end_date": train_end.isoformat(),
            "n_label_rows": labels.height,
            "n_spots_by_source": n_spots_by_source,
            "space_weather": space_weather_block(omni_years, coverage),
        },
    )
    try:
        written = bundle.save(dest)
    except FileExistsError:
        print(f"Error: {dest} already exists. Pass --version to write a new bundle.", file=sys.stderr)
        return 2

    tiers = confidence.tier_counts()
    low, high = confidence.cut_points
    print(
        f"confidence tiers (cut points {low}, {high}): "
        f"tier 0={tiers[0]}, tier 1={tiers[1]}, tier 2={tiers[2]} cells"
    )
    print(
        f"Wrote bundle {written} (model {bundle.model_id} {bundle.version}, trained through "
        f"{trained_through.isoformat()}, horizons_s {bundle.horizons_s}, bands {' '.join(bundle.bands)})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
