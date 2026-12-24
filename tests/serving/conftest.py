"""One shared synthetic live case for the scorer tests (PRO-29).

Spots from 2026-01-17 00:00 to 2026-01-20 16:00 UTC (6 tx x 6 rx fields, two
stations per field, 20m and 15m) written as hourly files; an OMNI2-shaped
frame from 2026-01-01 to 2026-01-21 23:00; and a bundle trained with
`GBTModel.fit` on per-band labels from spots before 2026-01-19 00:00.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))
import bench_score  # noqa: E402

from propagation.features.matrix import build_feature_matrix  # noqa: E402
from propagation.models.bundle import ModelBundle  # noqa: E402
from propagation.models.confidence import ConfidenceTiers  # noqa: E402
from propagation.models.gbt import GBTModel  # noqa: E402
from propagation.serving.score import live_labels  # noqa: E402

NOW = datetime(2026, 1, 20, 12, 7, tzinfo=timezone.utc)
VALID_FROM = datetime(2026, 1, 20, 12, 0, tzinfo=timezone.utc)
BANDS = ["20m", "15m"]
HORIZONS_S = [0, 10800]
TRAIN_CUTOFF = datetime(2026, 1, 19, tzinfo=timezone.utc)


@dataclass(frozen=True)
class LiveCase:
    spots: pl.DataFrame  # every generated spot, rows after NOW included
    spots_dir: Path  # hourly files cut at NOW
    full_spots_dir: Path  # hourly files through 15:59
    space_weather: pl.DataFrame
    space_weather_path: Path
    bundle_dir: Path
    bundle: ModelBundle
    now: datetime
    root: Path


@pytest.fixture(scope="session")
def live_case(tmp_path_factory) -> LiveCase:
    root = tmp_path_factory.mktemp("live_case")
    tx_fields = bench_score.pick_fields(6, seed=11)
    rx_fields = bench_score.pick_fields(6, seed=12)
    spots = bench_score.synthetic_spots(
        datetime(2026, 1, 17, tzinfo=timezone.utc), datetime(2026, 1, 20, 16, tzinfo=timezone.utc),
        tx_fields, rx_fields, BANDS, stations_per_field=2, seed=13,
    )
    spots_dir = root / "spots"
    bench_score.write_hourly_spot_files(spots.filter(pl.col("ts") <= NOW), spots_dir)
    full_spots_dir = root / "spots_full"
    bench_score.write_hourly_spot_files(spots, full_spots_dir)

    space_weather = bench_score.synthetic_space_weather(
        datetime(2026, 1, 1, tzinfo=timezone.utc), datetime(2026, 1, 21, 23, tzinfo=timezone.utc), seed=14,
    )
    sw_path = root / "omni.parquet"
    space_weather.write_parquet(sw_path)

    train_labels = live_labels(spots.filter(pl.col("ts") < TRAIN_CUTOFF), BANDS)
    train_sw = space_weather.filter(pl.col("time") < TRAIN_CUTOFF)
    models = {}
    for h in HORIZONS_S:
        matrix = build_feature_matrix(
            train_labels, full_history=train_labels, omni=train_sw, horizon_hours=h / 3600,
        ).with_columns(pl.lit(1.0).alias("sample_weight"))
        models[h] = GBTModel().fit(matrix)
    bundle = ModelBundle(
        model_id="gbt", version="2026.01.19", trained_through=date(2026, 1, 18), models=models,
        bands=BANDS, sources=["omni2", "pskreporter"], confidence=ConfidenceTiers.from_labels(train_labels),
    )
    bundle_dir = root / "bundle" / "gbt-2026.01.19"
    bundle.save(bundle_dir)
    return LiveCase(
        spots=spots, spots_dir=spots_dir, full_spots_dir=full_spots_dir, space_weather=space_weather,
        space_weather_path=sw_path, bundle_dir=bundle_dir, bundle=ModelBundle.load(bundle_dir),
        now=NOW, root=root,
    )
