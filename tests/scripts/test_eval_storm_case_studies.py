"""PRO-42: the storm case-study script reads the OMNI2 lead-in year and
records space-weather null shares (ADR 0014). No network, no real models."""
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))
import eval_storm_case_studies as storms  # noqa: E402

from propagation.features.matrix import SPACEWEATHER_COLUMNS  # noqa: E402


def _labels(starts: list[datetime]) -> pl.DataFrame:
    n = len(starts)
    return pl.DataFrame({
        "window_start": starts, "tx_field": ["EM"] * n, "rx_field": ["PM"] * n,
        "band": ["20m"] * n, "open": [1, 0, 1][:n] + [0] * max(0, n - 3),
    }, schema_overrides={"window_start": pl.Datetime("us", "UTC")})


def _month_labels(p: Path, band: str) -> pl.DataFrame:
    ym = p.name[:7]
    storm = next((s for s in storms.STORMS if s.eval_month == ym), None)
    if storm is not None:  # inside the storm's before/during/after window
        return _labels([storm.start + timedelta(hours=h) for h in (-2, 0, 1)])
    y, m = (int(x) for x in ym.split("-"))
    return _labels([datetime(y, m, 10, h, tzinfo=timezone.utc) for h in (0, 6, 12)])


def _sw_stub(labels, full_history=None, omni=None, horizon_hours=0.0):
    n = labels.height
    return labels.with_columns(
        pl.Series(c, ([None] + [1.0] * (n - 1)) if c == "dst_now" and n else [1.0] * n, dtype=pl.Float64)
        for c in SPACEWEATHER_COLUMNS
    )


class _FitModel:
    model_id = "fake"

    def __init__(self, *a, **k):
        pass

    def fit(self, *_):
        return self

    def predict(self, labels):
        return labels.with_columns(pl.lit(0.5).cast(pl.Float64).alias("p_open"))


def test_main_fetches_the_lead_in_year_and_writes_coverage(tmp_path, monkeypatch, capsys):
    calls = []

    def _fetch(y0, y1, cache_dir):
        calls.append((y0, y1, cache_dir))
        return pl.DataFrame()

    monkeypatch.setattr(storms, "_archive_path", lambda data_dir, ym: tmp_path / f"{ym}.csv.gz")
    monkeypatch.setattr(storms, "_build_labels_for_month", _month_labels)
    monkeypatch.setattr(storms, "fetch_omni2_range", _fetch)
    monkeypatch.setattr(storms, "build_feature_matrix", _sw_stub)
    monkeypatch.setattr(storms, "P533Model", _FitModel)
    monkeypatch.setattr(storms, "ClimatologyModel", _FitModel)
    monkeypatch.setattr(storms, "GBTModel", _FitModel)
    monkeypatch.setattr(storms, "ssn_by_month", lambda months, cache_dir: {})
    monkeypatch.setattr(storms, "write_period_reports", lambda models, tagged, out_dir: {})
    monkeypatch.setattr(storms, "plot_timeline", lambda *a, **k: None)
    monkeypatch.setattr("sys.argv", ["eval_storm_case_studies.py", "--data-dir", str(tmp_path)])

    storms.main()

    assert calls == [(2023, 2024, tmp_path / "cache")]
    out = capsys.readouterr().out
    assert "space weather null share, train h=0h, 9 rows: " in out
    for storm in storms.STORMS:
        assert f"space weather null share, eval {storm.name} h=0h, 3 rows: " in out
    path = tmp_path / "reports" / "storm_case_studies" / "spaceweather_coverage.json"
    block = json.loads(path.read_text())
    assert block["omni2_years"] == [2023, 2024]
    assert len(block["matrices"]) == 1 + len(storms.STORMS)
    assert [m["matrix"] for m in block["matrices"]] == ["train"] + [f"eval {s.name}" for s in storms.STORMS]
    assert f"wrote {path}" in out
