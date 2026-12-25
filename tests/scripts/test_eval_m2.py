import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))
from eval_m2 import enforce_blocked_cv_gap, write_three_model_slice_reports  # noqa: E402


class ConstantModel:
    def __init__(self, p):
        self._p = p

    def predict(self, labels):
        return labels.with_columns(pl.lit(self._p).cast(pl.Float64).alias("p_open"))


def test_write_three_model_slice_reports_writes_three_rows(tmp_path):
    ts = datetime(2026, 6, 15, 6, 0, tzinfo=timezone.utc)
    labels = pl.DataFrame({
        "window_start": [ts, ts.replace(hour=1)],
        "tx_field": ["EM", "EM"], "rx_field": ["PM", "PM"],
        "band": ["20m", "20m"], "open": [1, 0], "is_storm": [True, False],
    }, schema_overrides={"window_start": pl.Datetime("us", "UTC")})
    models = {"climatology": ConstantModel(0.7), "p533": ConstantModel(0.6), "gbt": ConstantModel(0.5)}
    results = write_three_model_slice_reports(models, labels, tmp_path)
    assert set(results) == {"overall", "storm", "quiet"}
    for slice_name in results:
        table = (tmp_path / slice_name / "headline_table.csv").read_text()
        assert table.count("\n") == 4  # header + 3 model rows


def _labels_at(*hours_from_epoch):
    epoch = datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc)
    ts = [epoch + timedelta(hours=h) for h in hours_from_epoch]
    return pl.DataFrame(
        {"window_start": ts},
        schema_overrides={"window_start": pl.Datetime("us", "UTC")},
    )


def test_enforce_blocked_cv_gap_raises_on_adjacent_months():
    # train ends at hour 0, eval starts 15 minutes later — a real,
    # gap-violating split like adjacent-month CLI args would produce.
    train_labels = _labels_at(-72, -48, -24, 0)
    eval_labels = _labels_at(0.25, 24, 48)
    with pytest.raises(ValueError, match="blocked-CV gap violation"):
        enforce_blocked_cv_gap(train_labels, eval_labels)


def test_enforce_blocked_cv_gap_raises_on_overlapping_months():
    # eval_start before train_end: out-of-order/overlapping months.
    train_labels = _labels_at(0, 24, 48)
    eval_labels = _labels_at(-10, 10)
    with pytest.raises(ValueError, match="blocked-CV gap violation"):
        enforce_blocked_cv_gap(train_labels, eval_labels)


def test_enforce_blocked_cv_gap_passes_when_gap_sufficient():
    # 48h is the required floor for horizon=3h, AR lookback=24h (27 < 48).
    train_labels = _labels_at(-24, 0)
    eval_labels = _labels_at(48, 72)
    enforce_blocked_cv_gap(train_labels, eval_labels)  # must not raise


def _two_day_labels(n=200):
    start = datetime(2026, 6, 15, 0, 0, tzinfo=timezone.utc)
    return pl.DataFrame({
        "window_start": [start + timedelta(minutes=15 * (i % 192)) for i in range(n)],
        "tx_field": [f"T{i % 5}" for i in range(n)], "rx_field": [f"R{i}" for i in range(n)],
        "band": ["20m"] * n, "open": [i % 3 == 0 for i in range(n)],
        "is_storm": [i % 4 == 0 for i in range(n)],
    }, schema_overrides={"window_start": pl.Datetime("us", "UTC")})


class AbstainEveryTenth:
    """p533 stub returning null on every 10th row."""

    def predict(self, labels):
        idx = pl.int_range(0, pl.len())
        return labels.with_columns(
            pl.when(idx % 10 == 0).then(None).otherwise(pl.lit(0.6)).cast(pl.Float64).alias("p_open")
        )


def test_three_model_reports_write_a_comparison_per_slice(tmp_path, capsys):
    import json

    labels = _two_day_labels()
    models = {"climatology": ConstantModel(0.4), "p533": ConstantModel(0.6), "gbt": ConstantModel(0.35)}
    with pytest.warns(UserWarning, match="fewer than 14"):
        write_three_model_slice_reports(models, labels, tmp_path)
    for slice_name in ("overall", "storm", "quiet"):
        assert (tmp_path / slice_name / "comparison_table.csv").exists()
        payload = json.loads((tmp_path / slice_name / "comparison.json").read_text())
        assert payload["label"] == slice_name
        if slice_name == "overall":
            assert payload["adoption"] is not None
        else:
            assert payload["adoption"] is None
    assert "Comparison: gbt vs p533" in capsys.readouterr().out


def test_headline_table_is_unchanged_when_p533_abstains(tmp_path):
    import json

    from propagation.eval.report import write_headline_report

    labels = _two_day_labels(1000)
    models = {"climatology": ConstantModel(0.4), "p533": AbstainEveryTenth(), "gbt": ConstantModel(0.35)}
    with pytest.warns(UserWarning):
        write_three_model_slice_reports(models, labels, tmp_path / "run")
    table = (tmp_path / "run" / "overall" / "headline_table.csv").read_text().splitlines()
    by_model = {line.split(",")[0]: line for line in table[1:]}
    assert by_model["p533"].endswith(",900")
    assert by_model["gbt"].endswith(",1000")

    direct = tmp_path / "direct"
    for name, model in models.items():
        pred = model.predict(labels).drop_nulls("p_open")
        write_headline_report(
            y_true=pred["open"].cast(pl.Float64).to_numpy(), y_prob=pred["p_open"].to_numpy(),
            model_name=name, out_dir=direct,
        )
    assert (direct / "headline_table.csv").read_text().splitlines() == table

    payload = json.loads((tmp_path / "run" / "overall" / "comparison.json").read_text())
    assert payload["shared"]["n_left_out"] == 100
    assert payload["shared"]["left_out_by_model"]["p533"] == 100


# --- PRO-42: OMNI2 lead-in year and space-weather null shares (ADR 0014) ---

import json  # noqa: E402

import eval_m2  # noqa: E402

from propagation.features.matrix import SPACEWEATHER_COLUMNS  # noqa: E402


def _month_labels(ym: str) -> pl.DataFrame:
    y, m = (int(x) for x in ym.split("-"))
    starts = [datetime(y, m, 10, h, 0, tzinfo=timezone.utc) for h in (0, 6, 12)]
    return pl.DataFrame({
        "window_start": starts, "tx_field": ["EM"] * 3, "rx_field": ["PM"] * 3,
        "band": ["20m"] * 3, "open": [1, 0, 1],
    }, schema_overrides={"window_start": pl.Datetime("us", "UTC")})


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
    raw = tmp_path / "raw"
    raw.mkdir()
    for ym in ("2024-01", "2024-05"):
        (raw / f"wsprspots-{ym}.csv.gz").write_bytes(b"")

    def _no_download(*a, **k):
        raise AssertionError("network access attempted")

    calls = []

    def _fetch(y0, y1, cache_dir):
        calls.append((y0, y1, cache_dir))
        return pl.DataFrame()

    monkeypatch.setattr(eval_m2, "download_wsprnet_archive", _no_download)
    monkeypatch.setattr(
        eval_m2, "_build_labels_for_months",
        lambda archives, band: pl.concat([_month_labels(ym) for ym in archives]),
    )
    monkeypatch.setattr(eval_m2, "fetch_omni2_range", _fetch)
    monkeypatch.setattr(eval_m2, "build_feature_matrix", _sw_stub)
    monkeypatch.setattr(
        eval_m2, "fetch_definitive_kp",
        lambda cache_dir: pl.DataFrame(schema={"block_start": pl.Datetime("us", "UTC"), "kp": pl.Float64}),
    )
    monkeypatch.setattr(eval_m2, "tag_storm_windows", lambda matrix, kp: matrix)
    monkeypatch.setattr(eval_m2, "ClimatologyModel", _FitModel)
    monkeypatch.setattr(eval_m2, "GBTModel", _FitModel)
    monkeypatch.setattr(eval_m2, "P533Model", _FitModel)
    monkeypatch.setattr(eval_m2, "ssn_by_month", lambda months, cache_dir: {})
    monkeypatch.setattr(eval_m2, "write_three_model_slice_reports", lambda models, labels, out_dir: {})
    monkeypatch.setattr("sys.argv", [
        "eval_m2.py", "--train-months", "2024-01", "--eval-months", "2024-05",
        "--data-dir", str(tmp_path),
    ])

    eval_m2.main()

    assert calls == [(2023, 2024, tmp_path / "cache")]
    out = capsys.readouterr().out
    assert "space weather null share, train h=0h, 3 rows: " in out
    assert "space weather null share, eval h=0h, 3 rows: " in out
    path = tmp_path / "reports" / "m2" / "spaceweather_coverage.json"
    block = json.loads(path.read_text())
    assert block["omni2_years"] == [2023, 2024]
    assert [m["matrix"] for m in block["matrices"]] == ["train", "eval"]
    assert block["matrices"][0]["null_share"]["dst_now"] == 0.333333
    assert f"wrote {path}" in out
