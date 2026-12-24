"""The daily scoreboard (PRO-31 AC1-AC11, AC13, AC15-AC19).

Spots are synthetic (scripts/bench_score.py) and surfaces are hand-written
v1 documents named the way the publisher names them. No test calls the
network or the real P.533 binary: P.533 is a fake loader or an empty
baseline forced through `load_p533`'s hooks.
"""
from __future__ import annotations

import fcntl
import functools
import json
import math
import shutil
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))
import bench_score  # noqa: E402

from propagation.eval import scoreboard as sb  # noqa: E402
from propagation.models.climatology import ClimatologyModel  # noqa: E402
from propagation.serving.publish import encode, surface_name  # noqa: E402
from propagation.serving.score import live_labels, read_spot_files  # noqa: E402

D = date(2026, 6, 19)
D0 = datetime(2026, 6, 19, tzinfo=timezone.utc)
NOW = D0 + timedelta(days=2)
BANDS = ["20m", "15m", "6m"]
MODEL = ("gbt", "2026.06.14", "2026-06-13")
MODEL_B = ("gbt", "2026.06.18", "2026-06-17")
Q = timedelta(minutes=15)
ROW_KEY = ["day", "model_id", "model_version", "trained_through", "band", "horizon_s"]


def _fmt(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def write_surfaces(directory, cells, first_valid_from, count, horizons, pct, model=MODEL):
    """`count` valid v1 surfaces every 15 minutes from `first_valid_from`.
    `pct(cell_index, horizon_index, valid_from) -> int | None` sets each slot."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        vf = first_valid_from + i * Q
        doc = {
            "schema": "propagation.prediction-surface.v1",
            "generated_at": _fmt(vf + timedelta(minutes=2)),
            "valid_from": _fmt(vf),
            "valid_until": _fmt(vf + timedelta(minutes=30)),
            "model": {"id": model[0], "version": model[1], "trained_through": model[2]},
            "reference": {"cell_scheme": "maidenhead-field", "snr": "ft8eq-2500hz-100w"},
            "horizons_s": list(horizons),
            "n_cells": len(cells),
            "columns": {
                "tx_field": [c[0] for c in cells],
                "rx_field": [c[1] for c in cells],
                "band": [c[2] for c in cells],
                "p_open_pct": [[pct(k, j, vf) for j in range(len(horizons))]
                               for k in range(len(cells))],
                "confidence": [1] * len(cells),
            },
        }
        (directory / surface_name(vf)).write_bytes(encode(doc))
    return directory


def _const(value):
    return lambda k, j, vf: value


class FakeP533:
    """0.6 everywhere, abstains on 6m."""

    def predict(self, cells: pl.DataFrame) -> pl.DataFrame:
        return cells.with_columns(
            pl.when(pl.col("band") == "6m").then(None).otherwise(0.6)
            .cast(pl.Float64).alias("p_open")
        )


def fake_p533(day, cache_dir, *, skip, workers):
    if skip:
        return sb.Baseline(reason=sb.P533_SKIPPED)
    return sb.Baseline(model=FakeP533(), ssn_month="2026-06", ssn=119.4)


def run(surfaces, spots, out, *extra, loader=fake_p533, now=NOW):
    argv = ["--surfaces-dir", str(surfaces), "--spots-dir", str(spots), "--out-dir", str(out),
            "--day", D.isoformat(), *extra]
    return sb.main(argv, clock=lambda: now, p533_loader=loader)


class Case:
    pass


@pytest.fixture(scope="module")
def day_case(tmp_path_factory):
    root = tmp_path_factory.mktemp("scoreboard")
    c = Case()
    c.root = root
    c.tx = bench_score.pick_fields(8, 21)
    c.rx = bench_score.pick_fields(8, 22)
    spots = bench_score.synthetic_spots(
        D0 - timedelta(days=3), D0 + timedelta(days=1, hours=2), c.tx, c.rx, BANDS,
        stations_per_field=1, seed=23,
    )
    c.spots = spots
    c.full = root / "spots_full"
    bench_score.write_hourly_spot_files(spots, c.full)
    c.cut = root / "spots_cut"
    bench_score.write_hourly_spot_files(
        spots.filter(pl.col("ts") < D0 + timedelta(hours=18)), c.cut)
    c.thin = root / "spots_thin"
    bench_score.write_hourly_spot_files(spots.sample(fraction=0.03, seed=1), c.thin)
    c.from_day = root / "spots_from_day"
    bench_score.write_hourly_spot_files(spots.filter(pl.col("ts") >= D0), c.from_day)
    c.cells = [(t, r, b) for b in BANDS for t in c.tx for r in c.rx]
    c.surfaces = write_surfaces(root / "surfaces", c.cells, D0, 96, [0, 3600], _const(70))
    c.labels, c.n_files = sb.label_day(c.full, D, BANDS)
    c.earlier = pl.concat([sb.label_day(c.full, D - timedelta(days=k), BANDS)[0]
                           for k in (3, 2, 1)])
    return c


@pytest.fixture(scope="module")
def scored(day_case, tmp_path_factory):
    """One CLI run on the 96 surfaces at 70%, with the fake P.533."""
    out = tmp_path_factory.mktemp("board")
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = run(day_case.surfaces, day_case.full, out)
    return code, buf.getvalue(), out, pl.read_parquet(out / sb.HISTORY_NAME)


def _row(history, band, h, model=MODEL):
    sub = history.filter(
        (pl.col("band") == band) & (pl.col("horizon_s") == h)
        & (pl.col("model_version") == model[1])
    )
    assert sub.height == 1, sub
    return sub.row(0, named=True)


def _expected_pairs(labels, h):
    lo = D0 + timedelta(seconds=h)
    return labels.filter(pl.col("window_start") >= lo)


# --- AC1, AC13 ---------------------------------------------------------------


def test_day_is_scored_with_climatology_on_same_pairs(day_case, scored):
    code, out_text, out, history = scored
    assert code == 0
    assert out_text.splitlines()[0] == f"scored: {D.isoformat()} (6 rows; new day)"
    assert history.height == 6
    assert sorted(history.select("band", "horizon_s").rows()) == sorted(
        (b, h) for b in BANDS for h in (0, 3600))
    # A +1h forecast for D 00:00 has valid_from in D - 1, so its climatology
    # stops at D - 2: it must not learn from labels after that valid_from.
    clims = {0: ClimatologyModel().fit(day_case.earlier),
             3600: ClimatologyModel().fit(pl.concat(
                 [sb.label_day(day_case.full, D - timedelta(days=k), BANDS)[0]
                  for k in (3, 2)]))}
    for band in BANDS:
        for h in (0, 3600):
            clim = clims[h]
            r = _row(history, band, h)
            assert r["clim_fit_days"] == (3 if h == 0 else 2)
            exp = _expected_pairs(day_case.labels.filter(pl.col("band") == band), h)
            n = exp.height
            n_open = int(exp["open"].sum())
            n_closed = n - n_open
            assert n > 0
            assert r["n_pairs"] == n == r["n_labeled"]
            assert r["n_open"] == n_open
            assert r["open_rate"] == pytest.approx(n_open / n)
            assert r["brier"] == pytest.approx((0.09 * n_open + 0.49 * n_closed) / n, rel=1e-9)
            assert r["log_loss"] == pytest.approx(
                -(n_open * math.log(0.7) + n_closed * math.log(0.3)) / n, rel=1e-9)
            p = clim.predict(exp.select("window_start", "tx_field", "rx_field", "band"))["p_open"]
            y = exp["open"].cast(pl.Float64)
            assert r["clim_brier"] == pytest.approx(float(((p - y) ** 2).mean()), rel=1e-9)
            pc = p.clip(0.005, 0.995)
            ll = -(y * pc.log() + (1 - y) * (1 - pc).log())
            assert r["clim_log_loss"] == pytest.approx(float(ll.mean()), rel=1e-9)
            assert r["clim_reason"] is None
            assert r["coverage"] == 1.0


def test_p533_block_uses_its_own_pairs(scored):
    _, _, _, history = scored
    for h in (0, 3600):
        r20 = _row(history, "20m", h)
        assert r20["p533_n_pairs"] == r20["n_pairs"]
        assert r20["p533_n_open"] == r20["n_open"]
        assert r20["p533_ssn_month"] == "2026-06"
        assert r20["p533_ssn"] == 119.4
        assert r20["p533_model_brier"] == pytest.approx(r20["brier"])
        n, n_open = r20["n_pairs"], r20["n_open"]
        assert r20["p533_brier"] == pytest.approx((0.16 * n_open + 0.36 * (n - n_open)) / n)
        r6 = _row(history, "6m", h)
        assert r6["p533_n_pairs"] == 0
        assert r6["p533_brier"] is None
        assert r6["clim_brier"] is not None
        assert r6["n_pairs"] > 0


@pytest.mark.parametrize("kwargs, extra, reason", [
    ({"binary_exists": lambda: False}, [], sb.P533_NOT_BUILT),
    ({"binary_exists": lambda: True}, ["--no-p533"], sb.P533_SKIPPED),
    ({"binary_exists": lambda: True,
      "ssn_lookup": lambda month, cache: (_ for _ in ()).throw(KeyError(month))},
     [], sb.P533_NO_SSN),
])
def test_p533_columns_empty_with_reason(day_case, tmp_path, kwargs, extra, reason):
    loader = functools.partial(sb.load_p533, **kwargs)
    code = run(day_case.surfaces, day_case.full, tmp_path, "--climatology-days", "1", *extra,
               loader=loader)
    assert code == 0
    history = pl.read_parquet(tmp_path / sb.HISTORY_NAME)
    assert history["p533_reason"].unique().to_list() == [reason]
    for col in ("p533_n_pairs", "p533_n_open", "p533_brier", "p533_log_loss",
                "p533_model_brier", "p533_brier_sum", "p533_ssn", "p533_ssn_month"):
        assert history[col].null_count() == history.height, col
    md = (tmp_path / sb.SUMMARY_MD).read_text()
    assert f"P.533: empty ({reason})." in md


def test_load_p533_with_a_binary_uses_the_ssn_lookup(tmp_path):
    base = sb.load_p533(D, tmp_path, skip=False, workers=2, binary_exists=lambda: True,
                        ssn_lookup=lambda month, cache: ("2026-05", 128.7))
    assert base.reason is None and base.model is not None
    assert (base.ssn_month, base.ssn) == ("2026-05", 128.7)


# --- AC2 ---------------------------------------------------------------------


def test_target_day_attribution_uses_previous_day_surfaces(day_case, tmp_path):
    empty = sb.Baseline(reason="x")
    slots = sb.read_day_slots(day_case.surfaces, D)
    rows = sb.score_day(slots, day_case.labels, empty, empty, day=D, scored_at=NOW,
                        spot_files=1)
    assert _row(rows, "20m", 0)["n_windows"] == 96
    assert _row(rows, "20m", 3600)["n_windows"] == 92
    more = tmp_path / "surfaces"
    shutil.copytree(day_case.surfaces, more)
    write_surfaces(more, day_case.cells, D0 - 4 * Q, 4, [0, 3600], _const(70))
    slots2 = sb.read_day_slots(more, D)
    rows2 = sb.score_day(slots2, day_case.labels, empty, empty, day=D, scored_at=NOW,
                         spot_files=1)
    assert _row(rows2, "20m", 3600)["n_windows"] == 96
    for band in BANDS:
        a, b = _row(rows, band, 0), _row(rows2, band, 0)
        assert (a["n_windows"], a["n_slots"], a["n_pairs"]) == \
            (b["n_windows"], b["n_slots"], b["n_pairs"])


# --- AC3 ---------------------------------------------------------------------


def test_unlabeled_slot_is_unscored_not_closed(day_case, tmp_path):
    used = set(day_case.tx) | set(day_case.rx)
    every = [a + b for a in "ABCDEFGHIJKLMNOPQR" for b in "ABCDEFGHIJKLMNOPQR"]
    lonely = next(f for f in every if f not in used)
    cells = day_case.cells + [(lonely, lonely, "20m")]

    def pct(k, j, vf):
        return 100 if k == len(cells) - 1 else 70

    extra = write_surfaces(tmp_path / "s", cells, D0, 96, [0, 3600], pct)
    empty = sb.Baseline(reason="x")
    base = sb.score_day(sb.read_day_slots(day_case.surfaces, D), day_case.labels, empty,
                        empty, day=D, scored_at=NOW, spot_files=1)
    more = sb.score_day(sb.read_day_slots(extra, D), day_case.labels, empty, empty, day=D,
                        scored_at=NOW, spot_files=1)
    for h, windows in ((0, 96), (3600, 92)):
        a, b = _row(base, "20m", h), _row(more, "20m", h)
        assert b["n_slots"] == a["n_slots"] + windows
        for col in ("n_labeled", "n_pairs", "n_open", "brier", "log_loss", "brier_sum"):
            assert a[col] == b[col], col


# --- AC4 ---------------------------------------------------------------------


def test_labels_use_padded_spot_window(day_case):
    labels, n_files = sb.label_day(day_case.thin, D, BANDS)
    spots, _ = read_spot_files(day_case.thin, D0 - timedelta(minutes=30),
                               D0 + timedelta(days=1, minutes=30), BANDS)
    expected = live_labels(spots, BANDS).filter(
        (pl.col("window_start") >= D0) & (pl.col("window_start") < D0 + timedelta(days=1)))
    keys = ["window_start", "tx_field", "rx_field", "band"]
    assert labels.height == expected.height
    assert labels.sort(keys).equals(expected.sort(keys))
    exact_spots, _ = read_spot_files(day_case.thin, D0, D0 + timedelta(days=1), BANDS)
    exact = live_labels(exact_spots, BANDS).filter(
        (pl.col("window_start") >= D0) & (pl.col("window_start") < D0 + timedelta(days=1)))
    extra = labels.select(keys).join(exact.select(keys), on=keys, how="anti")
    assert extra.height > 0
    edge = {"00:00", "00:15", "23:30", "23:45"}
    assert {t.strftime("%H:%M") for t in extra["window_start"].to_list()} <= edge


# --- AC6 ---------------------------------------------------------------------


def _sixty_per_band(day_case):
    return [c for b in BANDS for c in [x for x in day_case.cells if x[2] == b][:60]]


def test_abstentions_lower_coverage_and_stay_out_of_scores(day_case, tmp_path):
    cells = _sixty_per_band(day_case)
    with_null = write_surfaces(tmp_path / "null", cells, D0, 96, [0, 3600],
                               lambda k, j, vf: None if k % 5 == 0 else 70)
    kept = [c for k, c in enumerate(cells) if k % 5 != 0]
    without = write_surfaces(tmp_path / "kept", kept, D0, 96, [0, 3600], _const(70))
    assert run(with_null, day_case.full, tmp_path / "b1", "--climatology-days", "1") == 0
    assert run(without, day_case.full, tmp_path / "b2", "--climatology-days", "1") == 0
    h1 = pl.read_parquet(tmp_path / "b1" / sb.HISTORY_NAME)
    h2 = pl.read_parquet(tmp_path / "b2" / sb.HISTORY_NAME)
    assert h1["coverage"].to_list() == [0.8] * h1.height
    for band in BANDS:
        for h in (0, 3600):
            a, b = _row(h1, band, h), _row(h2, band, h)
            assert a["n_pairs"] == b["n_pairs"]
            assert a["brier"] == pytest.approx(b["brier"], rel=1e-12)
            assert a["log_loss"] == pytest.approx(b["log_loss"], rel=1e-12)
            assert a["n_null_slots"] == a["n_slots"] // 5
    md = (tmp_path / "b1" / sb.SUMMARY_MD).read_text()
    assert "80.0%" in md
    doc = json.loads((tmp_path / "b1" / sb.SUMMARY_JSON).read_text())
    assert {r["coverage"] for r in doc["windows"]["7d"]["rows"]} == {0.8}


def test_abstained_surface_counts_as_null_slots(day_case, tmp_path):
    cells = day_case.cells
    abstain_at = D0 + 40 * Q
    d = write_surfaces(tmp_path / "s", cells, D0, 96, [0, 3600],
                       lambda k, j, vf: None if vf == abstain_at else 70)
    empty = sb.Baseline(reason="x")
    rows = sb.score_day(sb.read_day_slots(d, D), day_case.labels, empty, empty, day=D,
                        scored_at=NOW, spot_files=1)
    per_band = len(cells) // len(BANDS)
    for band in BANDS:
        r = _row(rows, band, 0)
        assert r["n_null_slots"] == per_band
        assert r["n_slots"] == 96 * per_band
        assert r["coverage"] == pytest.approx(95 / 96)


# --- AC7, AC8 ----------------------------------------------------------------


def test_rescore_replaces_day_rows_without_duplicates(day_case, tmp_path, capsys):
    surfaces = tmp_path / "surfaces"
    shutil.copytree(day_case.surfaces, surfaces)
    prev = D - timedelta(days=1)
    write_surfaces(surfaces, day_case.cells, D0 - timedelta(days=1), 96, [0, 3600], _const(70))
    out = tmp_path / "board"
    argv = ["--surfaces-dir", str(surfaces), "--spots-dir", str(day_case.full),
            "--out-dir", str(out), "--day", prev.isoformat(), "--climatology-days", "2"]
    assert sb.main(argv, clock=lambda: NOW, p533_loader=fake_p533) == 0
    assert run(surfaces, day_case.cut, out, "--climatology-days", "2") == 0
    first = pl.read_parquet(out / sb.HISTORY_NAME)
    capsys.readouterr()
    assert run(surfaces, day_case.full, out, "--climatology-days", "2") == 0
    first_line = capsys.readouterr().out.splitlines()[0]
    second = pl.read_parquet(out / sb.HISTORY_NAME)
    n_day = first.filter(pl.col("day") == D).height
    assert first_line == f"scored: {D.isoformat()} ({n_day} rows; replaced {n_day})"
    assert second.height == first.height
    assert second.select(ROW_KEY).is_unique().all()
    assert second.filter(pl.col("day") == prev).equals(first.filter(pl.col("day") == prev))
    for band in BANDS:
        old = _row(first.filter(pl.col("day") == D), band, 0)
        new = _row(second.filter(pl.col("day") == D), band, 0)
        assert new["n_pairs"] > old["n_pairs"]


def test_rescore_with_less_data_is_refused(day_case, tmp_path, capsys):
    out = tmp_path / "board"
    assert run(day_case.surfaces, day_case.full, out, "--climatology-days", "1") == 0
    before = (out / sb.HISTORY_NAME).read_bytes()
    stored = pl.read_parquet(out / sb.HISTORY_NAME)
    capsys.readouterr()
    assert run(day_case.surfaces, day_case.cut, out, "--climatology-days", "1") == 1
    err = capsys.readouterr().err
    n_surf = stored["day_surfaces"][0]
    old_files = stored["spot_files"][0]
    new_files = sb.label_day(day_case.cut, D, BANDS)[1]
    assert err.strip() == (
        f"failed: {D.isoformat()} was scored from {n_surf} surfaces and {old_files} spot "
        f"files; this run found {n_surf} surfaces and {new_files} spot files. History "
        f"unchanged. Pass --allow-less-data to replace it."
    )
    assert (out / sb.HISTORY_NAME).read_bytes() == before
    assert run(day_case.surfaces, day_case.cut, out, "--climatology-days", "1",
               "--allow-less-data") == 0
    after = pl.read_parquet(out / sb.HISTORY_NAME)
    assert after.height == stored.height
    assert after["spot_files"].unique().to_list() == [new_files]


def test_no_surfaces_or_no_spots_fails_without_writing(day_case, tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    out = tmp_path / "board"
    assert run(empty, day_case.full, out) == 1
    assert capsys.readouterr().err.startswith(
        "failed: no surfaces with valid_from from 2026-06-18T00:00:00Z to "
        "2026-06-19T23:45:00Z in ")
    assert sorted(p.name for p in out.iterdir()) == [sb.LOCK_NAME]
    out2 = tmp_path / "board2"
    assert run(day_case.surfaces, empty, out2) == 1
    assert "failed: no spot files for 2026-06-19" in capsys.readouterr().err
    assert sorted(p.name for p in out2.iterdir()) == [sb.LOCK_NAME]


# --- AC9 ---------------------------------------------------------------------


def test_model_versions_never_share_a_row(day_case, tmp_path):
    d = tmp_path / "s"
    write_surfaces(d, day_case.cells, D0, 48, [0, 3600], _const(70), model=MODEL)
    write_surfaces(d, day_case.cells, D0 + 48 * Q, 48, [0, 3600], _const(70), model=MODEL_B)
    out = tmp_path / "board"
    assert run(d, day_case.full, out, "--climatology-days", "1") == 0
    mixed = pl.read_parquet(out / sb.HISTORY_NAME)
    single = sb.score_day(sb.read_day_slots(day_case.surfaces, D), day_case.labels,
                          sb.Baseline(reason="x"), sb.Baseline(reason="x"), day=D,
                          scored_at=NOW, spot_files=1)
    for band in BANDS:
        for h in (0, 3600):
            a, b = _row(mixed, band, h, MODEL), _row(mixed, band, h, MODEL_B)
            s = _row(single, band, h)
            assert a["n_slots"] + b["n_slots"] == s["n_slots"]
            assert a["n_pairs"] + b["n_pairs"] == s["n_pairs"]
    md = (out / sb.SUMMARY_MD).read_text()
    assert md.count(f"### {MODEL[0]} {MODEL[1]}, trained through {MODEL[2]}") == 2
    assert md.count(f"### {MODEL_B[0]} {MODEL_B[1]}, trained through {MODEL_B[2]}") == 2
    doc = json.loads((out / sb.SUMMARY_JSON).read_text())
    versions = {r["model_version"] for r in doc["windows"]["7d"]["rows"]}
    assert versions == {MODEL[1], MODEL_B[1]}


# --- AC10, AC11 --------------------------------------------------------------


def test_climatology_fits_only_on_days_before(day_case, tmp_path):
    out = tmp_path / "board"
    poison = pl.DataFrame({
        "tx_field": [c[0] for c in day_case.cells], "rx_field": [c[1] for c in day_case.cells],
        "band": [c[2] for c in day_case.cells],
        "hour_of_day": pl.Series([0] * len(day_case.cells), dtype=pl.Int8),
        "n": pl.Series([10_000] * len(day_case.cells), dtype=pl.Int64),
        "n_open": pl.Series([10_000] * len(day_case.cells), dtype=pl.Int64),
    })
    sb.counts_path(out, D).parent.mkdir(parents=True)
    poison.write_parquet(sb.counts_path(out, D))
    assert run(day_case.surfaces, day_case.full, out) == 0
    history = pl.read_parquet(out / sb.HISTORY_NAME)
    clim = ClimatologyModel().fit(day_case.earlier)
    exp = day_case.labels.filter(pl.col("band") == "20m")
    p = clim.predict(exp.select("window_start", "tx_field", "rx_field", "band"))["p_open"]
    y = exp["open"].cast(pl.Float64)
    r = _row(history, "20m", 0)
    assert r["clim_brier"] == pytest.approx(float(((p - y) ** 2).mean()), rel=1e-9)
    assert r["clim_fit_days"] == 3
    assert r["clim_fit_rows"] == day_case.earlier.height
    # The run rewrote D's own count file from D's labels.
    assert pl.read_parquet(sb.counts_path(out, D)).equals(sb.label_counts(day_case.labels))


def test_label_counts_are_backfilled_from_spots(day_case, tmp_path):
    out = tmp_path / "board"
    assert run(day_case.surfaces, day_case.full, out, "--climatology-days", "3") == 0
    for k in (1, 2, 3):
        d = D - timedelta(days=k)
        stored = pl.read_parquet(sb.counts_path(out, d))
        assert stored.equals(sb.label_counts(sb.label_day(day_case.full, d, BANDS)[0]))
    # A stored count file is used as it is, not recomputed.
    d1 = sb.counts_path(out, D - timedelta(days=1))
    pl.read_parquet(d1).head(1).write_parquet(d1)
    base, _ = sb.load_climatology(out, day_case.full, D, BANDS, 1)
    assert base.fit_rows == int(pl.read_parquet(d1)["n"].sum())


def test_climatology_empty_without_history(day_case, tmp_path):
    out = tmp_path / "board"
    assert run(day_case.surfaces, day_case.from_day, out, "--climatology-days", "1") == 0
    history = pl.read_parquet(out / sb.HISTORY_NAME)
    for col in ("clim_brier_sum", "clim_log_loss_sum", "clim_brier", "clim_log_loss"):
        assert history[col].null_count() == history.height
    assert history["clim_reason"].unique().to_list() == [sb.CLIM_NO_HISTORY]
    md = (out / sb.SUMMARY_MD).read_text()
    assert "Climatology: empty (no label history before the day)." in md


# --- AC15 --------------------------------------------------------------------


def test_log_loss_clips_to_cqdx_range():
    frame = pl.DataFrame({
        "tx_field": ["FN", "JO"], "rx_field": ["JO", "FN"], "band": ["20m", "20m"],
        "h0": pl.Series([0, 100], dtype=pl.Int16),
    })
    slots = sb.DaySlots(day=D, surfaces=[sb.SurfaceSlots(MODEL, D0, (0,), frame)], n_read=1)
    labels = pl.DataFrame({
        "window_start": pl.Series([D0, D0], dtype=pl.Datetime("us", "UTC")),
        "tx_field": ["FN", "JO"], "rx_field": ["JO", "FN"], "band": ["20m", "20m"],
        "open": [True, False],
    })
    empty = sb.Baseline(reason="x")
    r = sb.score_day(slots, labels, empty, empty, day=D, scored_at=NOW,
                     spot_files=1).row(0, named=True)
    assert r["log_loss_sum"] == pytest.approx(-2 * math.log(0.005))
    assert r["brier_sum"] == pytest.approx(2.0)


# --- AC18 --------------------------------------------------------------------


def test_invalid_and_misnamed_surfaces_are_skipped(day_case, tmp_path):
    d = tmp_path / "s"
    cells = day_case.cells[:10]
    write_surfaces(d, cells, D0, 4, [0], _const(70))
    (d / surface_name(D0 + 4 * Q)).write_bytes(b"not gzip")
    misnamed = write_surfaces(tmp_path / "m", cells, D0 + 6 * Q, 1, [0], _const(70))
    (misnamed / surface_name(D0 + 6 * Q)).rename(d / surface_name(D0 + 5 * Q))
    other = ("other", "1", "2026-01-01")
    write_surfaces(tmp_path / "o", cells, D0 + 7 * Q, 1, [0], _const(70), model=other)
    shutil.copy(tmp_path / "o" / surface_name(D0 + 7 * Q), d / "latest.json.gz")
    write_surfaces(d / "replay", cells, D0 + 8 * Q, 1, [0], _const(70), model=other)
    write_surfaces(d, cells, D0 - timedelta(days=1, minutes=15), 1, [0], _const(70),
                   model=other)
    slots = sb.read_day_slots(d, D)
    assert slots.n_read == 4
    assert slots.n_invalid == 2
    assert {s.model for s in slots.surfaces} == {MODEL}


def test_unaligned_horizon_is_not_scored(day_case, tmp_path, capsys):
    d = write_surfaces(tmp_path / "s", day_case.cells, D0, 96, [0, 1234], _const(70))
    out = tmp_path / "board"
    assert run(d, day_case.full, out, "--climatology-days", "1") == 0
    lines = capsys.readouterr().out.splitlines()
    assert "  warning: horizon 1234 s is not a multiple of 900 s; not scored" in lines
    history = pl.read_parquet(out / sb.HISTORY_NAME)
    assert history["horizon_s"].unique().to_list() == [0]


# --- AC19 --------------------------------------------------------------------


@pytest.mark.parametrize("change", [
    "missing", "bad-day", "not-over", "clim-days", "workers",
])
def test_cli_usage_errors_exit_64(day_case, tmp_path, change):
    argv = ["--surfaces-dir", str(day_case.surfaces), "--spots-dir", str(day_case.full),
            "--out-dir", str(tmp_path / "b"), "--day", D.isoformat()]
    now = NOW
    if change == "missing":
        argv = argv[2:]
    elif change == "bad-day":
        argv[-1] = "2026-6-19"
    elif change == "not-over":
        now = D0 + timedelta(days=1, minutes=29)
    elif change == "clim-days":
        argv += ["--climatology-days", "0"]
    elif change == "workers":
        argv += ["--p533-workers", "0"]
    with pytest.raises(SystemExit) as exc:
        sb.main(argv, clock=lambda: now, p533_loader=fake_p533)
    assert exc.value.code == 64
    assert not (tmp_path / "b").exists()


def test_cli_busy_exits_75_without_writing(day_case, tmp_path, capsys):
    out = tmp_path / "board"
    out.mkdir()
    lock = out / sb.LOCK_NAME
    with open(lock, "a") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        before = {p.name: p.read_bytes() for p in out.iterdir()}
        assert run(day_case.surfaces, day_case.full, out) == 75
        after = {p.name: p.read_bytes() for p in out.iterdir()}
    assert before == after
    assert capsys.readouterr().out.strip() == (
        f"busy: another scoreboard run holds {lock}; nothing was read or written")


def test_cli_input_errors_exit_1(day_case, tmp_path, capsys):
    spots = tmp_path / "spots"
    shutil.copytree(day_case.full, spots)
    (spots / "pskreporter-2026-06-19T12.parquet").write_bytes(b"not parquet")
    assert run(day_case.surfaces, spots, tmp_path / "b1", "--climatology-days", "1") == 1
    err = capsys.readouterr().err
    assert err.startswith("failed: spot file pskreporter-2026-06-19T12.parquet")
    assert not (tmp_path / "b1" / sb.HISTORY_NAME).exists()
    out = tmp_path / "b2"
    out.mkdir()
    pl.DataFrame({"schema_version": pl.Series([2], dtype=pl.Int32)}).write_parquet(
        out / sb.HISTORY_NAME)
    assert run(day_case.surfaces, day_case.full, out, "--climatology-days", "1") == 1
    assert "schema_version" in capsys.readouterr().err


# --- AC5, AC16, AC17: summaries ------------------------------------------------


def _hist_row(day, band="20m", h=0, n=0, n_open=0, brier=0.1, clim=0.2, p533=0.3,
              model=MODEL):
    row = {c: None for c in sb.HISTORY_SCHEMA}
    row.update(
        day=day, model_id=model[0], model_version=model[1], trained_through=model[2],
        band=band, horizon_s=h, n_surfaces=96, n_windows=96, n_slots=n + n // 4,
        n_null_slots=n // 4, coverage=None, n_labeled=n, n_pairs=n, n_open=n_open,
        brier_sum=brier * n, log_loss_sum=3 * brier * n,
        clim_brier_sum=clim * n, clim_log_loss_sum=3 * clim * n, clim_fit_days=28,
        clim_fit_rows=1, p533_n_pairs=n, p533_n_open=n_open, p533_model_brier_sum=brier * n,
        p533_model_log_loss_sum=3 * brier * n, p533_brier_sum=p533 * n,
        p533_log_loss_sum=3 * p533 * n, p533_ssn=119.4, p533_ssn_month="2026-06",
        day_surfaces=96, day_surfaces_invalid=0, spot_files=26, day_labels=n,
        scored_at=NOW, schema_version=1,
    )
    return row


def _history(rows):
    return sb.sort_history(pl.DataFrame(rows, schema=sb.HISTORY_SCHEMA))


def _split(n, n_open):
    """Two days whose counts add to (n, n_open)."""
    a_n, a_open = n // 2, n_open // 2
    return [(D - timedelta(days=1), a_n, a_open), (D, n - a_n, n_open - a_open)]


def _md_row(md, band="20m"):
    rows = [line for line in md.splitlines() if line.startswith(f"| {band} | 0h |")]
    assert rows
    return rows


@pytest.mark.parametrize("counts", [(4_999, 2_500, 2_499), (5_000, 249, 4_751),
                                    (5_000, 4_751, 249)])
def test_thin_rows_show_counts_and_not_enough_data(counts):
    n, n_open, n_closed = counts
    history = _history([_hist_row(d, n=a, n_open=o) for d, a, o in _split(n, n_open)])
    doc = sb.summary_document(history)
    row = doc["windows"]["7d"]["rows"][0]
    assert (row["n_pairs"], row["n_open"], row["n_closed"]) == (n, n_open, n_closed)
    assert row["enough_data"] is False
    assert row["climatology"]["verdict"] == sb.NOT_ENOUGH
    assert row["p533"]["verdict"] == sb.NOT_ENOUGH
    md = sb.render_markdown(doc)
    for line in _md_row(md):
        assert "not enough data" in line
        assert f"{n:,}" in line and f"{n_open:,}" in line and f"{n_closed:,}" in line
        for mark in (sb.BETTER, sb.WORSE, sb.NO_CLEAR):
            assert mark not in line


def test_climatology_table_counts_come_from_compared_days():
    early = _hist_row(D - timedelta(days=1), n=6_000, n_open=3_000)
    early.update(clim_brier_sum=None, clim_log_loss_sum=None, clim_reason=sb.CLIM_NO_HISTORY)
    history = _history([early, _hist_row(D, n=8_000, n_open=2_000)])
    md = sb.render_markdown(sb.summary_document(history))
    sections = md.split("Model and climatology, same pairs:")[1:]
    assert len(sections) == 2  # 7-day and 30-day windows
    for section in sections:
        table = section.split("Model and P.533")[0]
        rows = [line for line in table.splitlines() if line.startswith("| 20m | 0h |")]
        assert len(rows) == 1
        assert rows[0].startswith("| 20m | 0h | 1 | 8,000 | 2,000 | 6,000 | 0.25 |"), rows[0]


@pytest.mark.parametrize("counts", [(5_000, 250, 4_750), (5_000, 4_750, 250)])
def test_rows_at_thresholds_get_a_mark(counts):
    n, n_open, _ = counts
    history = _history([_hist_row(d, n=a, n_open=o) for d, a, o in _split(n, n_open)])
    doc = sb.summary_document(history)
    row = doc["windows"]["7d"]["rows"][0]
    assert row["enough_data"] is True
    for block in ("climatology", "p533"):
        assert row[block]["verdict"] in (sb.BETTER, sb.WORSE, sb.NO_CLEAR)
    md = sb.render_markdown(doc)
    for line in _md_row(md):
        assert "not enough data" not in line


def test_summaries_pool_stored_sums_and_mark_by_interval():
    days = [D - timedelta(days=k) for k in range(40)]
    rows = [_hist_row(d, n=6_000 + 10 * k, n_open=3_000, brier=0.1, clim=0.2, p533=0.05)
            for k, d in enumerate(days)]
    history = _history(rows)
    doc = sb.summary_document(history)
    assert doc["last_day"] == D.isoformat()
    for name, span in (("7d", 7), ("30d", 30)):
        win = doc["windows"][name]
        assert win["first_day"] == (D - timedelta(days=span - 1)).isoformat()
        assert win["last_day"] == D.isoformat()
        used = [r for r in rows if r["day"] >= D - timedelta(days=span - 1)]
        row = win["rows"][0]
        n = sum(r["n_pairs"] for r in used)
        assert row["n_days"] == span
        assert row["n_pairs"] == n
        assert row["brier"] == pytest.approx(sum(r["brier_sum"] for r in used) / n)
        assert row["coverage"] == pytest.approx(
            1 - sum(r["n_null_slots"] for r in used) / sum(r["n_slots"] for r in used))
        assert row["climatology"]["verdict"] == sb.BETTER
        assert row["climatology"]["ci_high"] < 0
        assert row["p533"]["verdict"] == sb.WORSE
        assert row["p533"]["ci_low"] > 0
    assert doc["windows"]["7d"]["warnings"] == [
        "7 UTC days with scores (fewer than 14). The intervals are unreliable."]
    assert doc["windows"]["30d"]["warnings"] == []
    md = sb.render_markdown(doc)
    assert "better, -50.0% [-50.0%, -50.0%]" in md
    # Equal model and baseline: an interval around zero.
    same = _history([_hist_row(d, n=6_000, n_open=3_000, brier=0.1 + 0.01 * (k % 2),
                               clim=0.1 + 0.01 * ((k + 1) % 2), p533=0.1)
                     for k, d in enumerate(days)])
    block = sb.summary_document(same)["windows"]["30d"]["rows"][0]["climatology"]
    assert block["verdict"] == sb.NO_CLEAR


def test_one_day_window_is_marked_one_day_only():
    doc = sb.summary_document(_history([_hist_row(D, n=6_000, n_open=3_000)]))
    row = doc["windows"]["7d"]["rows"][0]
    assert row["climatology"]["verdict"] == sb.ONE_DAY
    assert row["p533"]["verdict"] == sb.ONE_DAY
    md = sb.render_markdown(doc)
    for mark in (sb.BETTER, sb.WORSE, sb.NO_CLEAR):
        assert mark not in "\n".join(_md_row(md))


def test_summaries_are_deterministic(scored, tmp_path):
    _, _, out, history = scored
    first_json = (out / sb.SUMMARY_JSON).read_bytes()
    first_md = (out / sb.SUMMARY_MD).read_bytes()
    sb.write_summaries(tmp_path, pl.read_parquet(out / sb.HISTORY_NAME))
    assert (tmp_path / sb.SUMMARY_JSON).read_bytes() == first_json
    assert (tmp_path / sb.SUMMARY_MD).read_bytes() == first_md


def test_summary_states_population_weights_and_clip(scored):
    _, _, out, _ = scored
    doc = json.loads((out / sb.SUMMARY_JSON).read_text())
    assert doc["schema"] == sb.SUMMARY_SCHEMA
    assert doc["population"] == sb.POPULATION
    assert doc["weights"] == sb.WEIGHTS
    assert doc["log_loss_clip"] == [0.005, 0.995]
    assert doc["thin_rule"] == {"min_pairs": 5_000, "min_open": 250, "min_closed": 250}
    assert set(doc["windows"]) == {"7d", "30d"}
    md = (out / sb.SUMMARY_MD).read_text()
    first_table = md.index("| band |")
    assert md.index(sb.POPULATION) < first_table
    assert md.index(sb.WEIGHTS) < first_table
