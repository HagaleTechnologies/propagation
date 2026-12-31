"""`python -m propagation.serving.score` (PRO-29 AC1, AC4, AC5, AC9-AC11, AC13)."""
from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import polars as pl
import pytest

import propagation.serving.score as score_mod
from propagation.contract import Problem, ProblemKind, read_document, validate
from propagation.data.spaceweather import FeedStatus, LiveSpaceWeather
from propagation.serving.score import active_cells, live_labels, main, read_spot_files, score
from tests.serving.conftest import BANDS, VALID_FROM

REPO = Path(__file__).resolve().parents[2]
NOW_ARG = "2026-01-20T12:07:00Z"
KEY = ["tx_field", "rx_field", "band"]
sys.path.insert(0, str(REPO / "scripts"))
import bench_score  # noqa: E402


def _args(case, spots_dir, out, space_weather=None, bundle=None) -> list[str]:
    return [
        "--bundle", str(bundle or case.bundle_dir), "--spots-dir", str(spots_dir),
        "--space-weather", str(space_weather or case.space_weather_path), "--out", str(out), "--now", NOW_ARG,
    ]


def _all_slots(document) -> list:
    return [v for row in document["columns"]["p_open_pct"] for v in row]


def test_one_command_writes_a_valid_surface(live_case, tmp_path):
    out = tmp_path / "surface.json"
    proc = subprocess.run(
        [sys.executable, "-m", "propagation.serving.score", *_args(live_case, live_case.spots_dir, out)],
        capture_output=True, text=True, cwd=REPO, env=dict(os.environ), check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "RuntimeWarning" not in proc.stderr
    assert proc.stdout.startswith(f"scored: {out}\n")
    now = datetime(2026, 1, 20, 12, 7, tzinfo=timezone.utc)
    document = read_document(out)
    assert validate(document, now) == []
    assert document["valid_from"] == "2026-01-20T12:00:00Z"
    assert document["valid_until"] == "2026-01-20T12:30:00Z"
    assert document["generated_at"] == "2026-01-20T12:07:00Z"
    assert document["model"] == live_case.bundle.model_ref
    assert document["horizons_s"] == live_case.bundle.horizons_s == [0, 10800]
    columns = document["columns"]
    assert document["n_cells"] > 0
    assert set(columns["band"]) <= set(live_case.bundle.bands)
    cells = pl.DataFrame({k: columns[k] for k in KEY})
    assert columns["confidence"] == live_case.bundle.assign_confidence(cells)["confidence"].to_list()
    assert all(isinstance(v, int) for v in _all_slots(document))
    assert document["inputs"]["abstained"] is False


def test_stale_spots_abstain(live_case, tmp_path, capsys):
    stale_dir = tmp_path / "spots_stale"
    bench_score.write_hourly_spot_files(
        live_case.spots.filter(pl.col("ts") <= live_case.now - timedelta(minutes=90)), stale_dir,
    )
    out = tmp_path / "abst.json"
    assert main(_args(live_case, stale_dir, out)) == 2
    printed = capsys.readouterr().out
    assert printed.startswith(f"abstained: {out}\n")
    assert "every p_open_pct is null: abstained on spots" in printed
    assert "  spots            too_old" in printed
    document = read_document(out)
    assert validate(document, live_case.now) == []
    assert document["n_cells"] > 0
    assert all(v is None for v in _all_slots(document))
    assert len(document["columns"]["confidence"]) == document["n_cells"]
    inputs = document["inputs"]
    assert inputs["abstained"] is True
    assert inputs["abstained_on"] == ["spots"]
    assert inputs["spots"]["status"] == "too_old"
    assert inputs["spots"]["age_s"] >= 5400
    assert inputs["null_features"] is None


def _new_rx_field(spots: pl.DataFrame) -> str:
    """A Maidenhead field no receiver in `spots` is in."""
    used = set(spots["de_grid"].str.slice(0, 2).unique().to_list())
    letters = "ABCDEFGHIJKLMNOPQR"
    return next(a + b for a in reversed(letters) for b in reversed(letters) if a + b not in used)


def _crafted_future_monitor(spots: pl.DataFrame, field: str) -> pl.DataFrame:
    """One spot at 12:20 by a receiver in a new field, hearing a 20m
    transmitter that has a spot in the 12:00 window."""
    base = spots.filter(
        (pl.col("band") == "20m") & (pl.col("ts") >= VALID_FROM)
        & (pl.col("ts") < VALID_FROM + timedelta(minutes=15))
    ).head(1)
    assert base.height == 1
    return base.with_columns(
        pl.lit(datetime(2026, 1, 20, 12, 20, tzinfo=timezone.utc)).cast(pl.Datetime("us", "UTC")).alias("ts"),
        pl.lit(f"{field}1MON").alias("de_call"),
        pl.lit(f"{field}55").alias("de_grid"),
    )


def test_rows_after_now_are_ignored(live_case, tmp_path, capsys):
    new_field = _new_rx_field(live_case.spots)
    crafted = _crafted_future_monitor(live_case.spots, new_field)
    future_dir = tmp_path / "spots_future"
    bench_score.write_hourly_spot_files(pl.concat([live_case.spots, crafted]).sort("ts"), future_dir)
    assert any(
        p.name == "pskreporter-2026-01-20T15.parquet" for p in future_dir.iterdir()
    ), "the extra hours are on disk"

    cut_out, future_out = tmp_path / "cut.json", tmp_path / "future.json"
    assert main(_args(live_case, live_case.spots_dir, cut_out)) == 0
    assert main(_args(live_case, future_dir, future_out)) == 0
    capsys.readouterr()
    cut, future = read_document(cut_out), read_document(future_out)
    for column in (*KEY, "p_open_pct", "confidence"):
        assert cut["columns"][column] == future["columns"][column], column
    assert new_field not in future["columns"]["rx_field"]

    # Raw probabilities: score() itself drops the rows after now.
    every = pl.concat([live_case.spots, crafted])
    cut_spots = live_case.spots.filter(pl.col("ts") <= live_case.now)
    p_cut = score(live_case.bundle, cut_spots, live_case.space_weather, live_case.now).probabilities
    p_every = score(live_case.bundle, every, live_case.space_weather, live_case.now).probabilities
    assert p_cut.equals(p_every)

    # Guard: without the time filter the crafted spot adds cells, so this test can fail.
    unfiltered = active_cells(live_labels(every, BANDS), VALID_FROM)
    assert new_field in unfiltered["rx_field"].to_list()
    assert unfiltered.height > p_cut.height


def test_shuffled_spot_rows_give_an_identical_file(live_case, tmp_path, capsys):
    shuffled_dir = tmp_path / "spots_shuffled"
    shuffled_dir.mkdir()
    for path in sorted(live_case.spots_dir.iterdir()):
        pl.read_parquet(path).sample(fraction=1.0, shuffle=True, seed=7).write_parquet(shuffled_dir / path.name)
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    assert main(_args(live_case, live_case.spots_dir, a)) == 0
    assert main(_args(live_case, shuffled_dir, b)) == 0
    capsys.readouterr()
    assert a.read_bytes() == b.read_bytes()


def test_no_spots_writes_an_empty_abstaining_surface(live_case, tmp_path, capsys):
    empty = tmp_path / "empty_spots"
    empty.mkdir()
    out = tmp_path / "empty.json"
    assert main(_args(live_case, empty, out)) == 2
    assert "abstained on spots" in capsys.readouterr().out
    document = read_document(out)
    assert validate(document, live_case.now) == []
    assert document["n_cells"] == 0
    assert document["inputs"]["spots"]["status"] == "missing"
    assert document["inputs"]["spots"]["files"] == 0
    assert document["inputs"]["abstained_on"] == ["spots"]


def test_bad_bundle_exits_1_and_writes_nothing(live_case, tmp_path, capsys):
    out = tmp_path / "x.json"
    assert main(_args(live_case, live_case.spots_dir, out, bundle=tmp_path / "nope")) == 1
    err = capsys.readouterr().err
    assert err.startswith(f"failed: bundle {tmp_path / 'nope'}: manifest.json: missing")
    assert not out.exists()


def test_space_weather_missing_a_column_exits_1(live_case, tmp_path, capsys):
    bad = tmp_path / "omni_no_dst.parquet"
    live_case.space_weather.drop("dst").write_parquet(bad)
    out = tmp_path / "x.json"
    assert main(_args(live_case, live_case.spots_dir, out, space_weather=bad)) == 1
    assert capsys.readouterr().err == f"failed: space weather {bad}: missing columns ['dst']\n"
    assert not out.exists()


def test_contract_problem_exits_1_and_writes_nothing(live_case, tmp_path, capsys, monkeypatch):
    problem = Problem(ProblemKind.SCHEMA, "/n_cells", "planted problem")
    monkeypatch.setattr(score_mod, "validate", lambda document, now=None: [problem])
    out = tmp_path / "x.json"
    assert main(_args(live_case, live_case.spots_dir, out)) == 1
    err = capsys.readouterr().err
    assert err.startswith("failed: the surface breaks the contract (1 problems)\n")
    assert "planted problem" in err
    assert not out.exists()
    assert list(tmp_path.iterdir()) == []  # no temporary file left behind either


def test_bad_now_exits_64(live_case, tmp_path, capsys):
    args = _args(live_case, live_case.spots_dir, tmp_path / "x.json")
    args[args.index("--now") + 1] = "2026-01-20T12:07:00"  # no offset
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 64
    assert "--now needs a UTC offset" in capsys.readouterr().err


def test_gz_output_is_gzip(live_case, tmp_path, capsys):
    out = tmp_path / "surface.json.gz"
    assert main(_args(live_case, live_case.spots_dir, out)) == 0
    capsys.readouterr()
    raw = out.read_bytes()
    assert raw[:2] == b"\x1f\x8b"
    document = read_document(out)
    assert json.loads(gzip.decompress(raw)) == document
    assert validate(document, live_case.now) == []


def test_live_space_weather_records_feed_errors(live_case, tmp_path, capsys, monkeypatch):
    frame = live_case.space_weather.filter(pl.col("time") <= datetime(2026, 1, 20, 11, tzinfo=timezone.utc))
    frame = frame.with_columns(pl.lit(None, dtype=pl.Float64).alias("dst"))
    newest = datetime(2026, 1, 20, 11, tzinfo=timezone.utc)
    feeds = {
        col: FeedStatus(url=f"https://example.invalid/{col}", ok=True, newest=newest, error=None)
        for col in ("kp", "f107", "bz_gsm", "solar_wind_speed")
    }
    feeds["dst"] = FeedStatus(url="https://example.invalid/dst", ok=False, newest=None,
                              error="HTTPStatusError: 503 Service Unavailable")
    calls = []

    def fake_fetch(as_of):
        calls.append(as_of)
        return LiveSpaceWeather(as_of=as_of, frame=frame, feeds=feeds)

    monkeypatch.setattr(score_mod, "fetch_swpc_live", fake_fetch)
    out = tmp_path / "live.json"
    assert main(_args(live_case, live_case.spots_dir, out, space_weather="live")) == 0
    printed = capsys.readouterr().out
    assert calls == [datetime(2026, 1, 20, 12, 7, tzinfo=timezone.utc)]
    inputs = read_document(out)["inputs"]
    assert inputs["dst"]["status"] == "missing"
    assert inputs["dst"]["error"] == "HTTPStatusError: 503 Service Unavailable"
    assert "dst_now" in inputs["null_features"]
    for name in ("kp", "f107", "bz_gsm", "solar_wind_speed"):
        assert inputs[name]["filled_hours"] == 0, name
    assert "error: HTTPStatusError: 503 Service Unavailable" in printed


def test_summary_prints_filled_hours_only_when_the_fill_ran(live_case, tmp_path, capsys):
    # The live grid at 12:07 ends at 11:00; with solar wind and Dst 2 hours
    # late (newest 09:00) the fill writes the 10:00 hour, the newest hour
    # available at valid_from 12:00.
    current = live_case.space_weather.filter(pl.col("time") <= datetime(2026, 1, 20, 11, tzinfo=timezone.utc))
    hourly = ("bz_gsm", "solar_wind_speed", "dst")
    lagged = current.with_columns(
        [
            pl.when(pl.col("time") > datetime(2026, 1, 20, 9, tzinfo=timezone.utc)).then(None)
            .otherwise(pl.col(c)).alias(c)
            for c in hourly
        ]
    )
    printed = {}
    for label, frame in (("current", current), ("lagged", lagged)):
        path = tmp_path / f"sw_{label}.parquet"
        frame.write_parquet(path)
        out = tmp_path / f"{label}.json"
        assert main(_args(live_case, live_case.spots_dir, out, space_weather=path)) == 0
        printed[label] = capsys.readouterr().out
    def input_rows(text: str) -> dict[str, str]:
        # The input table only: the first line names the output path, which
        # can itself contain "filled".
        return {
            line.split()[0]: line for line in text.splitlines()[1:]
            if line.split()[:1] and line.split()[0] in score_mod.INPUT_ORDER
        }

    current_rows, lagged_rows = input_rows(printed["current"]), input_rows(printed["lagged"])
    assert set(current_rows) == set(lagged_rows) == set(score_mod.INPUT_ORDER)
    assert not any("filled" in line for line in current_rows.values())
    for name, line in lagged_rows.items():
        if name in hourly:
            assert line.rstrip().endswith("filled 1 h"), line
        else:
            assert "filled" not in line, line


def test_example_inputs_block_matches_scorer(live_case):
    example = json.loads((REPO / "contracts" / "examples" / "live-inputs.json").read_text())
    spots, n_files = read_spot_files(live_case.spots_dir, VALID_FROM - timedelta(hours=24, minutes=30),
                                     live_case.now, BANDS)
    written = score(live_case.bundle, spots, live_case.space_weather, live_case.now, spot_files=n_files)
    ours, theirs = written.document["inputs"], example["inputs"]
    assert list(theirs) == list(ours)
    for name in score_mod.INPUT_ORDER:
        assert list(theirs[name]) == list(ours[name]), name
    assert validate(example) == []


def test_space_weather_with_repeated_hours_exits_1(live_case, tmp_path, capsys):
    bad = tmp_path / "omni_repeated.parquet"
    pl.concat([live_case.space_weather, live_case.space_weather.tail(3)]).write_parquet(bad)
    out = tmp_path / "x.json"
    assert main(_args(live_case, live_case.spots_dir, out, space_weather=bad)) == 1
    assert capsys.readouterr().err.startswith(f"failed: space weather {bad}: repeated time stamps, first ")
    assert not out.exists()


def test_surface_file_gets_the_umask_mode(live_case, tmp_path, capsys):
    out = tmp_path / "surface.json"
    old = os.umask(0o022)
    try:
        assert main(_args(live_case, live_case.spots_dir, out)) == 0
    finally:
        os.umask(old)
    capsys.readouterr()
    assert out.stat().st_mode & 0o777 == 0o644


def test_run_score_raises_score_input_error(live_case, tmp_path, capsys):
    """PRO-30 AC15: the shared input path raises the text `main` prints."""
    from propagation.serving.score import ScoreInputError, run_score

    missing = tmp_path / "nope"
    with pytest.raises(ScoreInputError) as raised:
        run_score(missing, live_case.spots_dir, live_case.space_weather_path, live_case.now)
    out = tmp_path / "x.json"
    assert main(_args(live_case, live_case.spots_dir, out, bundle=missing)) == 1
    err = capsys.readouterr().err
    assert err.startswith("failed: ")
    assert err.splitlines()[0] == f"failed: {raised.value}"
    assert not out.exists()
