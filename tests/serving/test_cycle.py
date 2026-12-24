"""`python -m propagation.serving.cycle` (PRO-30 AC1-AC4, AC7-AC11, AC13,
AC15, AC16): score, validate and publish in one command."""
from __future__ import annotations

import fcntl
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

import propagation.serving.cycle as cycle
import propagation.serving.publish as publish_mod
import propagation.serving.score as score_mod
from propagation.contract import read_document
from propagation.serving.cycle import main
from propagation.serving.publish import DEFAULT_KEEP_DAYS, INPUT_NAMES, LATEST, LOCK, STATUS

REPO = Path(__file__).resolve().parents[2]
NOON = "surface-20260120T120000Z.json.gz"
QUARTER = "surface-20260120T121500Z.json.gz"


def _at(hh: int, mm: int, day: int = 20) -> datetime:
    return datetime(2026, 1, day, hh, mm, tzinfo=timezone.utc)


def _fixed(t: datetime):
    return lambda: t


def _argv(case, out: Path, *extra: str, spots_dir=None, bundle=None) -> list[str]:
    return [
        "--bundle", str(bundle or case.bundle_dir),
        "--spots-dir", str(spots_dir or case.full_spots_dir),
        "--space-weather", str(case.space_weather_path),
        "--out-dir", str(out), *extra,
    ]


def _status(out: Path) -> dict:
    return json.loads((out / STATUS).read_text(encoding="utf-8"))


def _snapshot(out: Path) -> dict[str, bytes]:
    return {str(p.relative_to(out)): p.read_bytes() for p in sorted(out.rglob("*")) if p.is_file()}


def test_cycle_publishes_a_good_surface(live_case, tmp_path, capsys):
    out = tmp_path / "pub"
    assert main(_argv(live_case, out), clock=_fixed(_at(12, 7))) == 0
    stdout = capsys.readouterr().out
    assert stdout.splitlines()[0] == f"published: {NOON} -> {LATEST}"
    assert "  model gbt version 2026.01.19, trained through 2026-01-18" in stdout
    assert (out / NOON).read_bytes() == (out / LATEST).read_bytes()
    document = read_document(out / LATEST)
    status = _status(out)
    assert status["last_attempt"]["reason"] == "published"
    assert status["last_success"]["file"] == NOON
    inputs = status["last_attempt"]["inputs"]
    assert set(inputs) == set(INPUT_NAMES)
    for name in INPUT_NAMES:
        assert inputs[name] == {k: document["inputs"][name][k] for k in ("age_s", "limit_s", "status")}


def test_cycle_invalid_surface_exits_1_and_keeps_latest(live_case, tmp_path, capsys, monkeypatch):
    out = tmp_path / "pub"
    assert main(_argv(live_case, out), clock=_fixed(_at(12, 7))) == 0
    before = (out / LATEST).read_bytes()
    real = cycle.run_score

    def broken(*args, **kwargs):
        result = real(*args, **kwargs)
        result.document["columns"]["band"].pop()
        return result

    monkeypatch.setattr(cycle, "run_score", broken)
    capsys.readouterr()
    assert main(_argv(live_case, out), clock=_fixed(_at(12, 22))) == 1
    err = capsys.readouterr().err
    assert err.splitlines()[0] == (
        "failed: the surface breaks the contract (1 problems); latest.json.gz unchanged"
    )
    assert (out / LATEST).read_bytes() == before
    assert not (out / QUARTER).exists()
    assert _status(out)["last_attempt"]["reason"] == "invalid"


def test_cycle_delayed_run_keeps_newer_latest(live_case, tmp_path, capsys):
    out = tmp_path / "pub"
    assert main(_argv(live_case, out), clock=_fixed(_at(12, 22))) == 0
    before = (out / LATEST).read_bytes()
    capsys.readouterr()
    delayed = iter([_at(12, 7), _at(12, 23)]).__next__
    assert main(_argv(live_case, out), clock=delayed) == 0
    assert capsys.readouterr().out.splitlines()[0] == (
        f"kept: latest.json.gz holds 2026-01-20T12:15:00Z, newer than {NOON}"
    )
    assert (out / LATEST).read_bytes() == before
    assert (out / NOON).exists()


def test_cycle_replay_leaves_live_path_alone(live_case, tmp_path, capsys):
    out = tmp_path / "pub"
    assert main(_argv(live_case, out), clock=_fixed(_at(12, 22))) == 0
    latest, status = (out / LATEST).read_bytes(), (out / STATUS).read_bytes()
    capsys.readouterr()
    argv = _argv(live_case, out, "--replay", "--now", "2026-01-19T12:07:00Z")
    assert main(argv, clock=_fixed(_at(12, 23))) == 0
    assert capsys.readouterr().out.splitlines()[0] == (
        "replayed: replay/surface-20260119T120000Z.json.gz (latest.json.gz untouched)"
    )
    assert (out / "replay" / "surface-20260119T120000Z.json.gz").exists()
    assert (out / LATEST).read_bytes() == latest
    assert (out / STATUS).read_bytes() == status
    assert not (out / "surface-20260119T120000Z.json.gz").exists()
    assert main(argv, clock=_fixed(_at(12, 24))) == 0
    assert capsys.readouterr().out.startswith("unchanged: replay/surface-20260119T120000Z.json.gz")
    assert (out / LATEST).read_bytes() == latest


def test_cycle_same_slot_rerun_is_refused(live_case, tmp_path, capsys):
    out = tmp_path / "pub"
    assert main(_argv(live_case, out), clock=_fixed(_at(12, 7))) == 0
    before = ((out / NOON).read_bytes(), (out / LATEST).read_bytes())
    capsys.readouterr()
    assert main(_argv(live_case, out), clock=_fixed(_at(12, 10))) == 1
    assert capsys.readouterr().err.splitlines()[0] == (
        f"failed: {NOON} already holds a different surface for 2026-01-20T12:00:00Z; "
        "latest.json.gz unchanged"
    )
    assert ((out / NOON).read_bytes(), (out / LATEST).read_bytes()) == before
    assert _status(out)["last_attempt"]["reason"] == "slot_taken"


def test_cycle_output_is_byte_repeatable(live_case, tmp_path, capsys):
    a, b = tmp_path / "a", tmp_path / "b"
    assert main(_argv(live_case, a), clock=_fixed(_at(12, 7))) == 0
    assert main(_argv(live_case, b), clock=_fixed(_at(12, 7))) == 0
    assert (a / LATEST).read_bytes() == (b / LATEST).read_bytes()


def test_cycle_exits_75_when_another_cycle_holds_the_lock(live_case, tmp_path, capsys):
    out = tmp_path / "pub"
    assert main(_argv(live_case, out), clock=_fixed(_at(12, 7))) == 0
    capsys.readouterr()
    before = _snapshot(out)
    listing = sorted(p.name for p in out.iterdir())
    with open(out / LOCK, "a+b") as held:
        fcntl.flock(held.fileno(), fcntl.LOCK_EX)
        assert main(_argv(live_case, out), clock=_fixed(_at(12, 22))) == 75
        captured = capsys.readouterr()
        assert captured.out == f"busy: another cycle holds {out}/.publish.lock\n"
        assert captured.err == ""
        assert sorted(p.name for p in out.iterdir()) == listing
        assert _snapshot(out) == before
    assert main(_argv(live_case, out), clock=_fixed(_at(12, 22))) == 0


def test_cycle_holds_the_lock_while_scoring(live_case, tmp_path, capsys, monkeypatch):
    out = tmp_path / "pub"
    seen: list[str] = []
    real = cycle.run_score

    def probing(*args, **kwargs):
        with open(out / LOCK, "a+b") as other:
            try:
                fcntl.flock(other.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                seen.append("blocked")
            else:
                seen.append("free")
        return real(*args, **kwargs)

    monkeypatch.setattr(cycle, "run_score", probing)
    assert main(_argv(live_case, out), clock=_fixed(_at(12, 7))) == 0
    assert seen == ["blocked"]


def test_cycle_input_error_records_status_without_paths(live_case, tmp_path, capsys):
    out = tmp_path / "pub"
    assert main(_argv(live_case, out), clock=_fixed(_at(12, 7))) == 0
    capsys.readouterr()
    missing = tmp_path / "nope"
    assert main(_argv(live_case, out, bundle=missing), clock=_fixed(_at(12, 22))) == 1
    assert capsys.readouterr().err.startswith(f"failed: bundle {missing}: ")
    text = (out / STATUS).read_text(encoding="utf-8")
    assert str(tmp_path) not in text and str(missing) not in text
    status = json.loads(text)
    assert status["last_attempt"]["reason"] == "input_error"
    assert status["last_attempt"]["exit_code"] == 1
    assert status["last_attempt"]["inputs"] is None
    assert status["last_success"]["file"] == NOON


def test_input_names_match_the_scorer():
    assert publish_mod.INPUT_NAMES == score_mod.INPUT_ORDER


def test_cycle_abstained_surface_exits_2(live_case, tmp_path, capsys):
    empty = tmp_path / "no_spots"
    empty.mkdir()
    out = tmp_path / "pub"
    assert main(_argv(live_case, out, spots_dir=empty), clock=_fixed(_at(12, 7))) == 2
    stdout = capsys.readouterr().out
    assert stdout.splitlines()[0] == f"published: {NOON} -> {LATEST}"
    assert "  every p_open_pct is null: abstained on spots" in stdout.splitlines()
    assert _status(out)["last_attempt"]["abstained"] is True


def test_cycle_removes_its_own_leftover_temp_files(live_case, tmp_path, capsys):
    out = tmp_path / "pub"
    (out / "replay").mkdir(parents=True)
    ours = [".latest.json.gz.ab12cd34.tmp", ".status.json.zzzzzzzz.tmp",
            ".surface-20260120T120000Z.json.gz.a_b_c_d1.tmp"]
    kept = [".other.ab12cd34.tmp", "notes.tmp", ".latest.json.gz.tmp"]
    for name in ours + kept:
        (out / name).write_bytes(b"x")
    (out / "replay" / ".surface-20251220T120000Z.json.gz.abcdefgh.tmp").write_bytes(b"x")
    assert main(_argv(live_case, out), clock=_fixed(_at(12, 7))) == 0
    leftovers = sorted(str(p.relative_to(out)) for p in out.rglob("*.tmp"))
    assert leftovers == sorted(kept)


def test_cycle_module_help_runs_as_a_subprocess():
    proc = subprocess.run([sys.executable, "-m", "propagation.serving.cycle", "--help"],
                          capture_output=True, text=True, cwd=REPO, check=False)
    assert proc.returncode == 0
    assert "--out-dir" in proc.stdout
    assert proc.stderr == ""


def test_cycle_keep_days_defaults_to_the_publisher_default():
    args = cycle._build_parser().parse_args(
        ["--bundle", "b", "--spots-dir", "s", "--space-weather", "w", "--out-dir", "o"])
    assert args.keep_days == DEFAULT_KEEP_DAYS == 7


@pytest.mark.parametrize("extra, space_weather", [
    (["--now", "2026-01-20T12:07:00Z"], None),
    (["--replay"], None),
    (["--replay", "--now", "2026-01-20T12:07:00Z"], "live"),
    (["--keep-days", "0"], None),
    (["--keep-days", "x"], None),
    (None, None),
])
def test_cycle_usage_errors_exit_64(live_case, tmp_path, capsys, extra, space_weather):
    out = tmp_path / "pub"
    if extra is None:  # a missing --out-dir
        argv = ["--bundle", str(live_case.bundle_dir), "--spots-dir", str(live_case.full_spots_dir),
                "--space-weather", str(live_case.space_weather_path)]
    else:
        argv = _argv(live_case, out, *extra)
        if space_weather is not None:
            argv[argv.index("--space-weather") + 1] = space_weather
    with pytest.raises(SystemExit) as raised:
        main(argv, clock=_fixed(_at(12, 7)))
    assert raised.value.code == 64
    assert not out.exists()
