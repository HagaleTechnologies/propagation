"""`python -m propagation.contract validate` (PRO-28, AC1-AC4, AC13, AC14)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from propagation.contract.cli import EX_USAGE, main
from tests.contract._surfaces import gzip_bomb

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = "contracts/examples"


def run(*args: str, stdin: bytes | None = None) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "propagation.contract", "validate", *args],
                          cwd=REPO, input=stdin, capture_output=True)


def lines(proc: subprocess.CompletedProcess) -> list[str]:
    return proc.stdout.decode().splitlines()


def test_valid_example_exits_0_and_prints_summary():
    proc = run(f"{EXAMPLES}/valid.json")
    assert proc.returncode == 0, proc.stderr
    assert lines(proc) == [
        f"valid: {EXAMPLES}/valid.json",
        "  model gbt-m2 version 2026.07.03, 8 cells, valid until 2026-07-06T22:15:00Z",
        "  staleness not checked (pass --now to check it)",
    ]


def test_short_band_column_is_refused_naming_both_lengths():
    proc = run(f"{EXAMPLES}/malformed-band-short.json")
    assert proc.returncode == 1
    assert lines(proc) == [
        f"refused: {EXAMPLES}/malformed-band-short.json (1 problem)",
        "  column_length /columns/band: column 'band' has 7 elements, n_cells is 8",
    ]


def test_stale_file_exits_2_only_with_now():
    proc = run(f"{EXAMPLES}/stale.json", "--now", "2026-07-06T21:40:00Z")
    assert proc.returncode == 2
    assert lines(proc) == [
        f"stale: {EXAMPLES}/stale.json",
        "  model gbt-m2 version 2026.07.03, 8 cells, valid until 2026-07-06T21:30:00Z",
        "  stale /valid_until: well formed but stale: valid_until 2026-07-06T21:30:00Z is "
        "0:10:00 before now 2026-07-06T21:40:00Z",
    ]
    proc = run(f"{EXAMPLES}/stale.json")
    assert proc.returncode == 0
    assert "  staleness not checked (pass --now to check it)" in lines(proc)


def test_now_equal_to_valid_until_is_not_stale():
    proc = run(f"{EXAMPLES}/stale.json", "--now", "2026-07-06T21:30:00Z")
    assert proc.returncode == 0
    assert lines(proc)[0] == f"valid: {EXAMPLES}/stale.json"


def test_fresh_now_prints_no_staleness_note(capsys):
    assert main(["validate", str(REPO / EXAMPLES / "valid.json"), "--now",
                 "2026-07-06T22:00:00Z"]) == 0
    assert "staleness not checked" not in capsys.readouterr().out


def test_gzip_bomb_exits_1(tmp_path):
    bomb = tmp_path / "bomb-100mib.json.gz"
    bomb.write_bytes(gzip_bomb(100))
    proc = run(str(bomb))
    assert proc.returncode == 1
    assert lines(proc) == [
        f"refused: {bomb} (1 problem)",
        "  limit_exceeded: expanded size reached the 25,000,000-byte limit; "
        "stopped after 25,000,000 bytes",
    ]


def test_stdin_dash_reads_standard_input():
    data = (REPO / EXAMPLES / "valid.json").read_bytes()
    proc = run("-", stdin=data)
    assert proc.returncode == 0
    assert lines(proc)[0] == "valid: -"
    proc = run("-", stdin=b"{not json")
    assert proc.returncode == 1
    assert lines(proc)[1].startswith("  bad_json: not valid JSON")


def test_missing_file_is_refused(capsys):
    assert main(["validate", "no-such-file.json"]) == 1
    assert capsys.readouterr().out.splitlines() == [
        "refused: no-such-file.json (1 problem)",
        "  unreadable: cannot open no-such-file.json: No such file or directory",
    ]


USAGE_ERRORS = {
    "unknown-option": ["validate", "x.json", "--bogus"],
    "missing-path": ["validate"],
    "no-subcommand": [],
    "naive-now": ["validate", "x.json", "--now", "2026-07-06T22:25:00"],
    "bad-now": ["validate", "x.json", "--now", "yesterday"],
    "out-of-range-now": ["validate", "x.json", "--now", "9999-12-31T23:59:59-01:00"],
}


@pytest.mark.parametrize("case", list(USAGE_ERRORS))
def test_usage_errors_exit_64(case, capsys):
    with pytest.raises(SystemExit) as info:
        main(USAGE_ERRORS[case])
    assert info.value.code == EX_USAGE == 64
    out, err = capsys.readouterr()
    assert out == ""
    assert err.startswith("usage: python -m propagation.contract")


def test_now_word_reads_the_clock(capsys):
    # The clock is past every pinned valid_until (2026-07-06), so the valid file is stale.
    assert main(["validate", str(REPO / EXAMPLES / "valid.json"), "--now", "now"]) == 2
    assert capsys.readouterr().out.startswith("stale: ")


def test_problem_list_is_capped_in_output(tmp_path, capsys):
    doc = json.loads((REPO / EXAMPLES / "valid.json").read_text(encoding="utf-8"))
    n = 26  # cell 0 plus 25 duplicates of it
    doc["n_cells"] = n
    cols = doc["columns"]
    cols.update(tx_field=["FN"] * n, rx_field=["JO"] * n, band=["20m"] * n,
                p_open_pct=[[50] * 6] * n, snr_db_ft8eq_p50=[[0] * 6] * n, confidence=[1] * n)
    path = tmp_path / "dupes.json"
    path.write_text(json.dumps(doc))
    assert main(["validate", str(path)]) == 1
    out = capsys.readouterr().out.splitlines()
    assert out[0] == f"refused: {path} (first 20 problems)"
    assert len(out) == 21


def test_control_characters_in_model_fields_are_escaped(tmp_path, capsys):
    doc = json.loads((REPO / EXAMPLES / "valid.json").read_text(encoding="utf-8"))
    doc["model"]["version"] = "1\x1b[31m"
    path = tmp_path / "ctrl.json"
    path.write_text(json.dumps(doc))
    assert main(["validate", str(path)]) == 0
    out = capsys.readouterr().out
    assert "\x1b" not in out
    assert "version '1\\x1b[31m'" in out


def test_control_characters_in_problem_paths_are_escaped(tmp_path, capsys):
    doc = json.loads((REPO / EXAMPLES / "valid.json").read_text(encoding="utf-8"))
    doc["columns"]["\x1b]0;pwned\x07"] = [1]  # wrong length, so the key reaches a path
    path = tmp_path / "ctrl-key.json"
    path.write_text(json.dumps(doc))
    assert main(["validate", str(path)]) == 1
    out = capsys.readouterr().out
    assert "\x1b" not in out and "\x07" not in out
    assert "/columns/\\x1b]0;pwned\\x07" in out


def test_control_characters_in_the_path_are_escaped(tmp_path, capsys):
    path = tmp_path / "x\x1b[2Jok.json"
    path.write_bytes((REPO / EXAMPLES / "valid.json").read_bytes())
    assert main(["validate", str(path)]) == 0
    assert main(["validate", str(path) + ".missing"]) == 1
    out = capsys.readouterr().out
    assert "\x1b" not in out
    # The valid header, the refused header and the unreadable message each name the path.
    assert out.count("x\\x1b[2Jok.json") == 3
