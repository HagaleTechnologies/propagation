"""PRO-25 AC16: the docs state what the live WSPR fetcher does."""

from __future__ import annotations

import re
import shlex
from datetime import datetime, timezone
from pathlib import Path

import httpx

from propagation.data import wspr_live

REPO = Path(__file__).resolve().parents[2]
DOC = REPO / "docs" / "wspr-live.md"


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _flat(path: Path) -> str:
    """The file with runs of whitespace collapsed, so wrapped phrases match."""
    return re.sub(r"\s+", " ", _text(path))


def test_stop_example_matches_command_window(tmp_path, monkeypatch, capsys):
    example = _text(DOC).split("A run that stops early.", 1)[1].split("```console\n", 1)[1]
    command, *output = example.split("\n```", 1)[0].splitlines()
    argv = shlex.split(command.removeprefix("$ python -m propagation.data.wspr_live "))
    monkeypatch.chdir(tmp_path)
    fixed_time = datetime(2026, 12, 22, 14, 35, tzinfo=timezone.utc).timestamp()
    with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(503))) as client:
        code = wspr_live.main(argv, client=client, clock=lambda: fixed_time, sleep=lambda _: None)
    assert code == 1
    actual = capsys.readouterr().out.splitlines()
    documented_window = next(line for line in output if line.startswith("  window    "))
    actual_window = next(line for line in actual if line.startswith("  window    "))
    assert documented_window == actual_window


def test_wspr_live_doc_states_command_exit_codes_and_limits():
    text = _flat(DOC)
    assert "python -m propagation.data.wspr_live" in text
    for flag in ("--out-dir", "--bands", "--max-lookback-hours", "--now"):
        assert flag in text, flag
    for code in (0, 1, 64, wspr_live.EX_BUSY):
        assert re.search(rf"^\| {code} \|", _text(DOC), re.MULTILINE), code
    window_s = int(wspr_live.RATE_WINDOW_S)
    assert f"{wspr_live.MAX_REQUESTS_PER_WINDOW} requests in any {window_s} seconds" in text
    assert f"{int(wspr_live.OVERLAP.total_seconds() // 60)} minutes before" in text
    assert f"{wspr_live.DEFAULT_LIMIT:,} rows" in text
    assert wspr_live.MAX_LOOKBACK.total_seconds() == 24.5 * 3600
    assert "24h30m" in text
    for name in ("wsprnet-YYYY-MM-DDTHH.parquet", wspr_live.STATE_NAME, wspr_live.LOCK_NAME):
        assert name in text, name
    assert wspr_live.USER_AGENT in text


def test_wspr_live_doc_states_the_terms():
    text = _flat(DOC)
    assert "free of charge" in text
    assert "commercial" in text
    assert "no published surface may depend on wspr.live data" in text.lower()


def test_serving_doc_names_wsprnet_files():
    text = _text(REPO / "docs" / "serving.md")
    bullet = text[text.index("- `--spots-dir`") :]
    bullet = bullet[: bullet.index("\n- ", 1)]
    assert "wsprnet-…" in bullet
    assert "docs/wspr-live.md" in bullet
    assert "python -m propagation.data.wspr_live" in bullet


def test_architecture_readme_and_adr_point_to_the_fetcher():
    arch = _text(REPO / "ARCHITECTURE.md")
    section = arch[arch.index("### 3.2") :]
    section = section[: section.index("\n### ", 1)]
    assert "wspr_live" in section
    readme = _text(REPO / "README.md")
    licensing = readme[readme.index("**Data licensing:**") :]
    licensing = licensing[: licensing.index("\n- ")]
    assert "wspr.live" in licensing and "docs/wspr-live.md" in licensing
    adrs = sorted((REPO / "docs" / "DECISIONS").glob("*-wspr-live-fetcher.md"))
    assert len(adrs) == 1
    assert "PRO-25" in _text(adrs[0])
