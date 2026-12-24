"""The scoreboard runbook states what the scoreboard does (PRO-31 AC20, AC21).
Every value checked here comes from the code, so the docs cannot drift."""
from __future__ import annotations

import re
from pathlib import Path

from propagation.eval.compare import DEFAULT_RULE, LOG_LOSS_CLIP
from propagation.eval.scoreboard import (
    CACHE_DIR,
    COUNTS_DIR,
    DEFAULT_CLIMATOLOGY_DAYS,
    EX_BUSY,
    EX_FAILED,
    EX_OK,
    EX_USAGE,
    HISTORY_NAME,
    LOCK_NAME,
    POPULATION,
    PROG,
    SUMMARY_JSON,
    SUMMARY_MD,
    WEIGHTS,
)

REPO = Path(__file__).resolve().parents[2]
RUNBOOK = REPO / "docs" / "scoreboard.md"
ADR = REPO / "docs" / "DECISIONS" / "0013-live-scoreboard.md"
SECTIONS = [
    "## The command", "## Files", "## What is scored", "## Measures", "## Baselines",
    "## Summaries", "## Scoring a day again", "## Running it daily", "## Cost",
    "## What this does not do",
]
FLAGS = [
    "--surfaces-dir", "--spots-dir", "--out-dir", "--day", "--climatology-days", "--no-p533",
    "--p533-workers", "--allow-less-data",
]
FILES = [
    HISTORY_NAME, SUMMARY_JSON, SUMMARY_MD, COUNTS_DIR, f"{CACHE_DIR}/p533_scores.parquet",
    f"{CACHE_DIR}/swpc_solar_cycle.json", LOCK_NAME,
]
STATUS_FILES = ["ROADMAP.md", "ARCHITECTURE.md", "docs/serving.md"]
OLD_STATUS = [
    "alerts and the scoreboard are not built",
    "uploading and the live scoreboard are not built",
]


def _section(text: str, heading: str) -> str:
    lines = text.splitlines()
    start = lines.index(heading)
    body = []
    for line in lines[start + 1 :]:
        if line.startswith("## "):
            break
        body.append(line)
    return "\n".join(body)


def _flat(text: str) -> str:
    return " ".join(text.split())


def test_runbook_matches_code():
    text = RUNBOOK.read_text(encoding="utf-8")
    headings = [line for line in text.splitlines() if line.startswith("## ")]
    assert headings == SECTIONS

    command = _section(text, "## The command")
    assert PROG in command
    for flag in FLAGS:
        assert flag in command, flag
    for code in (EX_OK, EX_FAILED, EX_USAGE, EX_BUSY):
        assert re.search(rf"^\| {code} \|", command, re.MULTILINE), code
    assert (EX_OK, EX_FAILED, EX_USAGE, EX_BUSY) == (0, 1, 64, 75)

    files = _section(text, "## Files")
    for name in FILES:
        assert name in files, name

    assert _flat(POPULATION) in _flat(_section(text, "## What is scored"))
    assert _flat(WEIGHTS) in _flat(_section(text, "## What is scored"))

    flat = _flat(text)
    for value in (
        f"{DEFAULT_RULE.min_pairs:,}", f"{DEFAULT_RULE.min_open:,}",
        f"{DEFAULT_RULE.min_closed:,}", f"{LOG_LOSS_CLIP[0]:g}", f"{LOG_LOSS_CLIP[1]:g}",
        f"{DEFAULT_CLIMATOLOGY_DAYS} days",
    ):
        assert value in flat, value
    assert ("5,000", "250", "0.005", "0.995", 28) == (
        f"{DEFAULT_RULE.min_pairs:,}", f"{DEFAULT_RULE.min_open:,}", f"{LOG_LOSS_CLIP[0]:g}",
        f"{LOG_LOSS_CLIP[1]:g}", DEFAULT_CLIMATOLOGY_DAYS,
    )

    daily = _section(text, "## Running it daily")
    fenced = re.findall(r"^```[^\n]*\n(.*?)^```", daily, re.MULTILINE | re.DOTALL)
    cron = [line for block in fenced for line in block.splitlines() if line.startswith("15 1 * * * ")]
    assert len(cron) == 1
    assert PROG in cron[0]
    assert r"+\%F" in cron[0]


def test_status_lines_point_to_scoreboard():
    for name in STATUS_FILES:
        flat = _flat((REPO / name).read_text(encoding="utf-8"))
        assert "docs/scoreboard.md" in flat, name
        assert PROG in flat, name
        for old in OLD_STATUS:
            assert old not in flat, (name, old)


def test_adr_records_decisions():
    assert ADR.exists()
    text = ADR.read_text(encoding="utf-8")
    for n in range(1, 17):
        assert re.search(rf"\bD{n}\.", text), f"D{n}"
    for heading in ("## Context", "## Decision", "## Consequences"):
        assert heading in text, heading
    runbook = RUNBOOK.read_text(encoding="utf-8")
    assert "0013-live-scoreboard.md" in runbook
