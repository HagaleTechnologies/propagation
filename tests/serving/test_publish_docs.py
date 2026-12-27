"""The publishing runbook states what the publisher does (PRO-30 AC17,
PRO-40 AC6).
Every value checked here comes from the code, so the docs cannot drift."""
from __future__ import annotations

import re
from pathlib import Path

from propagation.contract.limits import MAX_CELLS, MAX_COMPRESSED_BYTES, MAX_EXPANDED_BYTES
from propagation.serving.publish import (
    DEFAULT_KEEP_DAYS,
    EX_ABSTAINED,
    EX_BUSY,
    EX_FAILED,
    EX_OK,
    MAX_KEEP_DAYS,
    STATUS_SCHEMA,
    Reason,
)

REPO = Path(__file__).resolve().parents[2]
RUNBOOK = REPO / "docs" / "publishing.md"
NOTES = REPO / "docs" / "SPEC-contract-notes.md"
SECTIONS = [
    "## The command", "## Files", "## status.json", "## Timing", "## Limits", "## Failure modes",
    "## Replays", "## Serving the directory", "## Design decisions", "## What this does not do",
]
FLAGS = ["--bundle", "--spots-dir", "--space-weather", "--out-dir", "--keep-days", "--replay", "--now"]
STATUS_KEYS = [
    "schema", "last_attempt", "last_success", "at", "reason", "exit_code", "abstained",
    "surface_valid_from", "surface_generated_at", "problem_kinds", "inputs", "file",
    "age_s", "limit_s", "status",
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


def _runbook() -> str:
    return RUNBOOK.read_text(encoding="utf-8")


def test_runbook_states_command_files_and_exit_codes():
    text = _runbook()
    headings = [line for line in text.splitlines() if line.startswith("## ")]
    assert headings == SECTIONS
    command = _section(text, "## The command")
    assert "python -m propagation.serving.cycle" in command
    for flag in FLAGS:
        assert flag in command, flag
    for code in (EX_OK, EX_FAILED, EX_ABSTAINED, 64, EX_BUSY):
        assert re.search(rf"^\| {code} \|", command, re.MULTILINE), code
    files = _section(text, "## Files")
    for name in ("latest.json.gz", "status.json", "surface-YYYYMMDDTHHMMSSZ.json.gz", "replay/",
                 ".publish.lock"):
        assert name in files, name
    status = _section(text, "## status.json")
    assert STATUS_SCHEMA in status
    for key in STATUS_KEYS:
        assert f"`{key}`" in status, key


def test_runbook_states_timing_limits_and_failure_modes():
    text = _runbook()
    timing = _section(text, "## Timing")
    fenced = re.findall(r"^```[^\n]*\n(.*?)^```", timing, re.MULTILINE | re.DOTALL)
    cron = [line for block in fenced for line in block.splitlines() if line.startswith("2,17,32,47 * * * * ")]
    assert len(cron) == 1 and "python -m propagation.serving.cycle" in cron[0]
    limits = _section(text, "## Limits")
    assert f"{DEFAULT_KEEP_DAYS} days" in limits
    keep_range = f"1 to {MAX_KEEP_DAYS}"  # inclusive, as the command's help says
    assert keep_range in limits
    command = " ".join(_section(text, "## The command").split())
    assert f"from {keep_range}" in command
    assert f"`--keep-days` below 1, above {MAX_KEEP_DAYS} or not a whole number" in command
    # The maximum is still a finite cutoff (test_cycle_accepts_max_keep_days deletes a file
    # older than it), so the runbook must call it the longest retention, never "keep forever".
    flat_limits = " ".join(limits.split())
    assert f"The longest retention is {MAX_KEEP_DAYS} days" in flat_limits
    assert "No value keeps surfaces forever." in flat_limits
    assert '"keep forever"' not in flat_limits
    for value in (MAX_CELLS, MAX_COMPRESSED_BYTES, MAX_EXPANDED_BYTES):
        assert f"{value:,}" in limits, value
    failures = _section(text, "## Failure modes")
    rows = [line for line in failures.splitlines() if line.startswith("|")]
    for reason in Reason:
        assert any(f"`{reason.value}`" in row for row in rows), reason
    write_error = [row for row in rows if "`write_error`" in row]
    assert len(write_error) == 1
    assert "A read or write failed" in write_error[0]
    assert "`reading NAME` or `writing NAME`" in write_error[0]
    nots = _section(text, "## What this does not do")
    assert "no upload" in nots.lower() and "no alert" in nots.lower()


def test_delivery_paragraph_names_the_files():
    lines = NOTES.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("**Delivery.**"))
    paragraph = []
    for line in lines[start:]:
        if not line.strip():
            break
        paragraph.append(line)
    text = " ".join(paragraph)
    for name in ("latest.json.gz", "surface-YYYYMMDDTHHMMSSZ.json.gz", "status.json", "docs/publishing.md"):
        assert name in text, name


def test_status_lines_point_to_the_runbook():
    serving = (REPO / "docs" / "serving.md").read_text(encoding="utf-8")
    assert "PRO-30" in serving and "docs/publishing.md" in serving
    architecture = _section((REPO / "ARCHITECTURE.md").read_text(encoding="utf-8"),
                            "## 7. Serving & the cqdx contract (the public boundary)")
    roadmap = _section((REPO / "ROADMAP.md").read_text(encoding="utf-8"),
                       "## M4 — Serving + cqdx integration")
    for text in (architecture, roadmap):
        assert "PRO-30" in text and "docs/publishing.md" in text
        assert "PRO-29" in text and "docs/serving.md" in text
