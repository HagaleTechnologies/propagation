"""The contract notes state the limits the validator enforces (PRO-28, AC16)."""

from pathlib import Path

from propagation.contract.limits import (
    MAX_CELLS,
    MAX_COMPRESSED_BYTES,
    MAX_EXPANDED_BYTES,
    MAX_HORIZON_SLOTS,
)

REPO = Path(__file__).resolve().parents[2]
NOTES = REPO / "docs" / "SPEC-contract-notes.md"


def _section(text: str, heading: str) -> str:
    lines = text.splitlines()
    start = lines.index(heading)
    body = []
    for line in lines[start + 1 :]:
        if line.startswith("## "):
            break
        body.append(line)
    return "\n".join(body)


def test_notes_state_the_limits_the_code_uses():
    section = _section(NOTES.read_text(encoding="utf-8"), "## Validation and limits")
    for value in (MAX_COMPRESSED_BYTES, MAX_EXPANDED_BYTES, MAX_CELLS, MAX_HORIZON_SLOTS):
        assert f"{value:,}" in section, f"{value:,} missing from Validation and limits"
    assert "exit 2" in section
    assert "contracts/examples/index.json" in section


def test_no_reference_to_publisher_tests_remains():
    paths = [NOTES, *sorted((REPO / "wiki" / "pages").glob("*.md"))]
    offenders = [p for p in paths if "publisher's tests" in p.read_text(encoding="utf-8")]
    assert offenders == []
