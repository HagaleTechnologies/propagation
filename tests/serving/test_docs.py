"""The serving docs state what the scorer does (PRO-29, AC12, AC13)."""
from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SERVING = REPO / "docs" / "serving.md"
NOTES = REPO / "docs" / "SPEC-contract-notes.md"
BENCH_HEADER = (
    "| Cells | Horizons | Spots | Trees per horizon | Wall (s) | Peak RSS (MiB) "
    "| CPU quota | OMP_NUM_THREADS | Load average |"
)
INPUTS = ("spots", "kp", "f107", "bz_gsm", "solar_wind_speed", "dst")


def _section(text: str, heading: str) -> str:
    lines = text.splitlines()
    start = lines.index(heading)
    body = []
    for line in lines[start + 1 :]:
        if line.startswith("## "):
            break
        body.append(line)
    return "\n".join(body)


def _number(cell: str) -> float:
    return float(cell.strip().replace(",", ""))


def _bench_rows() -> list[dict[str, str]]:
    section = _section(SERVING.read_text(encoding="utf-8"), "## Benchmark")
    lines = section.splitlines()
    header_at = lines.index(BENCH_HEADER)
    columns = [c.strip() for c in BENCH_HEADER.strip("|").split("|")]
    rows = []
    for line in lines[header_at + 2 :]:
        if not line.startswith("|"):
            break
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        rows.append(dict(zip(columns, cells, strict=True)))
    return rows


def test_serving_doc_records_the_20000_cell_benchmark():
    rows = _bench_rows()
    full = [r for r in rows if r["Cells"] == "20,000"]
    assert full, "no 20,000-cell benchmark row"
    for row in full:
        assert _number(row["Horizons"]) == 6
        assert _number(row["Trees per horizon"]) == 2000
        assert _number(row["Wall (s)"]) < 300
        assert _number(row["Peak RSS (MiB)"]) < 4096
        assert _number(row["Spots"]) > 0
        assert row["CPU quota"] and row["OMP_NUM_THREADS"] and row["Load average"]


def test_serving_doc_records_the_pro44_before_and_after_rows():
    """PRO-44: the third row is before (origin/main), the fourth after."""
    rows = _bench_rows()
    assert len(rows) >= 4
    before, after = rows[2], rows[3]
    for key in ("Cells", "Spots", "Trees per horizon", "CPU quota", "OMP_NUM_THREADS"):
        assert before[key] == after[key], key
    assert before["Cells"] == "20,000"
    assert _number(after["Wall (s)"]) * 2 <= _number(before["Wall (s)"])
    assert "PRO-44" in _section(SERVING.read_text(encoding="utf-8"), "## Benchmark")


def test_serving_doc_states_each_limit():
    from propagation.serving.score import LIMITS_S

    section = _section(SERVING.read_text(encoding="utf-8"), "## Freshness limits and abstention")
    assert set(LIMITS_S) == set(INPUTS)
    for name, limit in LIMITS_S.items():
        row = next((line for line in section.splitlines() if line.startswith(f"| `{name}` |")), None)
        assert row is not None, f"no limits row for {name}"
        assert f"{limit:,}" in row, f"{name}: limit {limit:,} missing"


def test_serving_doc_states_history_fill_threads_and_claims():
    text = SERVING.read_text(encoding="utf-8")
    assert "python -m propagation.serving.score" in text
    command = _section(text, "## The command")
    for code in ("| 0 |", "| 1 |", "| 2 |", "| 64 |"):
        assert code in command, f"exit code row {code} missing"
    reads = _section(text, "## What it reads")
    assert "24h30m" in reads
    assert "same_hour_yesterday_open" in reads
    fill = _section(text, "## The space-weather fill")
    for needle in ("PRO-34", "filled_hours", "0017", "3 h", "4 h", "48 h"):
        assert needle in fill, needle
    # PRO-23: the feature code reads the newest finished period (ADR 0012).
    assert "0012" in fill
    assert "matches at most one" not in fill
    assert "anchor hour" not in fill
    assert "the bridge below" not in _section(text, "## Freshness limits and abstention")
    assert "filled 4 h" not in text
    running = _section(text, "## Running it")
    assert "OMP_NUM_THREADS" in running
    assert "PRO-26" in running
    claims = _section(text, "## What this does not claim")
    assert "no quality claim" in claims
    assert "R2" in claims


def test_adr_0017_records_the_fill_limits():
    decisions = REPO / "docs" / "DECISIONS"
    matches = sorted(decisions.glob("0017-*.md"))
    assert len(matches) == 1, matches
    text = matches[0].read_text(encoding="utf-8")
    flat = " ".join(text.split())
    assert "Live forecasts use solar wind data up to 3 hours old, then treat it as missing." in flat
    for needle in ("PRO-34", "PRO-53", "fill_space_weather", "KP_TOLERANCE", "F107_TOLERANCE",
                   "3 h", "4 h", "48 h"):
        assert needle in text, needle
    for adr in ("0012-*.md", "0008-*.md"):
        (path,) = decisions.glob(adr)
        assert "0017" in path.read_text(encoding="utf-8"), path.name


def test_contract_notes_define_live_surfaces():
    text = NOTES.read_text(encoding="utf-8")
    headings = [line for line in text.splitlines() if line.startswith("## ")]
    assert headings.index("## Live surfaces") + 1 == headings.index("## Validation and limits")
    section = " ".join(_section(text, "## Live surfaces").split())
    for key in ("inputs", "abstained", "abstained_on", "filled_hours", "null_features",
                "newest", "age_s", "limit_s", "status", "too_old", "missing", "error",
                "files", "rows", *INPUTS):
        # `inputs.abstained` and `abstained` both name the key.
        assert re.search(rf"`(inputs\.)?{key}`", section), key
    assert "R2" in section
    assert "24 hours" in section
    assert "or an input older than its freshness limit (see Live surfaces)" in " ".join(text.split())


def test_pointers_from_r2_architecture_and_roadmap():
    findings = (REPO / "docs" / "REVIEW-FINDINGS.md").read_text(encoding="utf-8")
    r2 = _section(findings, next(line for line in findings.splitlines() if line.startswith("## R2.")))
    assert "PRO-29" in r2 and "Live surfaces" in r2
    architecture = (REPO / "ARCHITECTURE.md").read_text(encoding="utf-8")
    serving = _section(architecture, "## 7. Serving & the cqdx contract (the public boundary)")
    assert "PRO-29" in serving and "docs/serving.md" in serving
    roadmap = (REPO / "ROADMAP.md").read_text(encoding="utf-8")
    m4 = _section(roadmap, "## M4 — Serving + cqdx integration")
    assert "PRO-29" in m4 and "docs/serving.md" in m4
