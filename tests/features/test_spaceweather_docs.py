"""PRO-23 docs: ADR 0012 records the availability rule, the live-gap docs
cite it, and the pre-fix published scores are marked without changing any
number (AC10, AC11, AC12)."""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DECISIONS = REPO / "docs" / "DECISIONS"
MARKER = "Measured before the PRO-23 fix"
CHANGED_TESTS = (
    "test_kp_lags_pick_the_right_trailing_hourly_value",
    "test_f107_smoothed_27d_is_a_trailing_not_centered_mean",
    "test_horizon_hours_shifts_the_asof_reference_point",
    "test_build_feature_matrix_forwards_horizon_hours_to_asof_features",
    "test_live_frame_feeds_the_spaceweather_features",
    "test_bridge_fills_the_live_gap",
)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _section(text: str, heading: str) -> str:
    lines = text.splitlines()
    start = lines.index(heading)
    level = heading.split(" ", 1)[0]
    body = []
    for line in lines[start + 1 :]:
        if line.startswith("#") and line.split(" ", 1)[0] in {"#", level}:
            break
        body.append(line)
    return "\n".join(body)


def _rule_4(spec: str) -> str:
    rules = _section(spec, "## 6. Leakage rules & QA")
    lines = rules.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("4. Space weather"))
    body = [lines[start]]
    for line in lines[start + 1 :]:
        if not line.startswith("   "):
            break
        body.append(line)
    return " ".join(body)


def test_adr_0012_records_the_rule_and_supersedes_0004_in_part():
    adrs = sorted(DECISIONS.glob("0012-*.md"))
    assert len(adrs) == 1, adrs
    text = _read(adrs[0])
    for needle in ("5 min", "4 h", "1 h", "48 h", "0004", "AVAILABILITY_DELAY", *CHANGED_TESTS):
        assert needle in text, needle
    status = _section(_read(DECISIONS / "0004-f107-exact-match-exclusion.md"), "## Status")
    assert "Superseded in part by" in status
    assert "0012" in status
    rule = _rule_4(_read(REPO / "docs" / "SPEC-labeling.md"))
    assert "period" in rule
    assert "0012" in rule


def test_live_gap_docs_cite_adr_0012():
    from propagation.data.spaceweather import fetch_swpc_live

    assert "0012" in _read(DECISIONS / "0008-live-spaceweather-frame.md")
    doc = " ".join((fetch_swpc_live.__doc__ or "").split())
    assert "0012" in doc
    assert "matches at most one" not in doc


PINNED_ROWS = {
    DECISIONS / "0005-m2-acceptance-result.md": (
        "| 20m | overall | 0.0791 | 0.4032 | **0.0455** | 0.442 | 4.589 | **0.156** |",
        "| 10m | quiet   | 0.1085 | 0.3083 | **0.0531** | 0.600 | 2.176 | **0.181** |",
    ),
    DECISIONS / "0006-m3-minimum-credible-result.md": (
        "| 15m | 13,313,193 | 0.0918 / 0.3857 / **0.0542** | 0.0918 / 0.3857 / **0.0752** |",
    ),
    REPO / "docs" / "storm-case-studies.md": (
        "| 2024-05-gannon | during | 0.0736 | 0.4254 | **0.0408** | 734,344 |",
    ),
}


def test_pre_fix_scores_are_marked_and_unchanged():
    for path, rows in PINNED_ROWS.items():
        text = _read(path)
        assert MARKER in text, path.name
        for row in rows:
            assert row in text, (path.name, row)
            # The marker sits above the score table each pinned row belongs to.
            assert text.index(MARKER) < text.index(row), (path.name, row)
    roadmap = _read(REPO / "ROADMAP.md")
    agents = _read(REPO / "AGENTS.md")
    outline = _read(REPO / "docs" / "TAPR-DCC-writeup-outline.md")
    places = {
        "README.md": _read(REPO / "README.md"),
        "ROADMAP M2": _section(roadmap, "## M2 — First learned model beats something"),
        "ROADMAP M3": _section(roadmap, "## M3 — Scale out + minimum credible result"),
        "AGENTS Status": _section(agents, "## Status"),
        "writeup sec 3": _section(outline, "## 3. Headline result"),
        "wiki overview": _read(REPO / "wiki" / "pages" / "overview.md"),
    }
    for name, text in places.items():
        assert "PRO-23" in text, name
        assert "0012" in text, name


def test_adr_0014_records_the_lead_in_and_cache_rules():
    """PRO-42 (AC9): ADR 0014 records the lead-in year, the 1 April finality
    rule and the coverage block; ADR 0012 points to it; the bundle manifest
    notes document training.space_weather."""
    adrs = sorted(DECISIONS.glob("0014-*.md"))
    assert len(adrs) == 1, adrs
    text = _read(adrs[0])
    for needle in ("1 April", "omni2_year_range", "omni2_final_from", "space_weather", "presence", "0012"):
        assert needle in text, needle
    assert "0014" in _read(DECISIONS / "0012-spaceweather-features-join-on-availability-time.md")
    assert "training.space_weather" in _read(REPO / "docs" / "SPEC-contract-notes.md")
