"""Cell and horizon-slot limits, and the generated index entries (PRO-28, AC11, AC12)."""
from __future__ import annotations

import io
import json
import time
from pathlib import Path

import pytest

from propagation.contract import Refused, exit_code, read_document, validate
from propagation.contract.limits import MAX_CELLS
from tests.contract._surfaces import GENERATED

EXAMPLES = Path(__file__).resolve().parents[2] / "contracts" / "examples"
INDEX = json.loads((EXAMPLES / "index.json").read_text(encoding="utf-8"))
GENERATED_ENTRIES = [e for e in INDEX["examples"] if e["file"] is None]


def kinds(problems):
    return [(str(p.kind), p.path) for p in problems]


def test_every_generated_entry_has_a_generator():
    assert {e["name"] for e in GENERATED_ENTRIES} == set(GENERATED)
    assert all(e.get("generate") for e in GENERATED_ENTRIES)


@pytest.mark.parametrize("entry", GENERATED_ENTRIES, ids=[e["name"] for e in GENERATED_ENTRIES])
def test_generated_example_matches_index(entry):
    data = GENERATED[entry["name"]]()
    try:
        problems = validate(read_document(io.BytesIO(data)))
    except Refused as refused:
        problems = [refused.problem]
    assert kinds(problems) == [(p["kind"], p["path"]) for p in entry["problems"]]
    assert exit_code(problems) == entry["exit"]


def test_cell_limit(valid_doc):
    doc = dict(valid_doc, n_cells=MAX_CELLS + 1)
    assert kinds(validate(doc)) == [("limit_exceeded", "/n_cells")]
    doc = dict(valid_doc, n_cells=MAX_CELLS)  # columns still have 8 elements
    found = kinds(validate(doc))
    assert found and {k for k, _ in found} == {"column_length"}


def test_column_longer_than_cell_limit(valid_doc):
    valid_doc["columns"]["extra"] = [0] * (MAX_CELLS + 1)
    assert kinds(validate(valid_doc)) == [("limit_exceeded", "/columns/extra")]


def test_horizon_slot_limit(valid_doc):
    doc = dict(valid_doc, n_cells=60, horizons_s=list(range(86_401)))
    assert kinds(validate(doc)) == [("limit_exceeded", "/horizons_s")]
    # 100,000 cells x 6 horizons = 600,000 slots, at the limit: the run passes the limit gate and
    # stops at the shape gate (columns still have 8 elements), so no schema walk is paid for.
    at_limit = dict(valid_doc, n_cells=MAX_CELLS)
    found = kinds(validate(at_limit))
    assert found and {k for k, _ in found} == {"column_length"}


def test_mixed_type_horizons_stop_before_the_schema_walk(valid_doc):
    # Unsortable items send jsonschema's uniqueItems into an O(n^2) scan; refuse them first.
    horizons = [x for i in range(37_500) for x in (i, f"h{i}")]  # 75,000 items x 8 cells
    doc = dict(valid_doc, horizons_s=horizons)
    start = time.process_time()
    assert kinds(validate(doc)) == [("schema", "/horizons_s/1")]
    assert time.process_time() - start < 1.0


def test_limit_gates_run_before_the_schema_walk(valid_doc):
    cases = [
        dict(valid_doc, n_cells=MAX_CELLS + 1),
        dict(valid_doc, n_cells=60, horizons_s=list(range(86_401))),
        dict(valid_doc, columns=dict(valid_doc["columns"], extra=[0] * 200_000)),
    ]
    for doc in cases:
        start = time.process_time()
        found = kinds(validate(doc))
        assert time.process_time() - start < 1.0
        assert {k for k, _ in found} == {"limit_exceeded"}
