"""The pinned examples match their index (PRO-28, AC7, AC11)."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from propagation.contract import Refused, exit_code, read_document, validate
from propagation.contract.cli import main

EXAMPLES = Path(__file__).resolve().parents[2] / "contracts" / "examples"
INDEX = json.loads((EXAMPLES / "index.json").read_text(encoding="utf-8"))
FILE_ENTRIES = [e for e in INDEX["examples"] if e["file"] is not None]


def _expected(entry):
    return [(p["kind"], p["path"]) for p in entry["problems"]]


def test_index_lists_every_file():
    on_disk = {p.name for p in EXAMPLES.glob("*.json")} - {"index.json"}
    assert on_disk == {e["file"] for e in FILE_ENTRIES}


def test_index_entries_are_complete():
    names = [e["name"] for e in INDEX["examples"]]
    assert len(names) == len(set(names))
    for entry in INDEX["examples"]:
        assert {"name", "file", "now", "exit", "problems"} <= entry.keys()
        assert ("about" in entry) or ("generate" in entry)


def test_no_example_file_is_large():
    for path in EXAMPLES.iterdir():
        assert path.stat().st_size < 10_000, path.name


@pytest.mark.parametrize("entry", FILE_ENTRIES, ids=[e["name"] for e in FILE_ENTRIES])
def test_example_matches_index(entry, capsys):
    path = EXAMPLES / entry["file"]
    now = datetime.fromisoformat(entry["now"]) if entry["now"] else None
    try:
        problems = validate(read_document(path), now=now)
    except Refused as refused:
        problems = [refused.problem]
    assert [(str(p.kind), p.path) for p in problems] == _expected(entry)
    assert exit_code(problems) == entry["exit"]
    now_args = ["--now", entry["now"]] if entry["now"] else []
    assert main(["validate", str(path), *now_args]) == entry["exit"]
    capsys.readouterr()
