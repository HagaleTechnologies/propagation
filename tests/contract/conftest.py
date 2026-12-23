"""Fixtures for the prediction-surface validator tests (PRO-28)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[2] / "contracts" / "examples"


@pytest.fixture
def examples_dir() -> Path:
    return EXAMPLES


@pytest.fixture
def valid_doc() -> dict:
    """A fresh copy of contracts/examples/valid.json for each test."""
    return json.loads((EXAMPLES / "valid.json").read_text(encoding="utf-8"))
