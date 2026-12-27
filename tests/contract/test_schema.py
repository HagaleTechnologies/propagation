"""Schema loading and the date-time format check (PRO-28, AC8, AC10)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, FormatChecker

from propagation.contract import validate
from propagation.contract.schema import load_schema, require_date_time, schema_path

REPO_SCHEMA = Path(__file__).resolve().parents[2] / "contracts" / "prediction-surface.v1.schema.json"


def test_schema_loads_from_checkout():
    assert schema_path() == REPO_SCHEMA
    assert load_schema() == json.loads(REPO_SCHEMA.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(load_schema())


def test_schema_id_names_the_project_repository():
    assert (
        load_schema()["$id"]
        == "https://github.com/HagaleTechnologies/propagation/contracts/prediction-surface.v1.schema.json"
    )


def test_date_time_format_is_checked(valid_doc):
    valid_doc["generated_at"] = "not a time"
    problems = validate(valid_doc)
    assert [(p.kind, p.path) for p in problems] == [("schema", "/generated_at")]


def test_missing_date_time_checker_fails_loudly():
    with pytest.raises(RuntimeError, match="rfc3339-validator"):
        require_date_time(FormatChecker(formats=()))
