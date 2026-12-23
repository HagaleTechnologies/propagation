"""Locate and load the v1 prediction-surface JSON Schema (PRO-28).

The wheel ships a copy as package data (hatch force-include in pyproject.toml). An editable
install does not see that resource, so a checkout falls back to contracts/ in the repo.
"""
from __future__ import annotations

import functools
import json
from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker

SCHEMA_ID = "propagation.prediction-surface.v1"
SCHEMA_FILENAME = "prediction-surface.v1.schema.json"


def _repo_schema_path() -> Path:
    # src/propagation/contract/schema.py -> parents[3] is the repo root in a checkout.
    return Path(__file__).resolve().parents[3] / "contracts" / SCHEMA_FILENAME


def schema_path() -> Traversable:
    """The package resource when it exists (an installed wheel), else the checkout's file.

    A `Traversable`, not a `Path`, so a zipped install works too; in a checkout it is a `Path`.
    """
    resource = resources.files("propagation.contract").joinpath(SCHEMA_FILENAME)
    if resource.is_file():
        return resource
    repo = _repo_schema_path()
    if repo.is_file():
        return repo
    raise FileNotFoundError(f"{SCHEMA_FILENAME} not found as package data ({resource}) or at {repo}")


@functools.cache
def load_schema() -> dict[str, Any]:
    return json.loads(schema_path().read_text(encoding="utf-8"))


def require_date_time(checker: FormatChecker) -> None:
    """Fail loudly rather than silently skipping the date-time format check."""
    if "date-time" not in checker.checkers:
        raise RuntimeError("jsonschema has no date-time format checker; install rfc3339-validator")


@functools.cache
def schema_validator() -> Draft202012Validator:
    checker = Draft202012Validator.FORMAT_CHECKER
    require_date_time(checker)
    return Draft202012Validator(load_schema(), format_checker=checker)
