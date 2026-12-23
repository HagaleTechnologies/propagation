"""Validator for the v1 prediction-surface contract (PRO-28).

`read_document` reads a plain or gzipped file within the size limits; `validate` checks the
parsed document against the JSON Schema plus the rules the schema cannot express; `exit_code`
maps problems to the command's 0/1/2. The command lives in `propagation.contract.cli`, which
this module deliberately does not import.
"""
from propagation.contract.limits import (
    MAX_CELLS,
    MAX_COMPRESSED_BYTES,
    MAX_EXPANDED_BYTES,
    MAX_HORIZON_SLOTS,
)
from propagation.contract.problems import Problem, ProblemKind, Refused
from propagation.contract.read import read_document
from propagation.contract.schema import SCHEMA_ID, schema_path
from propagation.contract.validate import exit_code, validate

__all__ = [
    "MAX_CELLS",
    "MAX_COMPRESSED_BYTES",
    "MAX_EXPANDED_BYTES",
    "MAX_HORIZON_SLOTS",
    "SCHEMA_ID",
    "Problem",
    "ProblemKind",
    "Refused",
    "exit_code",
    "read_document",
    "schema_path",
    "validate",
]
