"""Typed problems the validator reports (PRO-28)."""
from __future__ import annotations

import enum
from dataclasses import dataclass

# At most this many problems are reported for one document.
MAX_PROBLEMS = 20
# Each message is cut to this many characters: a jsonschema message quotes the whole offending
# value, which measured 688,914 characters for a 100,000-element array.
MAX_MESSAGE_CHARS = 300


class ProblemKind(enum.StrEnum):
    UNREADABLE = "unreadable"
    LIMIT_EXCEEDED = "limit_exceeded"
    BAD_GZIP = "bad_gzip"
    BAD_ENCODING = "bad_encoding"
    BAD_JSON = "bad_json"
    WRONG_VERSION = "wrong_version"
    SCHEMA = "schema"
    COLUMN_LENGTH = "column_length"
    HORIZON_LENGTH = "horizon_length"
    HORIZON_ORDER = "horizon_order"
    DUPLICATE_CELL = "duplicate_cell"
    TIME_NOT_UTC = "time_not_utc"
    VALID_FROM_GRID = "valid_from_grid"
    TIME_ORDER = "time_order"
    STALE = "stale"


@dataclass(frozen=True)
class Problem:
    """One broken rule. `path` is a JSON Pointer (RFC 6901); "" means the whole file."""

    kind: ProblemKind
    path: str
    message: str

    def __str__(self) -> str:
        if self.path == "":
            return f"{self.kind}: {self.message}"
        return f"{self.kind} {self.path}: {self.message}"


def problem(kind: ProblemKind, path: str, message: str) -> Problem:
    """Build a Problem, cutting the message to MAX_MESSAGE_CHARS."""
    if len(message) > MAX_MESSAGE_CHARS:
        message = message[: MAX_MESSAGE_CHARS - 3] + "..."
    return Problem(kind, path, message)


class Refused(Exception):
    """The reader refused the input before it became a document."""

    def __init__(self, problem: Problem) -> None:
        super().__init__(str(problem))
        self.problem = problem
