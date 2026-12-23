"""Pure validation of a parsed v1 prediction surface (PRO-28).

`validate(document, now)` reads no file and no clock and does not change `document`. It checks
the JSON Schema plus the rules the schema cannot express (docs/SPEC-contract-notes.md
"Validation and limits"). Each gate stops the run when it finds a problem, so the expensive
schema walk only ever sees a document of bounded size.
"""
from __future__ import annotations

import itertools
from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta, timezone

from propagation.contract.limits import MAX_CELLS, MAX_HORIZON_SLOTS
from propagation.contract.problems import MAX_PROBLEMS, Problem, ProblemKind, problem
from propagation.contract.schema import SCHEMA_ID, schema_validator

# The two per-horizon columns v1 defines; unknown additive columns are not length-checked inside.
PER_HORIZON_COLUMNS = ("p_open_pct", "snr_db_ft8eq_p50")
TIME_FIELDS = ("generated_at", "valid_from", "valid_until")
_QUARTER_MINUTES = frozenset({0, 15, 30, 45})


def _pointer(parts: Iterable[object]) -> str:
    """RFC 6901 JSON Pointer; no parts gives "" (the whole document)."""
    return "".join("/" + str(p).replace("~", "~0").replace("/", "~1") for p in parts)


def _as_int(value: object) -> int | None:
    """The integer value as jsonschema sees it: True is not an integer, 8.0 is."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _parse_utc(text: str) -> datetime | None:
    """Parse an RFC 3339 time. Upper-casing makes lower-case t/z agree with rfc3339-validator."""
    try:
        return datetime.fromisoformat(text.upper())
    except ValueError:
        return None


def _fmt_time(dt: datetime) -> str:
    try:
        dt = dt.astimezone(timezone.utc)
    except OverflowError:  # a non-UTC time within hours of year 1 or 9999
        return dt.isoformat()
    frac = f".{dt.microsecond:06d}".rstrip("0") if dt.microsecond else ""
    return f"{dt:%Y-%m-%dT%H:%M:%S}{frac}Z"


def _short(value: object) -> str:
    return repr(value)[:80]


def exit_code(problems: Sequence[Problem]) -> int:
    """0 valid, 2 when the only problem is staleness, 1 otherwise (the command's mapping)."""
    if not problems:
        return 0
    if len(problems) == 1 and problems[0].kind is ProblemKind.STALE:
        return 2
    return 1


def validate(document: object, now: datetime | None = None) -> list[Problem]:
    """Every problem found in `document`, at most MAX_PROBLEMS. Staleness only when `now` given."""
    if now is not None and now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")

    # (a) An object.
    if not isinstance(document, dict):
        return [problem(ProblemKind.SCHEMA, "", f"document must be a JSON object, not {type(document).__name__}")]

    # (b) The version, hard-matched before anything else.
    if "schema" not in document:
        return [problem(ProblemKind.WRONG_VERSION, "/schema",
                        f"schema is missing; this validator reads {SCHEMA_ID!r} only")]
    if document["schema"] != SCHEMA_ID:
        return [problem(ProblemKind.WRONG_VERSION, "/schema",
                        f"schema is {_short(document['schema'])}; this validator reads {SCHEMA_ID!r} only")]

    # (c) The members the gates below need.
    found: list[Problem] = []
    n_cells = _as_int(document.get("n_cells"))
    if "n_cells" not in document:
        found.append(problem(ProblemKind.SCHEMA, "/n_cells", "n_cells is missing"))
    elif n_cells is None or n_cells < 0:
        found.append(problem(ProblemKind.SCHEMA, "/n_cells",
                             f"n_cells must be a non-negative integer, not {_short(document['n_cells'])}"))
    columns = document.get("columns")
    if not isinstance(columns, dict):
        found.append(problem(ProblemKind.SCHEMA, "/columns",
                             "columns is missing" if "columns" not in document
                             else f"columns must be an object, not {_short(columns)}"))
    horizons = document.get("horizons_s")
    if not isinstance(horizons, list):
        found.append(problem(ProblemKind.SCHEMA, "/horizons_s",
                             "horizons_s is missing" if "horizons_s" not in document
                             else f"horizons_s must be an array, not {_short(horizons)}"))
    if found:
        return found
    assert n_cells is not None and isinstance(horizons, list) and isinstance(columns, dict)

    # (d) Limits, so the walks below are bounded.
    found = _limit_problems(n_cells, horizons, columns)
    if found:
        return found
    # jsonschema's uniqueItems falls back to an O(n^2) scan when items cannot be sorted (mixed
    # types), so a non-integer horizon must stop the run before the schema walk.
    bad = next((i for i, h in enumerate(horizons) if _as_int(h) is None), None)
    if bad is not None:
        return [problem(ProblemKind.SCHEMA, _pointer(["horizons_s", bad]),
                        f"horizons_s[{bad}] must be an integer, not {_short(horizons[bad])}")]

    # (e) Shape the schema cannot express.
    found = _shape_problems(n_cells, len(horizons), columns)
    if found:
        return found

    # (f) The JSON Schema walk.
    errors = itertools.islice(schema_validator().iter_errors(document), MAX_PROBLEMS)
    found = [problem(ProblemKind.SCHEMA, _pointer(e.absolute_path), e.message) for e in errors]
    if found:
        return found

    # (g) Rules that assume a schema-valid shape; their problems add up.
    found = _semantic_problems(document, horizons, columns)
    if found:
        return found[:MAX_PROBLEMS]

    # (h) Staleness, only for an otherwise valid file.
    if now is not None:
        valid_until = _parse_utc(document["valid_until"])
        assert valid_until is not None  # (g) reported any parse failure
        if now > valid_until:
            vu, at = _fmt_time(valid_until), _fmt_time(now)
            return [problem(ProblemKind.STALE, "/valid_until",
                            f"well formed but stale: valid_until {vu} is {now - valid_until} "
                            f"before now {at}")]
    return []


def _limit_problems(n_cells: int, horizons: list, columns: dict) -> list[Problem]:
    found: list[Problem] = []
    if n_cells > MAX_CELLS:
        found.append(problem(ProblemKind.LIMIT_EXCEEDED, "/n_cells",
                             f"n_cells {n_cells:,} is more than the {MAX_CELLS:,}-cell limit"))
    for name, value in columns.items():
        if isinstance(value, list) and len(value) > MAX_CELLS:
            found.append(problem(ProblemKind.LIMIT_EXCEEDED, _pointer(["columns", name]),
                                 f"column {name!r} has {len(value):,} elements, more than the "
                                 f"{MAX_CELLS:,}-cell limit"))
    # Over the cell limit, the cell problem already names the cause; skip the product.
    slots = max(n_cells, 1) * len(horizons)
    if n_cells <= MAX_CELLS and slots > MAX_HORIZON_SLOTS:
        found.append(problem(ProblemKind.LIMIT_EXCEEDED, "/horizons_s",
                             f"{max(n_cells, 1):,} cells x {len(horizons):,} horizons is "
                             f"{slots:,} slots, more than the {MAX_HORIZON_SLOTS:,}-slot limit"))
    return found[:MAX_PROBLEMS]


def _shape_problems(n_cells: int, n_horizons: int, columns: dict) -> list[Problem]:
    found: list[Problem] = []
    for name, value in columns.items():
        if isinstance(value, list) and len(value) != n_cells:
            found.append(problem(ProblemKind.COLUMN_LENGTH, _pointer(["columns", name]),
                                 f"column {name!r} has {len(value)} elements, n_cells is {n_cells}"))
            if len(found) >= MAX_PROBLEMS:
                return found
    for name in PER_HORIZON_COLUMNS:
        rows = columns.get(name)
        if not isinstance(rows, list):
            continue
        for i, row in enumerate(rows):
            if isinstance(row, list) and len(row) != n_horizons:
                found.append(problem(ProblemKind.HORIZON_LENGTH, _pointer(["columns", name, i]),
                                     f"{name}[{i}] has {len(row)} entries, "
                                     f"horizons_s has {n_horizons}"))
                if len(found) >= MAX_PROBLEMS:
                    return found
    return found


def _semantic_problems(document: dict, horizons: list, columns: dict) -> list[Problem]:
    found: list[Problem] = []

    if any(b <= a for a, b in zip(horizons, horizons[1:])):
        found.append(problem(ProblemKind.HORIZON_ORDER, "/horizons_s",
                             f"horizons_s must ascend: {horizons}"))

    first_seen: dict[tuple[str, str, str], int] = {}
    cells = zip(columns["tx_field"], columns["rx_field"], columns["band"])
    for i, cell in enumerate(cells):
        j = first_seen.setdefault(cell, i)
        if j != i:
            tx, rx, band = cell
            found.append(problem(ProblemKind.DUPLICATE_CELL, _pointer(["columns", "tx_field", i]),
                                 f"cell {i} {tx}->{rx} {band} repeats cell {j}"))
            if len(found) >= MAX_PROBLEMS:
                return found

    times: dict[str, datetime] = {}
    for field in TIME_FIELDS:
        text = document[field]
        dt = _parse_utc(text)
        path = _pointer([field])
        if dt is None:
            found.append(problem(ProblemKind.SCHEMA, path,
                                 f"{field} {text!r} cannot be parsed as an RFC 3339 time"))
            continue
        offset = dt.utcoffset()
        if offset is None:
            found.append(problem(ProblemKind.TIME_NOT_UTC, path,
                                 f"{field} {text!r} has no UTC offset; times must be UTC"))
            continue
        if offset != timedelta(0):
            # Refused already; kept out of the checks below, whose UTC conversion overflows for
            # a non-UTC time within hours of year 1 or 9999.
            found.append(problem(ProblemKind.TIME_NOT_UTC, path,
                                 f"{field} {text!r} has offset {offset}; times must be UTC"))
            continue
        times[field] = dt

    valid_from = times.get("valid_from")
    if valid_from is not None:
        utc = valid_from.astimezone(timezone.utc)
        if utc.minute not in _QUARTER_MINUTES or utc.second or utc.microsecond:
            found.append(problem(ProblemKind.VALID_FROM_GRID, "/valid_from",
                                 f"valid_from {_fmt_time(utc)} is not on a quarter hour"))

    generated_at, valid_until = times.get("generated_at"), times.get("valid_until")
    if generated_at is not None and valid_until is not None and generated_at > valid_until:
        found.append(problem(ProblemKind.TIME_ORDER, "/generated_at",
                             f"generated_at {_fmt_time(generated_at)} is after valid_until "
                             f"{_fmt_time(valid_until)}"))
    return found
