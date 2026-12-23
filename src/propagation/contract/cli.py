"""`python -m propagation.contract validate PATH [--now TIME]` (PRO-28).

Exit codes: 0 valid, 1 refused, 2 well formed but stale, 64 command-line usage error (argparse's
own 2 would read as "stale").
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import NoReturn

from propagation.contract.problems import MAX_PROBLEMS, Problem, Refused
from propagation.contract.read import read_document
from propagation.contract.validate import _as_int, _fmt_time, _parse_utc, exit_code, validate

EX_USAGE = 64
PROG = "python -m propagation.contract"


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(EX_USAGE, f"{self.prog}: error: {message}\n")


def _now_arg(value: str) -> datetime:
    if value == "now":
        return datetime.now(timezone.utc)
    try:
        parsed = datetime.fromisoformat(value.upper())
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--now needs an RFC 3339 time with a UTC offset, for example "
            f"2026-07-06T22:25:00Z: {value!r}") from None
    if parsed.utcoffset() is None:
        raise argparse.ArgumentTypeError(
            f"--now needs a UTC offset, for example 2026-07-06T22:25:00Z: {value!r}")
    try:
        return parsed.astimezone(timezone.utc)
    except OverflowError:
        raise argparse.ArgumentTypeError(f"--now is out of range in UTC: {value!r}") from None


def _build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog=PROG, description="Check a v1 prediction-surface file.")
    sub = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)
    check = sub.add_parser("validate", help="validate one surface file (plain or gzipped JSON)")
    check.add_argument("path", help="the surface file, or - for standard input")
    check.add_argument("--now", type=_now_arg, default=None,
                       help="RFC 3339 time with an offset, or 'now' for the clock; "
                            "without it staleness is not checked")
    return parser


def _printable(value: object) -> str:
    return value if isinstance(value, str) and value.isprintable() else repr(value)


def _escaped(text: str) -> str:
    """Backslash-escape non-printable characters (paths hold untrusted object keys)."""
    if text.isprintable():
        return text
    return "".join(c if c.isprintable() else c.encode("unicode_escape").decode("ascii")
                   for c in text)


def _summary(document: dict) -> str:
    model = document.get("model") or {}
    n_cells = _as_int(document.get("n_cells"))
    valid_until = _parse_utc(document["valid_until"])
    until = _fmt_time(valid_until) if valid_until is not None else _printable(document["valid_until"])
    return (f"  model {_printable(model.get('id'))} version {_printable(model.get('version'))}, "
            f"{n_cells} cells, valid until {until}")


def _refused_header(path: str, problems: Sequence[Problem]) -> str:
    n = len(problems)
    if n >= MAX_PROBLEMS:
        return f"refused: {_escaped(path)} (first {MAX_PROBLEMS} problems)"
    return f"refused: {_escaped(path)} ({n} problem{'s' if n != 1 else ''})"


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    path: str = args.path
    try:
        document = read_document(sys.stdin.buffer if path == "-" else path)
    except Refused as refused:
        print(_refused_header(path, [refused.problem]))
        print(f"  {_escaped(str(refused.problem))}")
        return 1
    problems = validate(document, now=args.now)
    code = exit_code(problems)
    if code == 1:
        print(_refused_header(path, problems))
        for p in problems:
            print(f"  {_escaped(str(p))}")
        return code
    assert isinstance(document, dict)  # validate() refuses anything else
    print(f"{'valid' if code == 0 else 'stale'}: {_escaped(path)}")
    print(_summary(document))
    if code == 2:
        print(f"  {_escaped(str(problems[0]))}")
    elif args.now is None:
        print("  staleness not checked (pass --now to check it)")
    return code
