"""One publish cycle (PRO-30): score recent spots, validate the surface and
publish it at a stable name. An outside scheduler (cron, launchd) runs it
every 15 minutes; it is not a daemon.

    python -m propagation.serving.cycle --bundle DIR --spots-dir DIR \
        --space-weather PATH|live --out-dir DIR [--keep-days N] \
        [--replay --now TIME]

Exit codes: 0 published, unchanged, kept (older than latest) or replayed;
2 the same but the surface abstained (every `p_open_pct` null); 1 failed
(invalid, stale, slot taken, input error or write error); 64 usage error;
75 another cycle holds `<out-dir>/.publish.lock` (nothing read or written).

A live cycle always uses the system clock: it reads the clock once before
scoring and once after, and the second reading is the staleness and status
time. `--replay --now TIME` scores a past time and writes only under
`replay/`. Operator notes are in docs/publishing.md.
"""
from __future__ import annotations

import argparse
import contextlib
import os
import sys
from collections.abc import Callable, Sequence
from datetime import datetime, timezone

from propagation.contract.cli import _now_arg, _Parser
from propagation.serving.publish import (
    DEFAULT_KEEP_DAYS,
    EX_BUSY,
    EX_FAILED,
    LATEST,
    LOCK,
    MAX_KEEP_DAYS,
    Busy,
    DirectoryTarget,
    Outcome,
    Reason,
    lock,
    publish,
    record_attempt,
)
from propagation.serving.score import ScoreInputError, ScoreResult, _summary_lines, run_score

PROG = "python -m propagation.serving.cycle"
_MAX_PRINTED_PROBLEMS = 20

Clock = Callable[[], datetime]


def _keep_days_arg(value: str) -> int:
    try:
        days = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"--keep-days must be a whole number: {value!r}") from None
    if days < 1:
        raise argparse.ArgumentTypeError(f"--keep-days must be at least 1: {value!r}")
    if days > MAX_KEEP_DAYS:
        raise argparse.ArgumentTypeError(f"--keep-days must be at most {MAX_KEEP_DAYS}: {value!r}")
    return days


def _build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog=PROG, description="Score, validate and publish one v1 prediction surface.")
    parser.add_argument("--bundle", required=True, help="model bundle directory")
    parser.add_argument("--spots-dir", required=True,
                        help="directory of hourly <source>-YYYY-MM-DDTHH.parquet files")
    parser.add_argument("--space-weather", required=True,
                        help="OMNI2-shaped Parquet frame, or 'live' for NOAA SWPC's feeds")
    parser.add_argument("--out-dir", required=True,
                        help="the publish directory (created if missing)")
    parser.add_argument("--keep-days", type=_keep_days_arg, default=DEFAULT_KEEP_DAYS,
                        help=f"whole days of surface-*.json.gz files to keep "
                             f"(1 to {MAX_KEEP_DAYS}, default {DEFAULT_KEEP_DAYS})")
    parser.add_argument("--replay", action="store_true",
                        help="score a past time (--now) and write only under replay/")
    parser.add_argument("--now", type=_now_arg, default=None,
                        help="RFC 3339 time with an offset; only with --replay")
    return parser


def _system_clock() -> datetime:
    return datetime.now(timezone.utc)


def _fmt(t: datetime | None) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if t is not None else "-"


def _fail(message: str) -> int:
    print(f"failed: {message}", file=sys.stderr)
    return EX_FAILED


def _report(outcome: Outcome, result: ScoreResult) -> None:
    """Print one line naming what happened; for a published or replayed
    surface, the scorer's summary after it. Failures go to standard error."""
    reason = outcome.reason
    if reason is Reason.PUBLISHED:
        head, detail = f"published: {outcome.file} -> {LATEST}", True
    elif reason is Reason.REPLAYED:
        head, detail = f"replayed: {outcome.file} ({LATEST} untouched)", True
    elif reason is Reason.UNCHANGED:
        head, detail = f"unchanged: {outcome.file} already holds this surface", False
    elif reason is Reason.OLDER_THAN_LATEST:
        head = f"kept: {LATEST} holds {_fmt(outcome.latest_valid_from)}, newer than {outcome.file}"
        detail = False
    else:
        _report_failure(outcome)
        return
    print(head)
    if detail:
        for line in _summary_lines("", result)[1:]:
            print(line)
    if outcome.pruned:
        print(f"  pruned {len(outcome.pruned)} files")


def _report_failure(outcome: Outcome) -> None:
    reason = outcome.reason
    pointer = f"{LATEST} unchanged"
    if outcome.latest_moved:
        pointer = f"{LATEST} now holds {_fmt(outcome.valid_from)}"
    if reason is Reason.INVALID:
        head = f"the surface breaks the contract ({len(outcome.problems)} problems)"
    elif reason is Reason.STALE:
        head = f"the surface is stale ({len(outcome.problems)} problems)"
    elif reason is Reason.SLOT_TAKEN:
        head = f"{outcome.file} already holds a different surface for {_fmt(outcome.valid_from)}"
    else:  # WRITE_ERROR: a failed read or write
        head = f"{outcome.error_operation} {outcome.error_name}: {outcome.error_text}"
    print(f"failed: {head}; {pointer}", file=sys.stderr)
    for p in outcome.problems[:_MAX_PRINTED_PROBLEMS]:
        print(f"  {p}", file=sys.stderr)


def _run(args: argparse.Namespace, target: DirectoryTarget, clock: Clock) -> int:
    replay: bool = args.replay
    scored_at = args.now if replay else clock()
    try:
        result = run_score(args.bundle, args.spots_dir, args.space_weather, scored_at)
    except ScoreInputError as exc:
        if not replay:
            # status.json gets the reason code only; the message may name a local path.
            with contextlib.suppress(OSError):
                record_attempt(target, Outcome(Reason.INPUT_ERROR, EX_FAILED), clock())
        return _fail(str(exc))
    outcome = publish(result.document, target, now=None if replay else clock(), replay=replay,
                      keep_days=args.keep_days)
    _report(outcome, result)
    return outcome.exit_code


def main(argv: Sequence[str] | None = None, *, clock: Clock | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.now is not None and not args.replay:
        parser.error("--now needs --replay (a live cycle always uses the clock)")
    if args.replay and args.now is None:
        parser.error("--replay needs --now")
    if args.replay and args.space_weather == "live":
        parser.error("--replay needs a Parquet --space-weather; the live feeds hold only recent values")

    out_dir: str = args.out_dir
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError as exc:
        return _fail(f"output directory {out_dir}: {exc.strerror}")
    target = DirectoryTarget(out_dir)
    with contextlib.ExitStack() as stack:
        try:
            stack.enter_context(lock(out_dir))
        except Busy:
            print(f"busy: another cycle holds {os.path.join(out_dir, LOCK)}")
            return EX_BUSY
        except OSError as exc:
            return _fail(f"output directory {out_dir}: {exc.strerror}")
        with contextlib.suppress(OSError):
            target.remove_temp_files()
        return _run(args, target, clock or _system_clock)


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = ["PROG", "main"]
