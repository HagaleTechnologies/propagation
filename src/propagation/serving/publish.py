"""Publish v1 prediction surfaces at one stable name (PRO-30).

Each live publish writes the permanent copy `surface-YYYYMMDDTHHMMSSZ.json.gz`
(named by the surface's `valid_from`, never changed once written) and then
points `latest.json.gz` at it with a byte copy; `status.json` says what the
attempt did. A surface that fails validation, is stale, conflicts with its
slot or is older than the pointer never moves the pointer. Replays go under
`replay/` and never touch the pointer, `status.json` or retention.

This module imports only the standard library and `propagation.contract`, so
a thin host can publish without the scorer. The command that scores and then
publishes is `python -m propagation.serving.cycle`; operator notes are in
docs/publishing.md.

Output goes through `Target` (read, put, names, delete) so an object store
can be added later; `DirectoryTarget` is the only target here. The lock and
the temp-file cleanup belong to the directory and stay outside the protocol.
"""
from __future__ import annotations

import contextlib
import enum
import fcntl
import gzip
import io
import json
import os
import re
import tempfile
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol

from propagation.contract import Problem, ProblemKind, Refused, read_document, validate
from propagation.contract.problems import problem

LATEST = "latest.json.gz"
STATUS = "status.json"
LOCK = ".publish.lock"
REPLAY_DIR = "replay"
STATUS_SCHEMA = "propagation.publish-status.v1"
# "Our own" names: retention and the name check accept nothing else.
SURFACE_RE = re.compile(r"^surface-(\d{8}T\d{6}Z)\.json\.gz$")
# tempfile.mkstemp(prefix=".<name>.", suffix=".tmp") names: 8 characters from [a-z0-9_].
TEMP_RE = re.compile(
    r"^\.(?:surface-\d{8}T\d{6}Z\.json\.gz|latest\.json\.gz|status\.json)\.[a-z0-9_]{8}\.tmp$"
)
# mtime 0, no file name, XFL 2 (level 9), OS 255 (unknown): the same on every platform.
GZIP_HEADER = bytes.fromhex("1f8b08000000000002ff")
DEFAULT_KEEP_DAYS = 7
# About a century. Far below the ~739,000 days at which `now - keep_days` leaves
# datetime's range today, and checked before any write (PRO-40).
MAX_KEEP_DAYS = 36_500
# The scorer's INPUT_ORDER (a test keeps the two equal; importing it would load polars).
INPUT_NAMES: tuple[str, ...] = ("spots", "kp", "f107", "bz_gsm", "solar_wind_speed", "dst")
INPUT_STATUSES = frozenset({"ok", "too_old", "missing"})

EX_OK = 0
EX_FAILED = 1
EX_ABSTAINED = 2
EX_BUSY = 75  # EX_TEMPFAIL: another cycle holds the lock

_SLOT_FORMAT = "%Y%m%dT%H%M%SZ"
_TIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


class Reason(enum.StrEnum):
    PUBLISHED = "published"
    UNCHANGED = "unchanged"
    OLDER_THAN_LATEST = "older_than_latest"
    REPLAYED = "replayed"
    INVALID = "invalid"
    STALE = "stale"
    SLOT_TAKEN = "slot_taken"
    INPUT_ERROR = "input_error"
    WRITE_ERROR = "write_error"


FAILURES = frozenset(
    {Reason.INVALID, Reason.STALE, Reason.SLOT_TAKEN, Reason.INPUT_ERROR, Reason.WRITE_ERROR}
)
# Outcomes after which retention runs (live mode only).
_PRUNE_AFTER = frozenset({Reason.PUBLISHED, Reason.UNCHANGED, Reason.OLDER_THAN_LATEST})


class Busy(Exception):
    """Another process holds the publish lock."""


class Target(Protocol):
    """Where published files go. Names are relative keys: `latest.json.gz`,
    `status.json`, `surface-….json.gz` or `replay/surface-….json.gz`."""

    def read(self, name: str) -> bytes | None:
        """The object's bytes, or None when it does not exist."""
        ...

    def put(self, name: str, data: bytes) -> None:
        """Replace the object atomically: a reader sees the old or the new bytes."""
        ...

    def names(self) -> list[str]:
        """Top-level object names (not those under `replay/`)."""
        ...

    def delete(self, name: str) -> None:
        """Remove the object; a missing object is not an error."""
        ...


def _check_name(name: str) -> None:
    if name in (LATEST, STATUS) or SURFACE_RE.fullmatch(name):
        return
    head, sep, tail = name.partition("/")
    if head == REPLAY_DIR and sep and SURFACE_RE.fullmatch(tail):
        return
    raise ValueError(f"not a publisher file name: {name!r}")


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class DirectoryTarget:
    """A local directory. Every write goes to a temporary file in the same
    directory, is synced, renamed into place with `os.replace`, and then the
    directory is synced so the rename survives a power cut."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)

    def _path(self, name: str) -> Path:
        _check_name(name)
        return self.root / name

    def read(self, name: str) -> bytes | None:
        try:
            return self._path(name).read_bytes()
        except FileNotFoundError:
            return None

    def put(self, name: str, data: bytes) -> None:
        path = self._path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        try:
            # mkstemp creates the file 0600; give it the mode a plain open() would.
            umask = os.umask(0)
            os.umask(umask)
            os.fchmod(fd, 0o666 & ~umask)
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
        except BaseException:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp)
            raise
        _fsync_dir(path.parent)

    def names(self) -> list[str]:
        try:
            with os.scandir(self.root) as entries:
                return sorted(e.name for e in entries if e.is_file(follow_symlinks=False))
        except FileNotFoundError:
            return []

    def delete(self, name: str) -> None:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(self._path(name))

    def remove_temp_files(self) -> list[str]:
        """Delete leftover temporary files (a crashed write) at the top level
        and under `replay/`. Only names matching TEMP_RE are touched. Call it
        while holding the lock. Returns the relative names removed."""
        removed: list[str] = []
        for prefix, directory in (("", self.root), (f"{REPLAY_DIR}/", self.root / REPLAY_DIR)):
            try:
                with os.scandir(directory) as entries:
                    found = sorted(e.name for e in entries
                                   if TEMP_RE.fullmatch(e.name) and e.is_file(follow_symlinks=False))
            except FileNotFoundError:
                continue
            for entry in found:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(directory / entry)
                removed.append(prefix + entry)
        return removed


@contextlib.contextmanager
def lock(root: Path | str) -> Iterator[None]:
    """Hold `<root>/.publish.lock` with `flock` for the whole block. Raises
    Busy at once when another process holds it. The kernel drops the lock
    when its holder exits, however it exits."""
    path = Path(root) / LOCK
    fh = open(path, "a+b")  # closed in finally, which releases the lock
    try:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Busy(str(path)) from None
        yield
    finally:
        fh.close()


def encode(document: Mapping[str, Any]) -> bytes:
    """Compact JSON with sorted keys, gzipped with a fixed header, so equal
    content always gives equal bytes. Raises ValueError for NaN or infinity
    and TypeError for a value JSON cannot hold."""
    text = json.dumps(document, separators=(",", ":"), sort_keys=True, allow_nan=False).encode("utf-8")
    buf = io.BytesIO()
    # Not gzip.compress(mtime=0): it writes zlib's platform OS byte (03 on Linux).
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=9, mtime=0) as gz:
        gz.write(text)
    return buf.getvalue()


def surface_name(valid_from: datetime) -> str:
    """`surface-YYYYMMDDTHHMMSSZ.json.gz` for a slot's `valid_from`."""
    return f"surface-{valid_from.astimezone(timezone.utc).strftime(_SLOT_FORMAT)}.json.gz"


def _parse_time(value: object) -> datetime | None:
    """A UTC RFC 3339 time, or None (never raises)."""
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.upper())
    except ValueError:
        return None
    if parsed.utcoffset() != timedelta(0):
        return None
    return parsed.astimezone(timezone.utc)


def _fmt(t: datetime | None) -> str | None:
    if t is None:
        return None
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class Outcome:
    """What one publish attempt did. `file` is the relative name written,
    kept, or holding a conflict; `error_name` and `error_text` (an OS
    `strerror`, never a path) describe a failed read or write, and
    `error_operation` says which ("reading" or "writing")."""

    reason: Reason
    exit_code: int
    abstained: bool = False
    file: str | None = None
    valid_from: datetime | None = None
    latest_valid_from: datetime | None = None
    latest_moved: bool = False
    problems: tuple[Problem, ...] = ()
    pruned: tuple[str, ...] = ()
    error_name: str | None = None
    error_text: str | None = None
    document: Any = None
    error_operation: str = "writing"


def _check_keep_days(keep_days: int) -> None:
    """Refuse a retention length outside 1 to MAX_KEEP_DAYS days."""
    if not 1 <= keep_days <= MAX_KEEP_DAYS:
        raise ValueError(f"keep_days must be from 1 to {MAX_KEEP_DAYS}: {keep_days!r}")


def _abstained(document: object) -> bool:
    """True when the scorer's `inputs.abstained` says so, or when the
    surface has cells and every `p_open_pct` value is null."""
    if not isinstance(document, Mapping):
        return False
    inputs = document.get("inputs")
    if isinstance(inputs, Mapping) and inputs.get("abstained") is True:
        return True
    columns = document.get("columns")
    rows = columns.get("p_open_pct") if isinstance(columns, Mapping) else None
    if not isinstance(rows, list) or not rows:
        return False
    return all(isinstance(row, list) and all(v is None for v in row) for row in rows)


def _decode(data: bytes | None) -> object:
    """The parsed document in `data`, or None when absent or unreadable."""
    if data is None:
        return None
    try:
        return read_document(io.BytesIO(data))
    except Refused:
        return None


def _code(reason: Reason, abstained: bool) -> int:
    if reason in FAILURES:
        return EX_FAILED
    return EX_ABSTAINED if abstained else EX_OK


def _strerror(exc: OSError) -> str:
    return exc.strerror or type(exc).__name__


def publish(
    document: Mapping[str, Any],
    target: Target,
    *,
    now: datetime | None,
    replay: bool = False,
    keep_days: int = DEFAULT_KEEP_DAYS,
) -> Outcome:
    """Validate `document` and publish it to `target`.

    Live (`replay=False`, `now` required): write the permanent copy if its
    slot is free, move `latest.json.gz` to it unless the pointer already
    holds this slot or a newer one, prune copies older than `keep_days`, and
    write `status.json` last. Replay: validate without the staleness check and
    write only `replay/surface-….json.gz`. Never raises for an OS error; a
    failed write is the `write_error` outcome.

    The read-compare-write steps are not atomic across processes: a caller
    that can overlap with another publisher on the same target must hold
    `lock(root)` around the call, as `python -m propagation.serving.cycle`
    does."""
    if not replay and now is None:
        raise ValueError("a live publish needs now")
    # Before any read or write: retention runs after the pointer moves.
    _check_keep_days(keep_days)
    abstained = _abstained(document)
    valid_from = _parse_time(document.get("valid_from")) if isinstance(document, Mapping) else None

    def finish(outcome: Outcome) -> Outcome:
        if replay:
            return outcome
        assert now is not None
        try:
            record_attempt(target, outcome, now)
        except OSError as exc:
            if outcome.reason in FAILURES:
                return outcome
            return Outcome(Reason.WRITE_ERROR, EX_FAILED, abstained, outcome.file, outcome.valid_from,
                           outcome.latest_valid_from, outcome.latest_moved, outcome.problems,
                           outcome.pruned, STATUS, _strerror(exc), document)
        return outcome

    # 1. Encode, then validate the exact bytes a consumer will decode.
    try:
        data = encode(document)
    except (ValueError, TypeError) as exc:
        bad = problem(ProblemKind.BAD_JSON, "", f"cannot encode as JSON: {exc}")
        return finish(Outcome(Reason.INVALID, EX_FAILED, abstained, valid_from=valid_from,
                              problems=(bad,), document=document))
    try:
        parsed = read_document(io.BytesIO(data))
    except Refused as refused:
        problems: tuple[Problem, ...] = (refused.problem,)
    else:
        problems = tuple(validate(parsed, None if replay else now))
    if problems:
        stale = len(problems) == 1 and problems[0].kind is ProblemKind.STALE
        reason = Reason.STALE if stale else Reason.INVALID
        return finish(Outcome(reason, EX_FAILED, abstained, valid_from=valid_from,
                              problems=problems, document=document))
    assert isinstance(parsed, dict)
    valid_from = _parse_time(parsed["valid_from"])
    assert valid_from is not None  # validate() refused anything else
    name = surface_name(valid_from)

    if replay:
        rel = f"{REPLAY_DIR}/{name}"
        operation = "reading"
        try:
            existing = target.read(rel)
            if existing is not None:
                if _decode(existing) == parsed:
                    return Outcome(Reason.UNCHANGED, _code(Reason.UNCHANGED, abstained), abstained,
                                   rel, valid_from, document=document)
                return Outcome(Reason.SLOT_TAKEN, EX_FAILED, abstained, rel, valid_from, document=document)
            operation = "writing"
            target.put(rel, data)
        except OSError as exc:
            return Outcome(Reason.WRITE_ERROR, EX_FAILED, abstained, rel, valid_from,
                           error_name=rel, error_text=_strerror(exc), document=document,
                           error_operation=operation)
        return Outcome(Reason.REPLAYED, _code(Reason.REPLAYED, abstained), abstained, rel, valid_from,
                       document=document)

    assert now is not None
    latest_valid_from: datetime | None = None
    moved = False
    # The file and the operation a failed read or write reports.
    current, operation = LATEST, "reading"
    try:
        # 2. Read the pointer and the slot's file.
        latest_doc = _decode(target.read(LATEST))
        if isinstance(latest_doc, dict):
            latest_valid_from = _parse_time(latest_doc.get("valid_from"))
        current = name
        slot_bytes = target.read(name)

        # 3. The slot checks: a different surface for this slot is refused before any write.
        if slot_bytes is not None and _decode(slot_bytes) != parsed:
            return finish(Outcome(Reason.SLOT_TAKEN, EX_FAILED, abstained, name, valid_from,
                                  latest_valid_from, document=document))
        if latest_valid_from == valid_from and latest_doc != parsed:
            return finish(Outcome(Reason.SLOT_TAKEN, EX_FAILED, abstained, LATEST, valid_from,
                                  latest_valid_from, document=document))

        # 4. The permanent copy first.
        if slot_bytes is None:
            operation = "writing"
            target.put(name, data)
            slot_bytes = data

        # 5. Then the pointer, as a byte copy of the permanent file.
        if latest_valid_from is None or latest_valid_from < valid_from:
            current, operation = LATEST, "writing"
            target.put(LATEST, slot_bytes)
            moved = True
            reason = Reason.PUBLISHED
            pointer = valid_from
        elif latest_valid_from == valid_from:
            reason = Reason.UNCHANGED
            pointer = valid_from
        else:
            reason = Reason.OLDER_THAN_LATEST
            pointer = latest_valid_from
    except OSError as exc:
        return finish(Outcome(Reason.WRITE_ERROR, EX_FAILED, abstained, name, valid_from,
                              valid_from if moved else latest_valid_from, moved,
                              error_name=current, error_text=_strerror(exc), document=document,
                              error_operation=operation))

    # 6. Retention, anchored on the pointer and never on a future clock.
    pruned = prune(target, keep_days, min(pointer, now))
    # 7. status.json last.
    return finish(Outcome(reason, _code(reason, abstained), abstained, name, valid_from,
                          latest_valid_from, moved, pruned=pruned, document=document))


def prune(target: Target, keep_days: int, now: datetime) -> tuple[str, ...]:
    """Delete top-level `surface-*.json.gz` copies whose slot time is before
    `now - keep_days`. Nothing else is ever deleted, and a failed delete is
    skipped (the next run tries again). Returns the names deleted. Raises
    ValueError, before touching `target`, unless 1 <= keep_days <= MAX_KEEP_DAYS."""
    _check_keep_days(keep_days)
    if keep_days >= now.toordinal():
        # The cutoff would fall before 0001-01-01, earlier than any file's slot.
        return ()
    cutoff = now - timedelta(days=keep_days)
    try:
        names = target.names()
    except OSError:
        return ()
    deleted: list[str] = []
    for name in sorted(names):
        m = SURFACE_RE.fullmatch(name)
        if m is None:
            continue
        try:
            slot = datetime.strptime(m.group(1), _SLOT_FORMAT).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        if slot >= cutoff:
            continue
        try:
            target.delete(name)
        except OSError:
            continue
        deleted.append(name)
    return tuple(deleted)


# --- status.json ---------------------------------------------------------


def _time_or_none(value: object) -> str | None:
    return _fmt(_parse_time(value))


def _int_or_none(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _inputs_summary(document: object) -> dict[str, dict[str, Any]] | None:
    """`age_s`, `limit_s` and `status` per input from the surface's `inputs`
    block. Feed error text and anything else in the block is dropped."""
    if not isinstance(document, dict) or not isinstance(document.get("inputs"), dict):
        return None
    block = document["inputs"]
    out: dict[str, dict[str, Any]] = {}
    for name in INPUT_NAMES:
        entry = block.get(name)
        if not isinstance(entry, dict):
            continue
        status = entry.get("status")
        out[name] = {
            "age_s": _int_or_none(entry.get("age_s")),
            "limit_s": _int_or_none(entry.get("limit_s")),
            "status": status if isinstance(status, str) and status in INPUT_STATUSES else None,
        }
    return out


def _clean_success(value: object) -> dict[str, Any] | None:
    """A previous `last_success` carried over only when every value is in the
    closed vocabulary; anything else counts as absent."""
    if not isinstance(value, dict) or set(value) != {
        "at", "surface_valid_from", "surface_generated_at", "file", "abstained",
    }:
        return None
    for key in ("at", "surface_valid_from", "surface_generated_at"):
        if not (isinstance(value[key], str) and _TIME_RE.fullmatch(value[key])):
            return None
    if not (isinstance(value["file"], str) and SURFACE_RE.fullmatch(value["file"])):
        return None
    if not isinstance(value["abstained"], bool):
        return None
    return dict(value)


def _previous_success(target: Target) -> dict[str, Any] | None:
    try:
        data = target.read(STATUS)
    except OSError:
        return None
    if data is None:
        return None
    try:
        status = json.loads(data)
    except (ValueError, RecursionError):
        return None
    if not isinstance(status, dict) or status.get("schema") != STATUS_SCHEMA:
        return None
    return _clean_success(status.get("last_success"))


def record_attempt(target: Target, outcome: Outcome, now: datetime) -> None:
    """Rewrite `status.json` for this attempt. Every string in it is a time,
    a reason, a problem kind, an input status, a surface file name or the
    schema id: no message text, path or host name. `last_success` moves only
    when the pointer moved. Raises OSError when the write fails."""
    document = outcome.document
    generated_at = _time_or_none(document.get("generated_at")) if isinstance(document, dict) else None
    kinds = sorted({p.kind.value for p in outcome.problems}) \
        if outcome.reason in (Reason.INVALID, Reason.STALE) else []
    last_success = _previous_success(target)
    if outcome.reason is Reason.PUBLISHED and outcome.file and SURFACE_RE.fullmatch(outcome.file):
        last_success = {
            "at": _fmt(now),
            "surface_valid_from": _fmt(outcome.valid_from),
            "surface_generated_at": generated_at,
            "file": outcome.file,
            "abstained": outcome.abstained,
        }
    status = {
        "schema": STATUS_SCHEMA,
        "last_attempt": {
            "at": _fmt(now),
            "reason": outcome.reason.value,
            "exit_code": outcome.exit_code,
            "abstained": outcome.abstained,
            "surface_valid_from": _fmt(outcome.valid_from),
            "surface_generated_at": generated_at,
            "problem_kinds": kinds,
            "inputs": _inputs_summary(document),
        },
        "last_success": last_success,
    }
    target.put(STATUS, (json.dumps(status, indent=2, sort_keys=True) + "\n").encode("utf-8"))


__all__ = [
    "DEFAULT_KEEP_DAYS",
    "EX_ABSTAINED",
    "EX_BUSY",
    "EX_FAILED",
    "EX_OK",
    "FAILURES",
    "GZIP_HEADER",
    "INPUT_NAMES",
    "LATEST",
    "LOCK",
    "MAX_KEEP_DAYS",
    "REPLAY_DIR",
    "STATUS",
    "STATUS_SCHEMA",
    "SURFACE_RE",
    "TEMP_RE",
    "Busy",
    "DirectoryTarget",
    "Outcome",
    "Reason",
    "Target",
    "encode",
    "lock",
    "prune",
    "publish",
    "record_attempt",
    "surface_name",
]
