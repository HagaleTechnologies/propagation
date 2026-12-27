"""The publisher's rules (PRO-30 AC1-AC14, PRO-40 AC3): the permanent copy,
the stable pointer, status.json, retention and the output interface."""
from __future__ import annotations

import copy
import gzip
import io
import json
import os
import re
import stat
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import propagation.serving.publish as publish_mod
from propagation.contract import ProblemKind, read_document
from propagation.serving.publish import (
    DEFAULT_KEEP_DAYS,
    INPUT_NAMES,
    LATEST,
    MAX_KEEP_DAYS,
    STATUS,
    STATUS_SCHEMA,
    SURFACE_RE,
    DirectoryTarget,
    Reason,
    encode,
    prune,
    publish,
)

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = REPO / "contracts" / "examples"
TIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


def _t(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def _fmt(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def _shift(example: str, valid_from: str, generated_offset_s: int) -> dict:
    doc = json.loads((EXAMPLES / example).read_text(encoding="utf-8"))
    start = _t(valid_from)
    doc["valid_from"] = _fmt(start)
    doc["valid_until"] = _fmt(start + timedelta(minutes=30))
    doc["generated_at"] = _fmt(start + timedelta(seconds=generated_offset_s))
    return doc


def _surface(valid_from: str, generated_offset_s: int = 120) -> dict:
    return _shift("valid.json", valid_from, generated_offset_s)


def _abstaining(valid_from: str) -> dict:
    return _shift("abstaining.json", valid_from, 120)


def _status(root: Path) -> dict:
    return json.loads((root / STATUS).read_text(encoding="utf-8"))


class RecordingTarget(DirectoryTarget):
    def __init__(self, root):
        super().__init__(root)
        self.puts: list[str] = []

    def put(self, name, data):
        self.puts.append(name)
        super().put(name, data)


class CrashOnPointer(DirectoryTarget):
    def put(self, name, data):
        if name == LATEST:
            raise OSError(28, "No space left on device")
        super().put(name, data)


class DictTarget:
    """In memory, implementing only the four protocol methods."""

    def __init__(self):
        self.objects: dict[str, bytes] = {}

    def read(self, name):
        return self.objects.get(name)

    def put(self, name, data):
        self.objects[name] = bytes(data)

    def names(self):
        return sorted(n for n in self.objects if "/" not in n)

    def delete(self, name):
        self.objects.pop(name, None)


def _temp_files(root: Path) -> list[str]:
    return [str(p.relative_to(root)) for p in root.rglob("*.tmp")]


ALLOWED_STRINGS = (
    {r.value for r in Reason} | {k.value for k in ProblemKind} | {"ok", "too_old", "missing", STATUS_SCHEMA}
)


def _assert_closed_vocabulary(status: dict) -> None:
    assert set(status) == {"schema", "last_attempt", "last_success"}
    assert status["schema"] == STATUS_SCHEMA
    attempt = status["last_attempt"]
    assert set(attempt) == {
        "at", "reason", "exit_code", "abstained", "surface_valid_from", "surface_generated_at",
        "problem_kinds", "inputs",
    }
    success = status["last_success"]
    assert success is None or set(success) == {
        "at", "surface_valid_from", "surface_generated_at", "file", "abstained",
    }
    inputs = attempt["inputs"]
    if inputs is not None:
        assert set(inputs) <= set(INPUT_NAMES)
        for entry in inputs.values():
            assert set(entry) == {"age_s", "limit_s", "status"}

    def walk(value):
        if isinstance(value, dict):
            for v in value.values():
                walk(v)
        elif isinstance(value, list):
            for v in value:
                walk(v)
        elif isinstance(value, str):
            assert TIME_RE.fullmatch(value) or value in ALLOWED_STRINGS or SURFACE_RE.fullmatch(value), value

    walk(status)


# --- AC1 -----------------------------------------------------------------


def test_good_surface_is_published(tmp_path):
    doc = _surface("2026-01-20T12:00:00Z")
    out = publish(doc, DirectoryTarget(tmp_path), now=_t("2026-01-20T12:05:30Z"))
    assert out.reason is Reason.PUBLISHED and out.exit_code == 0
    copy_path = tmp_path / "surface-20260120T120000Z.json.gz"
    latest = tmp_path / LATEST
    assert copy_path.read_bytes() == latest.read_bytes()
    assert read_document(copy_path) == doc
    assert read_document(latest) == doc
    status = _status(tmp_path)
    assert status["last_attempt"]["reason"] == "published"
    assert status["last_attempt"]["exit_code"] == 0
    assert status["last_success"]["surface_valid_from"] == "2026-01-20T12:00:00Z"
    assert status["last_success"]["file"] == "surface-20260120T120000Z.json.gz"
    _assert_closed_vocabulary(status)


# --- AC2 -----------------------------------------------------------------


def _published_noon(root: Path, target=None):
    target = target or DirectoryTarget(root)
    out = publish(_surface("2026-01-20T12:00:00Z"), target, now=_t("2026-01-20T12:05:30Z"))
    assert out.reason is Reason.PUBLISHED
    return (root / LATEST).read_bytes()


def test_invalid_surface_never_replaces_latest(tmp_path):
    before = _published_noon(tmp_path)
    bad = _surface("2026-01-20T12:15:00Z")
    bad["columns"]["band"].pop()
    out = publish(bad, DirectoryTarget(tmp_path), now=_t("2026-01-20T12:20:00Z"))
    assert out.reason is Reason.INVALID and out.exit_code == 1
    assert [p.kind.value for p in out.problems] == ["column_length"]
    assert (tmp_path / LATEST).read_bytes() == before
    assert not (tmp_path / "surface-20260120T121500Z.json.gz").exists()
    status = _status(tmp_path)
    assert status["last_attempt"]["reason"] == "invalid"
    assert status["last_attempt"]["exit_code"] == 1
    assert status["last_attempt"]["problem_kinds"] == ["column_length"]
    assert status["last_success"]["surface_valid_from"] == "2026-01-20T12:00:00Z"
    _assert_closed_vocabulary(status)


def test_stale_surface_never_replaces_latest(tmp_path):
    before = _published_noon(tmp_path)
    out = publish(_surface("2026-01-20T12:15:00Z"), DirectoryTarget(tmp_path),
                  now=_t("2026-01-20T12:46:00Z"))
    assert out.reason is Reason.STALE and out.exit_code == 1
    assert (tmp_path / LATEST).read_bytes() == before
    assert not (tmp_path / "surface-20260120T121500Z.json.gz").exists()
    status = _status(tmp_path)
    assert status["last_attempt"]["reason"] == "stale"
    assert status["last_attempt"]["problem_kinds"] == ["stale"]
    assert status["last_success"]["surface_valid_from"] == "2026-01-20T12:00:00Z"


def test_unencodable_document_is_invalid(tmp_path):
    doc = _surface("2026-01-20T12:00:00Z")
    doc["columns"]["p_open_pct"][0][0] = float("nan")
    out = publish(doc, DirectoryTarget(tmp_path), now=_t("2026-01-20T12:05:00Z"))
    assert out.reason is Reason.INVALID and out.exit_code == 1
    assert [p.kind.value for p in out.problems] == ["bad_json"]
    assert not list(tmp_path.glob("surface-*"))
    assert not (tmp_path / LATEST).exists()
    assert _status(tmp_path)["last_attempt"]["problem_kinds"] == ["bad_json"]


# --- AC3 -----------------------------------------------------------------


def test_older_surface_never_moves_latest_back(tmp_path):
    target = DirectoryTarget(tmp_path)
    first = publish(_surface("2026-01-20T12:15:00Z"), target, now=_t("2026-01-20T12:20:00Z"))
    assert first.reason is Reason.PUBLISHED
    pointer = (tmp_path / LATEST).read_bytes()
    out = publish(_surface("2026-01-20T12:00:00Z"), target, now=_t("2026-01-20T12:21:00Z"))
    assert out.reason is Reason.OLDER_THAN_LATEST and out.exit_code == 0
    assert (tmp_path / LATEST).read_bytes() == pointer
    assert (tmp_path / "surface-20260120T120000Z.json.gz").exists()
    status = _status(tmp_path)
    assert status["last_attempt"]["reason"] == "older_than_latest"
    assert status["last_success"]["surface_valid_from"] == "2026-01-20T12:15:00Z"


def test_delayed_surface_for_a_taken_slot_is_refused(tmp_path):
    target = DirectoryTarget(tmp_path)
    publish(_surface("2026-01-20T12:00:00Z"), target, now=_t("2026-01-20T12:05:00Z"))
    publish(_surface("2026-01-20T12:15:00Z"), target, now=_t("2026-01-20T12:20:00Z"))
    pointer = (tmp_path / LATEST).read_bytes()
    noon_copy = (tmp_path / "surface-20260120T120000Z.json.gz").read_bytes()
    out = publish(_surface("2026-01-20T12:00:00Z", 300), target, now=_t("2026-01-20T12:21:00Z"))
    assert out.reason is Reason.SLOT_TAKEN and out.exit_code == 1
    assert (tmp_path / LATEST).read_bytes() == pointer
    assert (tmp_path / "surface-20260120T120000Z.json.gz").read_bytes() == noon_copy
    assert _status(tmp_path)["last_attempt"]["reason"] == "slot_taken"


# --- AC4 -----------------------------------------------------------------


def test_replay_writes_under_replay_only(tmp_path):
    _published_noon(tmp_path)
    latest = (tmp_path / LATEST).read_bytes()
    status = (tmp_path / STATUS).read_bytes()
    old = _surface("2025-12-20T12:00:00Z")
    out = publish(old, DirectoryTarget(tmp_path), now=None, replay=True)
    assert out.reason is Reason.REPLAYED and out.exit_code == 0
    assert out.file == "replay/surface-20251220T120000Z.json.gz"
    assert read_document(tmp_path / "replay" / "surface-20251220T120000Z.json.gz") == old
    assert (tmp_path / LATEST).read_bytes() == latest
    assert (tmp_path / STATUS).read_bytes() == status
    assert not list(tmp_path.glob("surface-20251220*"))
    again = publish(old, DirectoryTarget(tmp_path), now=None, replay=True)
    assert again.reason is Reason.UNCHANGED and again.exit_code == 0
    live = publish(old, DirectoryTarget(tmp_path), now=_t("2026-01-20T12:22:00Z"))
    assert live.reason is Reason.STALE
    assert (tmp_path / LATEST).read_bytes() == latest
    with pytest.raises(ValueError):
        publish(old, DirectoryTarget(tmp_path), now=None)


# --- AC5 -----------------------------------------------------------------


def test_put_syncs_file_then_renames_then_syncs_directory(tmp_path, monkeypatch):
    calls: list[tuple[str, str]] = []
    real_fsync, real_replace = os.fsync, os.replace

    def fsync(fd):
        calls.append(("fsync", "dir" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file"))
        return real_fsync(fd)

    def replace(src, dst):
        calls.append(("replace", Path(dst).name))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(os, "replace", replace)
    DirectoryTarget(tmp_path).put(LATEST, b"x")
    assert calls == [("fsync", "file"), ("replace", LATEST), ("fsync", "dir")]


def test_permanent_copy_is_written_before_the_pointer(tmp_path):
    target = RecordingTarget(tmp_path)
    publish(_surface("2026-01-20T12:00:00Z"), target, now=_t("2026-01-20T12:05:00Z"))
    assert target.puts == ["surface-20260120T120000Z.json.gz", LATEST, STATUS]


def test_files_get_the_umask_mode(tmp_path):
    old = os.umask(0o022)
    try:
        publish(_surface("2026-01-20T12:00:00Z"), DirectoryTarget(tmp_path), now=_t("2026-01-20T12:05:00Z"))
    finally:
        os.umask(old)
    for name in ("surface-20260120T120000Z.json.gz", LATEST, STATUS):
        assert (tmp_path / name).stat().st_mode & 0o777 == 0o644, name


def test_failed_put_leaves_old_file_and_no_temp(tmp_path, monkeypatch):
    target = DirectoryTarget(tmp_path)
    target.put(LATEST, b"old")

    def boom(src, dst):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        target.put(LATEST, b"new")
    assert (tmp_path / LATEST).read_bytes() == b"old"
    assert _temp_files(tmp_path) == []


# --- AC6 -----------------------------------------------------------------


def test_crash_between_copy_and_pointer_recovers_on_rerun(tmp_path):
    noon = _published_noon(tmp_path)
    doc = _surface("2026-01-20T12:15:00Z")
    out = publish(doc, CrashOnPointer(tmp_path), now=_t("2026-01-20T12:20:00Z"))
    assert out.reason is Reason.WRITE_ERROR and out.exit_code == 1
    assert out.error_name == LATEST and out.error_text == "No space left on device"
    assert (tmp_path / LATEST).read_bytes() == noon
    assert (tmp_path / "surface-20260120T121500Z.json.gz").exists()
    assert _status(tmp_path)["last_attempt"]["reason"] == "write_error"
    _assert_closed_vocabulary(_status(tmp_path))
    assert _temp_files(tmp_path) == []
    again = publish(doc, DirectoryTarget(tmp_path), now=_t("2026-01-20T12:21:00Z"))
    assert again.reason is Reason.PUBLISHED
    assert read_document(tmp_path / LATEST)["valid_from"] == "2026-01-20T12:15:00Z"
    assert (tmp_path / LATEST).read_bytes() == (tmp_path / "surface-20260120T121500Z.json.gz").read_bytes()


# --- AC7 -----------------------------------------------------------------


def test_identical_republish_is_a_no_op(tmp_path):
    doc = _surface("2026-01-20T12:00:00Z")
    publish(doc, DirectoryTarget(tmp_path), now=_t("2026-01-20T12:05:00Z"))
    copy_path = tmp_path / "surface-20260120T120000Z.json.gz"
    before = (copy_path.read_bytes(), copy_path.stat().st_mtime_ns, (tmp_path / LATEST).read_bytes())
    target = RecordingTarget(tmp_path)
    out = publish(copy.deepcopy(doc), target, now=_t("2026-01-20T12:06:00Z"))
    assert out.reason is Reason.UNCHANGED and out.exit_code == 0
    after = (copy_path.read_bytes(), copy_path.stat().st_mtime_ns, (tmp_path / LATEST).read_bytes())
    assert after == before
    assert target.puts == [STATUS]


def test_same_slot_different_content_is_refused(tmp_path):
    publish(_surface("2026-01-20T12:00:00Z"), DirectoryTarget(tmp_path), now=_t("2026-01-20T12:05:00Z"))
    copy_path = tmp_path / "surface-20260120T120000Z.json.gz"
    before = (copy_path.read_bytes(), (tmp_path / LATEST).read_bytes())
    out = publish(_surface("2026-01-20T12:00:00Z", 180), DirectoryTarget(tmp_path),
                  now=_t("2026-01-20T12:06:00Z"))
    assert out.reason is Reason.SLOT_TAKEN and out.exit_code == 1
    assert (copy_path.read_bytes(), (tmp_path / LATEST).read_bytes()) == before


def test_no_op_compares_content_not_gzip_bytes(tmp_path):
    doc = _surface("2026-01-20T12:00:00Z")
    text = json.dumps(doc).encode("utf-8")
    other = gzip.compress(text, mtime=0)
    (tmp_path / "surface-20260120T120000Z.json.gz").write_bytes(other)
    (tmp_path / LATEST).write_bytes(other)
    assert other != encode(doc)
    out = publish(doc, DirectoryTarget(tmp_path), now=_t("2026-01-20T12:05:00Z"))
    assert out.reason is Reason.UNCHANGED


# --- AC8 -----------------------------------------------------------------


def test_gzip_bytes_depend_on_content_only():
    doc = _surface("2026-01-20T12:00:00Z")
    first = encode(doc)
    assert encode(doc) == first
    reversed_doc = dict(reversed(list(doc.items())))
    assert list(reversed_doc) != list(doc)
    assert encode(reversed_doc) == first
    assert first[:10].hex() == "1f8b08000000000002ff"
    assert read_document(io.BytesIO(first)) == doc


# --- AC10 ----------------------------------------------------------------


def _reason_sequence(root: Path, reason: Reason) -> None:
    target = DirectoryTarget(root)
    noon = _surface("2026-01-20T12:00:00Z")
    publish(noon, target, now=_t("2026-01-20T12:05:00Z"))
    if reason is Reason.UNCHANGED:
        publish(noon, target, now=_t("2026-01-20T12:06:00Z"))
    elif reason is Reason.OLDER_THAN_LATEST:
        publish(_surface("2026-01-20T12:15:00Z"), target, now=_t("2026-01-20T12:20:00Z"))
        (root / "surface-20260120T120000Z.json.gz").unlink()
        publish(noon, target, now=_t("2026-01-20T12:21:00Z"))
    elif reason is Reason.INVALID:
        bad = _surface("2026-01-20T12:15:00Z")
        bad["columns"]["band"].pop()
        publish(bad, target, now=_t("2026-01-20T12:20:00Z"))
    elif reason is Reason.STALE:
        publish(_surface("2026-01-20T12:15:00Z"), target, now=_t("2026-01-20T13:00:00Z"))
    elif reason is Reason.SLOT_TAKEN:
        publish(_surface("2026-01-20T12:00:00Z", 200), target, now=_t("2026-01-20T12:06:00Z"))
    elif reason is Reason.INPUT_ERROR:
        publish_mod.record_attempt(target, publish_mod.Outcome(Reason.INPUT_ERROR, 1), _t("2026-01-20T12:20:00Z"))
    elif reason is Reason.WRITE_ERROR:
        publish(_surface("2026-01-20T12:15:00Z"), CrashOnPointer(root), now=_t("2026-01-20T12:20:00Z"))


@pytest.mark.parametrize("reason", [r for r in Reason if r is not Reason.REPLAYED])
def test_status_uses_a_closed_vocabulary(tmp_path, reason):
    _reason_sequence(tmp_path, reason)
    status = _status(tmp_path)
    assert status["last_attempt"]["reason"] == reason.value
    _assert_closed_vocabulary(status)
    assert status["last_success"]["surface_valid_from"] == "2026-01-20T12:00:00Z" or reason in (
        Reason.OLDER_THAN_LATEST,
    )


def test_status_drops_feed_errors(tmp_path):
    doc = _surface("2026-01-20T12:00:00Z")
    inputs = json.loads((EXAMPLES / "live-inputs.json").read_text(encoding="utf-8"))["inputs"]
    inputs["kp"]["error"] = "HTTPStatusError: 503 for https://services.swpc.noaa.gov/x"
    doc["inputs"] = inputs
    out = publish(doc, DirectoryTarget(tmp_path), now=_t("2026-01-20T12:05:00Z"))
    assert out.reason is Reason.PUBLISHED
    text = (tmp_path / STATUS).read_text(encoding="utf-8")
    assert "https://" not in text and "HTTPStatusError" not in text
    status = json.loads(text)
    _assert_closed_vocabulary(status)
    assert set(status["last_attempt"]["inputs"]) == set(INPUT_NAMES)
    for name in INPUT_NAMES:
        expected = {k: inputs[name][k] for k in ("age_s", "limit_s", "status")}
        assert status["last_attempt"]["inputs"][name] == expected


def test_status_drops_an_unhashable_input_status(tmp_path):
    doc = _surface("2026-01-20T12:00:00Z")
    inputs = json.loads((EXAMPLES / "live-inputs.json").read_text(encoding="utf-8"))["inputs"]
    inputs["spots"]["status"] = ["ok"]
    inputs["kp"]["status"] = {"ok": True}
    doc["inputs"] = inputs
    out = publish(doc, DirectoryTarget(tmp_path), now=_t("2026-01-20T12:05:00Z"))
    assert out.reason is Reason.PUBLISHED
    status = _status(tmp_path)
    _assert_closed_vocabulary(status)
    assert status["last_attempt"]["inputs"]["spots"]["status"] is None
    assert status["last_attempt"]["inputs"]["kp"]["status"] is None
    assert status["last_success"]["surface_valid_from"] == "2026-01-20T12:00:00Z"


def test_unreadable_status_is_replaced(tmp_path):
    target = DirectoryTarget(tmp_path)
    noon = _surface("2026-01-20T12:00:00Z")
    publish(noon, target, now=_t("2026-01-20T12:05:00Z"))
    (tmp_path / STATUS).write_bytes(b"{")
    out = publish(noon, target, now=_t("2026-01-20T12:06:00Z"))
    assert out.reason is Reason.UNCHANGED
    status = _status(tmp_path)
    _assert_closed_vocabulary(status)
    assert status["last_success"] is None
    publish(_surface("2026-01-20T12:15:00Z"), target, now=_t("2026-01-20T12:20:00Z"))
    assert _status(tmp_path)["last_success"]["surface_valid_from"] == "2026-01-20T12:15:00Z"


# --- AC11 ----------------------------------------------------------------


def test_abstained_surface_is_published_with_exit_2(tmp_path):
    doc = _abstaining("2026-01-20T12:00:00Z")
    out = publish(doc, DirectoryTarget(tmp_path), now=_t("2026-01-20T12:05:00Z"))
    assert out.reason is Reason.PUBLISHED and out.exit_code == 2
    assert read_document(tmp_path / LATEST) == doc
    status = _status(tmp_path)
    assert status["last_attempt"]["abstained"] is True
    assert status["last_success"]["abstained"] is True


# --- AC12 ----------------------------------------------------------------

PLANTED = [
    "surface-20260111T120000Z.json.gz",
    "surface-20260112T120000Z.json.gz",
    "surface-20260113T114500Z.json.gz",
    "surface-20260113T120000Z.json.gz",
    "surface-20260114T120000Z.json.gz",
    "surface-20260119T120000Z.json.gz",
]
FOREIGN = [
    "notes.txt",
    "surface-20260101T000000Z.json",
    "SURFACE-20260101T000000Z.json.gz",
    "surface-latest.json.gz",
    "latest.json.gz.bak",
]


def _plant(root: Path) -> None:
    for name in PLANTED + FOREIGN:
        (root / name).write_bytes(b"x")
    (root / "surface-20200101T000000Z.json.gz").mkdir()
    (root / "replay").mkdir()
    (root / "replay" / "surface-20250101T000000Z.json.gz").write_bytes(b"x")


def test_retention_deletes_only_our_old_names(tmp_path):
    assert DEFAULT_KEEP_DAYS == 7
    _plant(tmp_path)
    out = publish(_surface("2026-01-20T12:00:00Z"), DirectoryTarget(tmp_path), now=_t("2026-01-20T12:05:00Z"))
    assert out.reason is Reason.PUBLISHED
    assert out.pruned == tuple(PLANTED[:3])
    for name in PLANTED[:3]:
        assert not (tmp_path / name).exists(), name
    for name in PLANTED[3:] + FOREIGN:
        assert (tmp_path / name).exists(), name
    assert (tmp_path / "surface-20200101T000000Z.json.gz").is_dir()
    assert (tmp_path / "replay" / "surface-20250101T000000Z.json.gz").exists()

    one_day = tmp_path / "one"
    one_day.mkdir()
    _plant(one_day)
    out = publish(_surface("2026-01-20T12:00:00Z"), DirectoryTarget(one_day),
                  now=_t("2026-01-20T12:05:00Z"), keep_days=1)
    assert out.pruned == tuple(PLANTED[:5])
    assert (one_day / "surface-20260119T120000Z.json.gz").exists()


class Untouchable:
    """A target that fails the test on any access."""

    def read(self, name):
        raise AssertionError(f"read {name}")

    def put(self, name, data):
        raise AssertionError(f"put {name}")

    def names(self):
        raise AssertionError("names")

    def delete(self, name):
        raise AssertionError(f"delete {name}")


@pytest.mark.parametrize("keep_days", [0, -1, MAX_KEEP_DAYS + 1, 999999, 10**12])
def test_retention_rejects_out_of_range_days_before_target_access(keep_days):
    assert MAX_KEEP_DAYS == 36500
    doc = _surface("2026-01-20T12:00:00Z")
    message = f"keep_days must be from 1 to 36500: {keep_days}"
    with pytest.raises(ValueError, match=re.escape(message)):
        publish(doc, Untouchable(), now=_t("2026-01-20T12:05:00Z"), keep_days=keep_days)
    with pytest.raises(ValueError, match=re.escape(message)):
        publish(doc, Untouchable(), now=None, replay=True, keep_days=keep_days)
    with pytest.raises(ValueError, match=re.escape(message)):
        prune(Untouchable(), keep_days, _t("2026-01-20T12:05:00Z"))


def test_prune_keeps_everything_when_cutoff_predates_datetime_min():
    year_100 = datetime(100, 1, 1, 12, tzinfo=timezone.utc)
    assert MAX_KEEP_DAYS >= year_100.toordinal()  # year_100 - 36500 days would overflow
    mem = DictTarget()
    planted = ["surface-00010101T000000Z.json.gz", "surface-00500101T000000Z.json.gz",
               "surface-01000101T000000Z.json.gz"]
    for name in planted:
        mem.objects[name] = b"x"
    assert prune(mem, MAX_KEEP_DAYS, year_100) == ()
    assert sorted(mem.objects) == planted
    # One day less leaves a representable cutoff, 0001-01-01T12:00Z, and the normal rule.
    assert prune(mem, year_100.toordinal() - 1, year_100) == (planted[0],)
    assert sorted(mem.objects) == planted[1:]


def test_retention_skips_failures_and_replays(tmp_path):
    _plant(tmp_path)
    bad = _surface("2026-01-20T12:00:00Z")
    bad["columns"]["band"].pop()
    out = publish(bad, DirectoryTarget(tmp_path), now=_t("2026-01-20T12:05:00Z"))
    assert out.reason is Reason.INVALID and out.pruned == ()
    out = publish(_surface("2026-01-20T12:00:00Z"), DirectoryTarget(tmp_path), now=None, replay=True)
    assert out.reason is Reason.REPLAYED and out.pruned == ()
    for name in PLANTED:
        assert (tmp_path / name).exists(), name


# --- AC13 ----------------------------------------------------------------


def test_remove_temp_files_deletes_only_our_temp_names(tmp_path):
    ours = [
        ".latest.json.gz.ab12cd34.tmp",
        ".status.json.zzzzzzzz.tmp",
        ".surface-20260120T120000Z.json.gz.a_b_c_d1.tmp",
    ]
    kept = [".other.ab12cd34.tmp", "notes.tmp", ".latest.json.gz.tmp"]
    for name in ours + kept:
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "replay").mkdir()
    (tmp_path / "replay" / ".surface-20251220T120000Z.json.gz.abcdefgh.tmp").write_bytes(b"x")
    removed = DirectoryTarget(tmp_path).remove_temp_files()
    assert sorted(removed) == sorted(ours + ["replay/.surface-20251220T120000Z.json.gz.abcdefgh.tmp"])
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_file()) == sorted(kept)
    assert list((tmp_path / "replay").iterdir()) == []


# --- AC14 ----------------------------------------------------------------


def test_publish_works_against_an_in_memory_target(tmp_path):
    mem, disk = DictTarget(), DirectoryTarget(tmp_path)
    steps = [
        (_surface("2026-01-20T12:00:00Z"), "2026-01-20T12:05:30Z"),  # AC1
        (_surface("2026-01-20T12:00:00Z"), "2026-01-20T12:06:00Z"),  # AC7 identical
        (_surface("2026-01-20T12:00:00Z", 180), "2026-01-20T12:06:30Z"),  # AC7 slot taken
        (_surface("2026-01-20T12:30:00Z"), "2026-01-20T12:35:00Z"),  # newer
        (_surface("2026-01-20T12:15:00Z"), "2026-01-20T12:36:00Z"),  # AC3 older
    ]
    for doc, now in steps:
        a = publish(copy.deepcopy(doc), mem, now=_t(now))
        b = publish(copy.deepcopy(doc), disk, now=_t(now))
        assert (a.reason, a.exit_code) == (b.reason, b.exit_code)
    for name in ("surface-20260120T120000Z.json.gz", "surface-20260120T121500Z.json.gz",
                 "surface-20260120T123000Z.json.gz", LATEST, STATUS):
        assert mem.objects[name] == (tmp_path / name).read_bytes(), name


@pytest.mark.parametrize("name", ["../x", "replay/../latest.json.gz", "notes.txt", "replay/latest.json.gz"])
def test_directory_target_refuses_foreign_names(tmp_path, name):
    target = DirectoryTarget(tmp_path)
    with pytest.raises(ValueError):
        target.put(name, b"x")
    with pytest.raises(ValueError):
        target.read(name)
    with pytest.raises(ValueError):
        target.delete(name)
