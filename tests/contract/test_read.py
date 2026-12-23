"""The bounded reader: gzip bombs, byte limits and damaged input (PRO-28, AC4, AC12, AC13)."""
from __future__ import annotations

import gzip
import io
import zlib

import pytest

from propagation.contract import Refused, read_document
from propagation.contract.limits import MAX_COMPRESSED_BYTES, MAX_EXPANDED_BYTES
from tests.contract._surfaces import MIB, count_decompressed, gzip_bomb

BOMBS = {"100MiB": 100, "1GiB": 1024}


def _refusal(source) -> Refused:
    with pytest.raises(Refused) as info:
        read_document(source)
    return info.value


@pytest.mark.parametrize("label", list(BOMBS))
def test_gzip_bomb_is_refused_at_the_expanded_limit(label, monkeypatch):
    bomb = gzip_bomb(BOMBS[label])
    counter = count_decompressed(monkeypatch)
    refused = _refusal(io.BytesIO(bomb))
    assert refused.problem.kind == "limit_exceeded"
    assert refused.problem.path == ""
    assert 0 < counter.total <= MAX_EXPANDED_BYTES


@pytest.mark.parametrize("label", list(BOMBS))
def test_bomb_fixture_expands_to_its_stated_size(label):
    n_mib = BOMBS[label]
    bomb = gzip_bomb(n_mib)
    assert len(bomb) < (110_000 if n_mib == 100 else 1_100_000)
    inflater = zlib.decompressobj(wbits=31)
    total = 0
    data = bomb
    while data and not inflater.eof:
        total += len(inflater.decompress(data, 4 * MIB))
        data = inflater.unconsumed_tail
    while not inflater.eof:
        out = inflater.decompress(b"", 4 * MIB)
        if not out:
            break
        total += len(out)
    assert inflater.eof
    assert total == n_mib * MIB


def _json_of_size(size: int) -> bytes:
    """A JSON string literal exactly `size` bytes long."""
    return b'"' + b"a" * (size - 2) + b'"'


@pytest.mark.parametrize("encoding", ["gzip", "plain"])
def test_expanded_boundary(encoding):
    def wrap(data: bytes) -> bytes:
        return gzip.compress(data) if encoding == "gzip" else data

    under = _json_of_size(MAX_EXPANDED_BYTES - 1)
    assert read_document(io.BytesIO(wrap(under))) == "a" * (MAX_EXPANDED_BYTES - 3)
    at = _json_of_size(MAX_EXPANDED_BYTES)
    refused = _refusal(io.BytesIO(wrap(at)))
    assert refused.problem.kind == "limit_exceeded"


def test_compressed_limit_refuses_before_inflating(monkeypatch):
    calls = []
    monkeypatch.setattr(zlib, "decompressobj", lambda *a, **k: calls.append(a) or None)
    refused = _refusal(io.BytesIO(b"\x1f\x8b" + bytes(MAX_COMPRESSED_BYTES - 2)))
    assert refused.problem.kind == "limit_exceeded"
    assert "compressed" in refused.problem.message
    assert calls == []


def test_compressed_input_under_the_limit_is_inflated(monkeypatch):
    counter = count_decompressed(monkeypatch)
    refused = _refusal(io.BytesIO(b"\x1f\x8b" + bytes(MAX_COMPRESSED_BYTES - 3)))
    assert refused.problem.kind == "bad_gzip"
    assert counter.calls >= 1  # it reached the inflater, which rejected the junk header
    assert counter.total == 0


def _good_gzip() -> bytes:
    return gzip.compress(b'{"a": 1}')


DAMAGED = {
    "truncated-gzip": (lambda tmp: _good_gzip()[:-6], "bad_gzip"),
    "two-gzip-members": (lambda tmp: _good_gzip() + _good_gzip(), "bad_gzip"),
    "data-after-gzip": (lambda tmp: _good_gzip() + b"junk", "bad_gzip"),
    "corrupt-deflate": (lambda tmp: _good_gzip()[:10] + b"\xff" * 20, "bad_gzip"),
    "utf8-bom": (lambda tmp: b"\xef\xbb\xbf{}", "bad_encoding"),
    "utf16": (lambda tmp: '{"a": 1}'.encode("utf-16"), "bad_encoding"),
    "latin1": (lambda tmp: '{"a": "caf\u00e9"}'.encode("latin-1"), "bad_encoding"),
    "nan": (lambda tmp: b'{"a": NaN}', "bad_json"),
    "infinity": (lambda tmp: b'{"a": -Infinity}', "bad_json"),
    "duplicate-key": (lambda tmp: b'{"a": 1, "a": 2}', "bad_json"),
    "deep-nesting": (lambda tmp: b"[" * 100_000 + b"]" * 100_000, "bad_json"),
    "huge-integer": (lambda tmp: b"1" * 5001, "bad_json"),
    "float-overflow": (lambda tmp: b'{"a": [1e999]}', "bad_json"),
    "missing-file": (lambda tmp: tmp / "missing.json", "unreadable"),
    "directory": (lambda tmp: tmp, "unreadable"),
}


@pytest.mark.parametrize("case", list(DAMAGED))
def test_damaged_input_is_refused(case, tmp_path):
    make, kind = DAMAGED[case]
    made = make(tmp_path)
    source = io.BytesIO(made) if isinstance(made, bytes) else made
    refused = _refusal(source)
    assert refused.problem.kind == kind, refused.problem
    if kind == "unreadable":
        assert refused.problem.message.startswith(f"cannot open {made}: ")


def test_huge_integer_refusal_does_not_depend_on_interpreter_settings():
    import subprocess
    import sys

    script = ("import io\nfrom propagation.contract import Refused, read_document\n"
              "try:\n    read_document(io.BytesIO(b'1' * 5001))\n"
              "except Refused as r:\n    print(r.problem.kind)\n")
    run = subprocess.run([sys.executable, "-X", "int_max_str_digits=0", "-c", script],
                         capture_output=True, text=True, check=True)
    assert run.stdout.strip() == "bad_json"


def test_stream_read_error_is_unreadable():
    class Broken(io.RawIOBase):
        def readinto(self, b):
            raise OSError(5, "Input/output error")

    refused = _refusal(Broken())
    assert refused.problem.kind == "unreadable"
    assert "Input/output error" in refused.problem.message
