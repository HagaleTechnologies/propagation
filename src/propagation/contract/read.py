"""Bounded reading of a surface file: plain or gzipped JSON (PRO-28).

Every damaged or oversized input becomes a `Refused` carrying one typed problem, never a
traceback. No more than MAX_EXPANDED_BYTES is ever decompressed: zlib is asked for at most
`limit - produced` bytes per call (never 0, which zlib reads as "unlimited").
"""
from __future__ import annotations

import json
import math
import os
import zlib
from typing import BinaryIO

from propagation.contract.limits import MAX_COMPRESSED_BYTES, MAX_EXPANDED_BYTES
from propagation.contract.problems import ProblemKind, Refused, problem

GZIP_MAGIC = b"\x1f\x8b"
_INPUT_CHUNK = 64 * 1024
_UTF8_BOM = b"\xef\xbb\xbf"


def _refuse(kind: ProblemKind, message: str) -> Refused:
    return Refused(problem(kind, "", message))


def _read_capped(stream: BinaryIO, cap: int) -> bytes:
    """Read until EOF or `cap` bytes, whichever comes first."""
    parts: list[bytes] = []
    got = 0
    while got < cap:
        part = stream.read(min(cap - got, 1 << 20))
        if not part:
            break
        parts.append(part)
        got += len(part)
    return b"".join(parts)


def _expanded_limit_refusal(produced: int) -> Refused:
    return _refuse(ProblemKind.LIMIT_EXCEEDED,
                   f"expanded size reached the {MAX_EXPANDED_BYTES:,}-byte limit; "
                   f"stopped after {produced:,} bytes")


def _inflate(compressed: bytes) -> bytes:
    """Inflate exactly one complete gzip member, refusing at the expanded limit."""
    inflater = zlib.decompressobj(wbits=31)
    out: list[bytes] = []
    produced = 0
    pos = 0
    try:
        while not inflater.eof:
            if inflater.unconsumed_tail:
                data = inflater.unconsumed_tail
            elif pos < len(compressed):
                data = compressed[pos:pos + _INPUT_CHUNK]
                pos += len(data)
            else:
                break
            chunk = inflater.decompress(data, MAX_EXPANDED_BYTES - produced)
            produced += len(chunk)
            out.append(chunk)
            if produced >= MAX_EXPANDED_BYTES:
                raise _expanded_limit_refusal(produced)
    except zlib.error as exc:
        raise _refuse(ProblemKind.BAD_GZIP, f"corrupt gzip data: {exc}") from None
    if not inflater.eof:
        raise _refuse(ProblemKind.BAD_GZIP, "gzip stream is truncated")
    if inflater.unused_data or pos < len(compressed):
        raise _refuse(ProblemKind.BAD_GZIP,
                      "data after the end of the gzip member (one complete member only)")
    return b"".join(out)


def read_bytes(stream: BinaryIO) -> bytes:
    """The JSON text from a stream, inflated when it starts with the gzip magic bytes."""
    head = _read_capped(stream, 2)
    if head == GZIP_MAGIC:
        compressed = head + _read_capped(stream, MAX_COMPRESSED_BYTES - len(head))
        if len(compressed) >= MAX_COMPRESSED_BYTES:
            raise _refuse(ProblemKind.LIMIT_EXCEEDED,
                          f"compressed size reached the {MAX_COMPRESSED_BYTES:,}-byte limit; "
                          f"stopped reading after {len(compressed):,} bytes")
        return _inflate(compressed)
    data = head + _read_capped(stream, MAX_EXPANDED_BYTES - len(head))
    if len(data) >= MAX_EXPANDED_BYTES:
        raise _expanded_limit_refusal(len(data))
    return data


# CPython's default int_max_str_digits, enforced here so the rule does not depend on
# PYTHONINTMAXSTRDIGITS (0 there would make huge-integer parsing quadratic).
MAX_INT_DIGITS = 4_300


def _reject_constant(name: str) -> object:
    raise ValueError(f"{name} is not allowed")


def _parse_int(text: str) -> int:
    if len(text.lstrip("-")) > MAX_INT_DIGITS:
        raise ValueError(f"integer has more than {MAX_INT_DIGITS:,} digits")
    return int(text)


def _parse_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):  # 1e999 overflows to inf, which strict decoders refuse
        raise ValueError(f"number {text[:40]} is out of range")
    return value


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate key {key!r}")
        obj[key] = value
    return obj


def parse_json(data: bytes) -> object:
    """Strict JSON: UTF-8 with no byte-order mark, no NaN/Infinity, no duplicate keys."""
    if data.startswith(_UTF8_BOM):
        raise _refuse(ProblemKind.BAD_ENCODING, "text starts with a UTF-8 byte-order mark")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise _refuse(ProblemKind.BAD_ENCODING, f"text is not UTF-8: {exc}") from None
    try:
        return json.loads(text, parse_constant=_reject_constant, parse_int=_parse_int,
                          parse_float=_parse_float, object_pairs_hook=_reject_duplicate_keys)
    except RecursionError:
        raise _refuse(ProblemKind.BAD_JSON, "not valid JSON: nesting is too deep") from None
    except ValueError as exc:  # JSONDecodeError, constants, duplicate keys, number limits
        raise _refuse(ProblemKind.BAD_JSON, f"not valid JSON: {exc}") from None


def read_document(source: str | os.PathLike[str] | BinaryIO) -> object:
    """Read, inflate and parse a surface file or binary stream, within the limits."""
    if isinstance(source, (str, os.PathLike)):
        try:
            with open(source, "rb") as stream:
                return parse_json(read_bytes(stream))
        except OSError as exc:
            raise _refuse(ProblemKind.UNREADABLE,
                          f"cannot open {os.fspath(source)}: {exc.strerror}") from None
    try:
        return parse_json(read_bytes(source))
    except OSError as exc:
        raise _refuse(ProblemKind.UNREADABLE, f"cannot read the input: {exc.strerror}") from None
