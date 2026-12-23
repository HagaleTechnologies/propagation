"""Builders for generated surfaces and gzip bombs (PRO-28). Not collected by pytest."""
from __future__ import annotations

import functools
import json
import struct
import zlib
from collections.abc import Callable
from pathlib import Path

from propagation.contract.limits import MAX_COMPRESSED_BYTES

EXAMPLES = Path(__file__).resolve().parents[2] / "contracts" / "examples"
MIB = 1 << 20


@functools.cache
def gzip_bomb(n_mib: int) -> bytes:
    """One complete gzip member that inflates to `n_mib` MiB of zeros.

    A full-flushed level-9 raw-deflate segment of 1 MiB of zeros, repeated `n_mib` times, then
    an empty final block and the CRC32/ISIZE trailer. Deflate tops out near 1029:1, so 100 MiB
    is about 104 kB and 1 GiB about 1.06 MB.
    """
    zeros = bytes(MIB)
    seg_comp = zlib.compressobj(9, zlib.DEFLATED, -15)
    segment = seg_comp.compress(zeros) + seg_comp.flush(zlib.Z_FULL_FLUSH)
    end_comp = zlib.compressobj(9, zlib.DEFLATED, -15)
    final = end_comp.flush(zlib.Z_FINISH)  # an empty final block
    crc = 0
    for _ in range(n_mib):
        crc = zlib.crc32(zeros, crc)
    header = b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x02\xff"
    trailer = struct.pack("<II", crc, (n_mib * MIB) & 0xFFFFFFFF)
    return header + segment * n_mib + final + trailer


def _valid() -> dict:
    return json.loads((EXAMPLES / "valid.json").read_text(encoding="utf-8"))


def _oversized_cells() -> bytes:
    doc = _valid()
    doc["n_cells"] = 100_001
    return json.dumps(doc).encode()


def _oversized_horizon_slots() -> bytes:
    doc = _valid()
    doc["n_cells"] = 60
    doc["horizons_s"] = list(range(86_401))
    return json.dumps(doc).encode()


# Each generated entry (file null) of contracts/examples/index.json, by name.
GENERATED: dict[str, Callable[[], bytes]] = {
    "oversized-gzip-100mib": lambda: gzip_bomb(100),
    "oversized-gzip-1gib": lambda: gzip_bomb(1024),
    "oversized-compressed": lambda: b"\x1f\x8b" + bytes(MAX_COMPRESSED_BYTES - 2),
    "oversized-cells": _oversized_cells,
    "oversized-horizon-slots": _oversized_horizon_slots,
}


class Counter:
    total = 0  # decompressed bytes
    calls = 0  # decompress() calls


def count_decompressed(monkeypatch) -> Counter:
    """Wrap zlib.decompressobj so every decompress() call adds its output length to a counter."""
    counter = Counter()
    real = zlib.decompressobj

    class Counting:
        def __init__(self, *args, **kwargs):
            self._inner = real(*args, **kwargs)

        def decompress(self, data, max_length=0):
            counter.calls += 1
            out = self._inner.decompress(data, max_length)
            counter.total += len(out)
            return out

        def __getattr__(self, name):
            return getattr(self._inner, name)

    monkeypatch.setattr(zlib, "decompressobj", Counting)
    return counter
