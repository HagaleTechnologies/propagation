"""Process memory figures for logs and memory tests (PRO-32).

`peak_rss_mib` is this process's peak resident set size. Measure a step's
peak in a fresh child process: the figure never goes down, so an earlier
step in the same process hides a later, smaller one.
"""
from __future__ import annotations

import os
import resource
import sys
from pathlib import Path

_CGROUP_V2_MAX = Path("/sys/fs/cgroup/memory.max")
_CGROUP_V1_LIMIT = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
_MIB = 1024 * 1024


def peak_rss_mib() -> float:
    """Peak resident set size of the calling process, in MiB.

    `ru_maxrss` is in KiB on Linux and in bytes on macOS."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return peak / _MIB
    return peak / 1024


def _physical_memory_bytes() -> int:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def _read_limit(path: Path) -> int | None:
    try:
        text = path.read_text().strip()
    except OSError:
        return None
    if not text or text == "max":
        return None
    try:
        return int(text)
    except ValueError:
        return None


def available_memory_mib() -> float:
    """Memory this process may use, in MiB: the cgroup limit when one is set
    (v2, then v1), else physical RAM. An unlimited cgroup, or a limit larger
    than physical RAM (v1's unlimited sentinel), reads as physical RAM."""
    physical = _physical_memory_bytes()
    for path in (_CGROUP_V2_MAX, _CGROUP_V1_LIMIT):
        limit = _read_limit(path)
        if limit is not None:
            return min(limit, physical) / _MIB
    return physical / _MIB
