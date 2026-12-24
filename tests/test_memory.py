"""PRO-32: process memory helpers used by the memory tests and eval logs."""
import math
from pathlib import Path

import numpy as np

from propagation.memory import available_memory_mib, peak_rss_mib


def test_peak_rss_mib_is_sane():
    block = np.ones(64 * 1024 * 1024 // 8)  # 64 MiB, touched, so it counts toward RSS
    assert block.sum() > 0
    peak = peak_rss_mib()
    assert isinstance(peak, float)
    assert 50 <= peak <= 1_048_576


def test_available_memory_mib_is_sane():
    value = available_memory_mib()
    assert 1_024 <= value <= 1_048_576
    cgroup = Path("/sys/fs/cgroup/memory.max")
    if cgroup.exists():
        text = cgroup.read_text().strip()
        if text != "max" and math.isfinite(float(text)):
            # a finite cgroup cap wins over the host's (larger) physical RAM
            assert value <= int(text) / (1024 * 1024)
