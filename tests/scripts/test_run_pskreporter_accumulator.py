"""AC5/AC6 (ticket scenario 3): a stop signal writes the buffer and the exit
code says whether anything was lost. Each case runs the real entry point in a
child process with a fake MQTT client, so the signal hits a real process."""
import select
import signal
import subprocess
import sys
import time
from pathlib import Path

import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

# argv: repo root, output directory, t0 (epoch seconds of every spot).
CHILD = r'''
import json
import sys

sys.path.insert(0, sys.argv[1])
from scripts.run_pskreporter_accumulator import main

OUT_DIR, T0 = sys.argv[2], int(sys.argv[3])


class Msg:
    def __init__(self, payload):
        self.payload = payload


class FakeClient:
    def __init__(self):
        self.on_connect = self.on_message = self.on_disconnect = None

    def connect_async(self, host, port):
        pass

    def subscribe(self, topic):
        pass

    def loop_start(self):
        self.on_connect(self, None, {}, 0)
        for i in range(50):
            spot = {
                "sq": i, "f": 21074653, "md": "FT8", "rp": -5, "t": T0 + 15, "t_tx": T0,
                "sc": f"W{i}AW", "sl": "JO93fn42", "rc": "CU3AT", "rl": "HM68jp36",
                "sa": 269, "ra": 149, "b": "15m",
            }
            self.on_message(self, None, Msg(json.dumps(spot).encode()))
        print("READY", flush=True)

    def disconnect(self):
        pass

    def loop_stop(self):
        pass


sys.exit(main(["--out-dir", OUT_DIR], client_factory=FakeClient, flush_interval_s=3600))
'''

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")


def _run_and_signal(tmp_path: Path, out_dir: Path, sig: int) -> tuple[int, str, int]:
    t0 = int(time.time()) - 30
    proc = subprocess.Popen(
        [sys.executable, "-c", CHILD, str(REPO_ROOT), str(out_dir), str(t0)],
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        ready, _, _ = select.select([proc.stdout], [], [], 30)
        assert ready, "child never reported READY"
        assert proc.stdout.readline().strip() == "READY"
        if out_dir.is_dir():
            assert list(out_dir.glob("pskreporter-*.parquet")) == []  # the timer cannot have written yet
        proc.send_signal(sig)
        _, stderr = proc.communicate(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()
    return proc.returncode, stderr, t0


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT], ids=["SIGTERM", "SIGINT"])
def test_stop_signal_writes_buffer_and_exits_zero(tmp_path, sig):
    out_dir = tmp_path / "out"
    returncode, stderr, t0 = _run_and_signal(tmp_path, out_dir, sig)
    assert returncode == 0, stderr
    hour = time.strftime("%Y-%m-%dT%H", time.gmtime(t0))
    spots = pl.read_parquet(out_dir / f"pskreporter-{hour}.parquet")
    assert spots.height == 50


def test_stop_signal_exits_one_when_spots_cannot_be_written(tmp_path):
    out_dir = tmp_path / "out"
    out_dir.write_text("a regular file where the output directory should be")
    returncode, stderr, _ = _run_and_signal(tmp_path, out_dir, signal.SIGTERM)
    assert returncode == 1, stderr
    assert "shutdown: 50 buffered spots could not be written" in stderr
