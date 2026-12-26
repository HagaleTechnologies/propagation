"""PRO-9 entrypoint: run the live PSKReporter MQTT accumulator until stopped,
writing hourly Parquet to <out-dir>/pskreporter-YYYY-MM-DDTHH.parquet.

Long-running by design (ARCHITECTURE.md §3.2: PSKReporter has no public bulk
archive, so this accumulates going forward). Buffered spots reach their hourly
file on a 2-minute timer (PRO-26). Meant to run under a process supervisor
(launchd first, matching the M4 serving/score.py plan in ARCHITECTURE.md §7)
so a crash (not just a dropped MQTT connection, which PSKReporterAccumulator
already survives on its own) gets restarted.

Silence (PRO-51): a feed that goes quiet while still connected is reported
in the log. After 10 minutes with no message a WARNING names the last message
time and the subscribed topic, repeated every flush interval while the
silence lasts; after 30 minutes the connection is restarted and resubscribed,
and the log says so. A refused subscription is logged at ERROR. A single-band
run (`--band 20m`) has this watchdog off, because one band can be quiet for
hours; the thresholds can only be turned on there programmatically
(`PSKReporterAccumulator(silence_warn_s=..., silence_reconnect_s=...)`). None
of this changes the exit code. Details in
docs/DECISIONS/0015-pskreporter-silence-watchdog.md.

Stopping: SIGTERM or SIGINT writes every buffered spot and exits 0. Exit 1
means some buffered spots could not be written (the log names how many), so
a supervisor can tell a clean stop from lost spots.

Usage:
    uv run python scripts/run_pskreporter_accumulator.py --band 20m --out-dir data/raw/pskreporter
    uv run python scripts/run_pskreporter_accumulator.py --out-dir data/raw/pskreporter  # all bands
"""
from __future__ import annotations

import argparse
import logging
import signal
import sys
from pathlib import Path
from typing import Callable

from propagation.data.pskreporter import DEFAULT_FLUSH_INTERVAL_S, PSKReporterAccumulator


def main(
    argv: list[str] | None = None,
    *,
    client_factory: Callable[[], object] | None = None,
    flush_interval_s: float = DEFAULT_FLUSH_INTERVAL_S,
) -> int:
    """`client_factory` and `flush_interval_s` are test hooks, not flags."""
    ap = argparse.ArgumentParser(description="PRO-9 live PSKReporter MQTT accumulator")
    ap.add_argument("--band", default="+", help="band to subscribe to server-side, e.g. 20m; default all bands")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args(argv)

    logging.basicConfig(level=args.log_level, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    accumulator = PSKReporterAccumulator(
        out_dir=args.out_dir,
        band=args.band,
        client_factory=client_factory,
        flush_interval_s=flush_interval_s,
    )

    def _stop(signum, frame) -> None:
        # Only sets a flag: the main loop notices within one tick, then
        # disconnects and writes the buffer.
        accumulator.request_stop()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    left = accumulator.run_forever()
    return 0 if left == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
