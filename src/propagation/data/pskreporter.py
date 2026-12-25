"""Live PSKReporter MQTT accumulator (PRO-9, PRO-26). Unlike WSPRnet/RBN's monthly/
daily batch archives, PSKReporter has no public bulk-history download --
`mqtt.pskreporter.info` is the only way to get it, so this module
accumulates going forward rather than backfilling (ARCHITECTURE.md §3.2).

Connection/payload details verified against mqtt.pskreporter.info's own
documentation page (2026-09-02), not assumed:

    host: mqtt.pskreporter.info, TLS port 1884 (plain TCP: 1883)
    topic: pskr/filter/v2/{band}/{mode}/{tx}/{rx}/{tx_grid}/{rx_grid}/{tx_dxcc}/{rx_dxcc}
           ('+' = one segment wildcard, '#' = rest-of-topic wildcard; no auth)
    payload: one spot per message, JSON:
        sq (seq), f (freq Hz), md (mode), rp (SNR dB), t (report epoch),
        t_tx (normalized tx-start epoch), sc/sl (sender call/grid --
        the transmitting station, i.e. this repo's dx_call/dx_grid),
        rc/rl (receiver call/grid -- the reporting station, our
        de_call/de_grid), sa/ra (sender/receiver ADIF DXCC codes), b (band)

`t_tx` (not `t`) is used as `ts`: it's the transmission's nominal cycle
start, comparable across every station that reports the same transmission --
the same role WSPRnet's decode-window timestamp plays. Falls back to `t` if
`t_tx` is absent or null (`spot_time`).

Collector behaviour (PRO-26):

- Connection. `run_forever` starts paho's threaded loop (`connect_async` plus
  `loop_start`). paho's network thread retries the first connection and
  reconnects after a drop, and `on_connect` re-subscribes every time, so a
  network blip resumes streaming with no process restart.
- Buffers. Each message joins the buffer for the UTC hour of its `t_tx` (or
  `t`). There is one buffer per hour, so a late message from the previous
  hour never forces a write. The network thread only parses JSON and appends
  under a lock; all writes happen on the main thread.
- Timer flush. Every `flush_interval_s` (default 120 s) the main loop writes
  every buffered hour, oldest first. An hour change alone never writes. The
  worst case from arrival to disk is one interval plus one tick plus the write.
- Drop window. A message with no usable time, a time more than 10 minutes
  ahead of the clock, or more than 2 hours behind it is dropped and counted in
  `dropped` under its reason label.
- Cap. At most `max_buffered_spots` (default 500,000) payloads stay buffered.
  If writes keep failing, the oldest spots are dropped first and the count is
  logged.
- Atomic writes. Each hourly file is written to a dot-prefixed `.tmp` file in
  the same directory and swapped in with `os.replace`, so a reader never sees
  a half-written file. A failed write keeps the old file and the buffer.
- Stop. The entry script (`scripts/run_pskreporter_accumulator.py`) turns
  SIGTERM and SIGINT into `request_stop()`; `run_forever` then disconnects,
  writes every buffered spot and returns how many it could not write.

Collector behaviour (PRO-51):

- Silence watchdog. Every MQTT message stamps the injected clock on arrival,
  and the main loop calls `check_silence` right after the flush timer. After
  10 minutes with no message (`DEFAULT_SILENCE_WARN_S`) it logs a WARNING that
  names the last message time and the subscribed topic, at most once per
  flush interval while the silence lasts. After 30 minutes
  (`DEFAULT_SILENCE_RECONNECT_S`) it restarts the connection (`disconnect`,
  `loop_stop`, `connect_async`, `loop_start`) and logs that it did; the fresh
  connection subscribes again through `on_connect`. A restart can stall the
  tick for up to about 5 s while paho's connect times out.
- Thresholds. Both are on by default for the all-band subscription and off by
  default for a single band, whose feed can be legitimately quiet for hours;
  pass `silence_warn_s`/`silence_reconnect_s` to turn them on.
- Refusals. A refused subscription (a failing SUBACK code) is logged at
  ERROR, and a refused connection (a failing CONNACK code) is logged at ERROR
  and not subscribed.

A *process* crash still needs external supervision (launchd/systemd) to
restart the script. That is a deployment concern, matching how
ARCHITECTURE.md §7 plans launchd for M4's serving/score.py. The reader rules
and the measured feed lag are in
docs/DECISIONS/0010-pskreporter-live-collector-flush.md; the silence watchdog
is in docs/DECISIONS/0015-pskreporter-silence-watchdog.md.
"""
from __future__ import annotations

import datetime as dt
import enum
import json
import logging
import math
import os
import secrets
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import paho.mqtt.client as mqtt
import polars as pl

from propagation.data.dedup import dedup_spots
from propagation.data.hygiene import is_qualifying_spot
from propagation.data.schema import SPOT_SCHEMA, normalize_spot_columns

logger = logging.getLogger(__name__)

PSKR_MQTT_HOST = "mqtt.pskreporter.info"
PSKR_MQTT_PORT_TLS = 1884
PSKR_MQTT_PORT_TCP = 1883

DEFAULT_FLUSH_INTERVAL_S = 120.0
DEFAULT_MAX_BUFFERED_SPOTS = 500_000
DEFAULT_TICK_S = 1.0
DEFAULT_SILENCE_WARN_S = 600.0
DEFAULT_SILENCE_RECONNECT_S = 1800.0
MAX_AHEAD = dt.timedelta(minutes=10)
MAX_BEHIND = dt.timedelta(hours=2)


class _Default(enum.Enum):
    """Typed sentinel for "argument not given": `None` already means
    "disabled" for the silence thresholds."""

    TOKEN = enum.auto()


# The silence thresholds' default: `__init__` resolves it per band (on for
# the all-band '+', off for a single band).
_SILENCE_DEFAULT = _Default.TOKEN


def pskr_topic(band: str = "+") -> str:
    """`band='+'` (default) subscribes to every band; pass a specific band
    (e.g. '20m') to narrow server-side instead of filtering client-side."""
    return f"pskr/filter/v2/{band}/#"


def _connect_refused(reason_code: object) -> bool:
    """True when a CONNACK reason code is a failure. paho VERSION2 passes a
    `ReasonCode` (with `is_failure`); plain ints (the tests' fakes) count 0 as
    success. Never raises: an unreadable code counts as success, the
    behaviour before this check existed."""
    try:
        failure = getattr(reason_code, "is_failure", None)
        if failure is not None:
            return bool(failure)
        return isinstance(reason_code, int) and reason_code != 0
    except Exception:
        return False


def _subscribe_refused(reason_code: object) -> bool:
    """True when a SUBACK reason code is a failure: a `ReasonCode` with
    `is_failure`, or a plain int of 0x80 or more (0, 1 and 2 grant a QoS).
    Never raises."""
    try:
        failure = getattr(reason_code, "is_failure", None)
        if failure is not None:
            return bool(failure)
        return isinstance(reason_code, int) and reason_code >= 0x80
    except Exception:
        return False


def spot_time(payload: object) -> dt.datetime | None:
    """The one rule for a payload's usable time, shared by `ingest` and
    `parse_pskreporter_payload`: `t_tx`, or `t` when `t_tx` is absent or
    null. Returns None when the payload is not a dict, or the value is
    missing, null, a bool, not finite, not convertible by `int()`, or outside
    the platform's timestamp range."""
    if not isinstance(payload, dict):
        return None
    raw = payload.get("t_tx")
    if raw is None:
        raw = payload.get("t")
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, float) and not math.isfinite(raw):
        return None
    try:
        return dt.datetime.fromtimestamp(int(raw), tz=dt.timezone.utc)
    except (TypeError, ValueError, OverflowError, OSError):
        return None


# SPOT_SCHEMA stores freq_hz as Int64 and snr_db as Int16; a value outside
# those ranges would fail (or silently retype) the whole hour's write.
_INT64_RANGE = (-(2**63), 2**63 - 1)
_INT16_RANGE = (-(2**15), 2**15 - 1)


def _bounded_int(value: object, bounds: tuple[int, int]) -> int:
    """`int(value)` within `bounds`; anything else is a ValueError the caller
    turns into a rejected payload. Bools are not numbers here."""
    if isinstance(value, bool):
        raise ValueError("bool is not a number")
    n = int(value)
    if not bounds[0] <= n <= bounds[1]:
        raise ValueError(f"{n} outside {bounds}")
    return n


def _optional_str(value: object) -> str | None:
    """A grid field: missing or empty is None; anything but a string is a
    type error the caller turns into a rejected payload."""
    if not value:
        return None
    if not isinstance(value, str):
        raise TypeError(f"expected a string, got {type(value).__name__}")
    return value


def parse_pskreporter_payload(payload: dict) -> dict | None:
    """One payload to one spot row, or None. Never raises: a payload with the
    wrong types, or a mode or grid that is not valid UTF-8, is skipped, so it
    cannot fail its hour's write on every retry."""
    if not isinstance(payload, dict):
        return None
    ts = spot_time(payload)
    if ts is None:
        return None
    try:
        freq_hz = _bounded_int(payload["f"], _INT64_RANGE)
        snr = _bounded_int(payload["rp"], _INT16_RANGE)
        band = payload.get("b")
        mode = payload.get("md")
        dx_call = (payload.get("sc") or "").strip().upper()
        de_call = (payload.get("rc") or "").strip().upper()
        if not band or not mode or not dx_call or not de_call:
            return None
        if not isinstance(band, str):
            return None
        mode = mode.strip().upper()
        dx_grid = _optional_str(payload.get("sl"))
        de_grid = _optional_str(payload.get("rl"))
        # Hygiene does not check these three fields' text, so a lone-surrogate
        # JSON escape would reach the Parquet write and fail the whole hour.
        # encode() raises UnicodeEncodeError, a ValueError, for such text.
        for text in (mode, dx_grid, de_grid):
            if text is not None:
                text.encode("utf-8")
    except (KeyError, TypeError, ValueError, OverflowError, AttributeError):
        return None
    return {
        "source": "pskreporter",
        "ts": ts,
        "band": band,
        "mode": mode,
        "freq_hz": freq_hz,
        "dx_call": dx_call,
        "de_call": de_call,
        "dx_grid": dx_grid,
        "de_grid": de_grid,
        "dx_lat": None,
        "dx_lon": None,
        "de_lat": None,
        "de_lon": None,
        "snr_db": snr,
        "tx_dbm": None,
    }


@dataclass
class FlushResult:
    hour: dt.datetime
    path: Path
    n_received: int
    n_parsed: int
    n_qualifying: int
    rejection_counts: dict[str, int] = field(default_factory=dict)


def _utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


class PSKReporterAccumulator:
    """Buffers raw payloads in memory, one buffer per UTC hour of the spot's
    own time, and writes every buffered hour to its hourly Parquet file on a
    timer (`flush_interval_s`), never on an hour change. The files keep
    ARCHITECTURE.md's lake partitioning and PRO-9's "same on-disk format as
    the batch WSPRnet extracts" requirement; QA/hygiene filtering and
    dedup_spots run once per write, same as the batch extractors.

    Threads: paho's network thread calls `_on_message`, which only parses JSON
    and appends under `_lock`. `flush`, `flush_if_due` and `run_forever` run on
    the main thread and hold `_lock` only for dictionary and deque operations,
    never while a file is written. `request_stop` only sets a flag, so a
    signal handler can call it. `check_silence` (PRO-51) runs on the main
    thread right after `flush_if_due`; the arrival and connection stamps the
    network thread writes for it are guarded by `_lock` too.

    `on_flush` (default: write_hourly_parquet), `client_factory` (a
    paho.mqtt.client.Client-alike), `clock` (returns an aware UTC datetime) and
    `sleep` are injectable so tests can drive the accumulator without disk, a
    real broker or real time.
    """

    def __init__(
        self,
        out_dir: Path,
        band: str = "+",
        client_factory: Callable[[], mqtt.Client] | None = None,
        on_flush: Callable[[list[dict], dt.datetime, Path], FlushResult] | None = None,
        *,
        clock: Callable[[], dt.datetime] | None = None,
        flush_interval_s: float = DEFAULT_FLUSH_INTERVAL_S,
        max_buffered_spots: int = DEFAULT_MAX_BUFFERED_SPOTS,
        tick_s: float = DEFAULT_TICK_S,
        sleep: Callable[[float], None] = time.sleep,
        silence_warn_s: float | None | _Default = _SILENCE_DEFAULT,
        silence_reconnect_s: float | None | _Default = _SILENCE_DEFAULT,
    ) -> None:
        if isinstance(silence_warn_s, _Default):
            silence_warn_s = DEFAULT_SILENCE_WARN_S if band == "+" else None
        if isinstance(silence_reconnect_s, _Default):
            silence_reconnect_s = DEFAULT_SILENCE_RECONNECT_S if band == "+" else None
        if silence_warn_s is not None and silence_warn_s <= 0:
            raise ValueError(f"silence_warn_s must be positive or None, got {silence_warn_s}")
        if silence_reconnect_s is not None and silence_reconnect_s <= 0:
            raise ValueError(
                f"silence_reconnect_s must be positive or None, got {silence_reconnect_s}"
            )
        if (
            silence_warn_s is not None
            and silence_reconnect_s is not None
            and silence_warn_s >= silence_reconnect_s
        ):
            raise ValueError(
                f"silence_warn_s ({silence_warn_s}) must be below "
                f"silence_reconnect_s ({silence_reconnect_s})"
            )
        if flush_interval_s <= 0:
            raise ValueError(f"flush_interval_s must be positive, got {flush_interval_s}")
        if max_buffered_spots < 1:
            raise ValueError(f"max_buffered_spots must be at least 1, got {max_buffered_spots}")
        if tick_s <= 0:
            raise ValueError(f"tick_s must be positive, got {tick_s}")
        self.out_dir = Path(out_dir)
        self.band = band
        self._on_flush = on_flush or write_hourly_parquet
        self._clock = clock or _utc_now
        self.flush_interval = dt.timedelta(seconds=flush_interval_s)
        self.max_buffered_spots = max_buffered_spots
        self.tick_s = tick_s
        self._sleep = sleep
        self._silence_warn = (
            None if silence_warn_s is None else dt.timedelta(seconds=silence_warn_s)
        )
        self._silence_reconnect = (
            None if silence_reconnect_s is None else dt.timedelta(seconds=silence_reconnect_s)
        )

        # _lock guards _buffers, _buffered, dropped and _dropped_logged, and
        # the silence watchdog's state: _last_message_at, _silent_since,
        # _activity_at, _last_silence_warn_at, _restarting and _mqtt_connected
        # (written by paho's network thread, read by the main thread's
        # check_silence).
        # _flush_lock serializes whole flushes so one hourly file is never
        # written by two flushes at once.
        self._lock = threading.Lock()
        self._flush_lock = threading.Lock()
        self._buffers: dict[dt.datetime, deque[dict]] = {}
        self._buffered = 0
        self.dropped: Counter[str] = Counter()
        self._dropped_logged: Counter[str] = Counter()
        self.failed_flushes = 0
        self.flush_results: deque[FlushResult] = deque(maxlen=1000)
        self._last_flush_at = self._clock()
        self._stop_requested = False
        # Two silence references. The warning counts from _silent_since: the
        # last message, or construction before any. The restart counts from
        # _activity_at: the latest of the last message, the last accepted
        # connect, the last silence restart and construction. A reconnect
        # that brings no message therefore never hides the warning, but does
        # defer the next forced restart. Warnings name _last_message_at.
        self._last_message_at: dt.datetime | None = None
        self._silent_since = self._last_flush_at
        self._activity_at = self._last_flush_at
        self._last_silence_warn_at: dt.datetime | None = None
        self._restarting = False
        self._mqtt_connected = False

        self._client = (client_factory or self._default_client)()
        self._client.on_connect = self._on_connect
        self._client.on_message = self._on_message
        self._client.on_disconnect = self._on_disconnect
        self._client.on_subscribe = self._on_subscribe

    def _default_client(self) -> mqtt.Client:
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        client.tls_set()
        return client

    def _on_connect(self, client, userdata, flags, reason_code, properties=None) -> None:
        topic = pskr_topic(self.band)
        if _connect_refused(reason_code):
            with self._lock:
                self._mqtt_connected = False
            logger.error(
                "broker refused the connection (reason_code=%s); not subscribing, paho will retry",
                reason_code,
            )
            return
        with self._lock:
            self._mqtt_connected = True
            self._activity_at = self._clock()
        logger.info("connected (reason_code=%s), subscribing to %s", reason_code, topic)
        client.subscribe(topic)

    def _on_disconnect(self, client, userdata, flags, reason_code, properties=None) -> None:
        with self._lock:
            self._mqtt_connected = False
            restarting = self._restarting
        if restarting:
            logger.debug("disconnected (reason_code=%s) for the silence restart", reason_code)
        else:
            logger.warning("disconnected (reason_code=%s); paho will reconnect", reason_code)

    def _on_subscribe(self, client, userdata, mid, reason_code_list, properties=None) -> None:
        """paho's network thread calls this with the broker's SUBACK; nothing
        may escape it. A refused subscription keeps the connection up, so it
        is logged at ERROR here (the silence restart retries it)."""
        try:
            topic = pskr_topic(self.band)
            if isinstance(reason_code_list, (list, tuple)):
                codes = list(reason_code_list)
            else:
                codes = [reason_code_list]
            refused = [code for code in codes if _subscribe_refused(code)]
            if refused:
                logger.error(
                    "broker refused the subscription to %s: %s",
                    topic,
                    ", ".join(str(code) for code in refused),
                )
            else:
                logger.info(
                    "subscribed to %s (%s)", topic, ", ".join(str(code) for code in codes)
                )
        except Exception:
            logger.exception("could not read the subscribe result")

    def _on_message(self, client, userdata, msg) -> None:
        """paho's network thread calls this; nothing may escape it. Every
        message, valid or not, stamps the arrival time for `check_silence`."""
        now = self._clock()
        with self._lock:
            self._last_message_at = now
            self._silent_since = now
            self._activity_at = now
            self._last_silence_warn_at = None
        try:
            payload = json.loads(msg.payload)
        except Exception:
            with self._lock:
                self.dropped["malformed"] += 1
            return
        try:
            self.ingest(payload)
        except Exception:
            with self._lock:
                self.dropped["ingest_error"] += 1
                n = self.dropped["ingest_error"]
            if n == 1 or n % 1000 == 0:
                logger.exception("ingest failed (%d so far); message dropped", n)

    def ingest(self, payload: object) -> bool:
        """Buffer one decoded JSON payload under its own UTC hour, or drop and
        count it. Returns True when buffered. Also the entry point tests use
        to drive the accumulator without a real MQTT message object."""
        now = self._clock()
        ts = spot_time(payload)
        if not isinstance(payload, dict):
            reason = "malformed"
        elif ts is None:
            reason = "no_time"
        elif ts - now > MAX_AHEAD:
            reason = "too_far_ahead"
        elif now - ts > MAX_BEHIND:
            reason = "too_late"
        else:
            reason = ""
        with self._lock:
            if reason or ts is None:
                self.dropped[reason or "no_time"] += 1
                return False
            hour = ts.replace(minute=0, second=0, microsecond=0)
            buffer = self._buffers.get(hour)
            if buffer is None:
                buffer = self._buffers[hour] = deque()
            buffer.append(payload)
            self._buffered += 1
            self._enforce_cap_locked()
        return True

    def _enforce_cap_locked(self) -> None:
        """Drop the oldest hour's earliest arrivals until under the cap.
        Caller holds `_lock`."""
        while self._buffered > self.max_buffered_spots and self._buffers:
            oldest = min(self._buffers)
            buffer = self._buffers[oldest]
            buffer.popleft()
            self._buffered -= 1
            self.dropped["buffer_cap"] += 1
            if not buffer:
                del self._buffers[oldest]

    def buffered_count(self) -> int:
        with self._lock:
            return self._buffered

    def buffered_by_hour(self) -> dict[dt.datetime, int]:
        with self._lock:
            return {hour: len(buffer) for hour, buffer in sorted(self._buffers.items())}

    def flush(self) -> list[FlushResult]:
        """Write every buffered hour, oldest first, and return the results of
        the writes that succeeded ([] when nothing is buffered). Each hour's
        batch is taken out of the buffer and written outside `_lock`; a
        failed write puts it back ahead of anything that arrived meanwhile,
        so the next flush retries it. Never raises."""
        results: list[FlushResult] = []
        with self._flush_lock:
            with self._lock:
                hours = sorted(self._buffers)
            for hour in hours:
                with self._lock:
                    batch = self._buffers.pop(hour, None)
                    if not batch:
                        continue
                    self._buffered -= len(batch)
                n_batch = len(batch)
                out_path = self.out_dir / f"pskreporter-{hour:%Y-%m-%dT%H}.parquet"
                try:
                    result = self._on_flush(list(batch), hour, out_path)
                except Exception:
                    with self._lock:
                        self.failed_flushes += 1
                        newer = self._buffers.get(hour)
                        if newer:
                            batch.extend(newer)
                        self._buffers[hour] = batch
                        self._buffered += n_batch
                        self._enforce_cap_locked()
                    logger.exception(
                        "flush of %s failed; keeping %d spots buffered for the next try",
                        out_path.name,
                        n_batch,
                    )
                    continue
                results.append(result)
                self.flush_results.append(result)
                logger.info(
                    "wrote %s: %d buffered payloads, %d rows in file",
                    out_path.name,
                    n_batch,
                    result.n_qualifying,
                )
            self._log_drops()
        return results

    def _log_drops(self) -> None:
        with self._lock:
            delta = self.dropped - self._dropped_logged
            self._dropped_logged = Counter(self.dropped)
        capped = delta.pop("buffer_cap", 0)
        if capped:
            logger.warning(
                "buffer cap of %d spots reached: dropped the %d oldest spots",
                self.max_buffered_spots,
                capped,
            )
        if delta:
            logger.info(
                "dropped %d messages since the last flush: %s",
                sum(delta.values()),
                dict(sorted(delta.items())),
            )

    def flush_if_due(self) -> list[FlushResult]:
        """Flush when `flush_interval` has passed since the last timer flush.
        A clock that stepped backwards counts as due, so an NTP correction
        cannot stall flushing."""
        now = self._clock()
        if self._last_flush_at <= now < self._last_flush_at + self.flush_interval:
            return []
        self._last_flush_at = now
        return self.flush()

    def check_silence(self) -> None:
        """Warn, or restart the connection, when no message has arrived for a
        while. When `silence_warn_s` has passed since the last message (or
        construction, before any) it logs a WARNING naming the last message
        time and the topic, then at most once per `flush_interval` until a
        message arrives. When `silence_reconnect_s` has passed since the
        latest message, accepted connect, silence restart or construction it
        restarts the connection instead (that tick's warning). A clock that
        stepped backwards re-arms both timers from now, so an NTP correction
        cannot stall or spam the watchdog. Does nothing when both thresholds
        are off."""
        if self._silence_warn is None and self._silence_reconnect is None:
            return
        now = self._clock()
        topic = pskr_topic(self.band)
        with self._lock:
            if now < self._silent_since or now < self._activity_at:
                self._silent_since = now
                self._activity_at = now
                self._last_silence_warn_at = None
                return
            silence = now - self._silent_since
            inactive = now - self._activity_at
            last_message = self._last_message_at
            connected = self._mqtt_connected
            restart = self._silence_reconnect is not None and inactive >= self._silence_reconnect
            if not restart:
                if self._silence_warn is None or silence < self._silence_warn:
                    return
                last_warn = self._last_silence_warn_at
                if last_warn is not None and last_warn <= now < last_warn + self.flush_interval:
                    return
                self._last_silence_warn_at = now
        if restart:
            self._restart_connection(silence, last_message, topic)
        elif last_message is None:
            logger.warning(
                "no message since startup on %s for %s (mqtt connected=%s)",
                topic,
                silence,
                connected,
            )
        else:
            logger.warning(
                "no message since %s on %s for %s (mqtt connected=%s)",
                last_message.isoformat(),
                topic,
                silence,
                connected,
            )

    def _restart_connection(
        self, silence: dt.timedelta, last_message: dt.datetime | None, topic: str
    ) -> None:
        """Tear the client down and start it again on the main thread. Not
        `reconnect()`: it connects on this thread and raises when the broker
        is unreachable, and it cannot revive a dead network thread
        (docs/DECISIONS/0015-pskreporter-silence-watchdog.md). The fresh
        CONNACK resubscribes through `_on_connect`."""
        if last_message is None:
            logger.warning(
                "no message on %s for %s since startup; restarting the connection", topic, silence
            )
        else:
            logger.warning(
                "no message on %s for %s (last message %s); restarting the connection",
                topic,
                silence,
                last_message.isoformat(),
            )
        with self._lock:
            self._restarting = True
        try:
            self._stop_client("silence restart")
            try:
                self._start_client()
            except Exception:
                logger.exception("starting the client failed during silence restart")
        finally:
            now = self._clock()
            with self._lock:
                self._restarting = False
                self._activity_at = now
                self._last_silence_warn_at = now

    def _start_client(self) -> None:
        self._client.connect_async(PSKR_MQTT_HOST, PSKR_MQTT_PORT_TLS)
        self._client.loop_start()

    def _stop_client(self, during: str) -> None:
        for step in (self._client.disconnect, self._client.loop_stop):
            try:
                step()
            except Exception:
                logger.exception("%s failed during %s", getattr(step, "__name__", step), during)

    def request_stop(self) -> None:
        """Ask `run_forever` to stop within about one tick. Only sets a flag
        and takes no lock, so it is safe to call from a signal handler."""
        self._stop_requested = True

    def run_forever(self) -> int:
        """Stream until `request_stop()`, flushing on the timer and checking
        for silence after each flush check, then disconnect, write everything
        still buffered and return how many spots could not be written (0 on a
        clean stop)."""
        self._start_client()
        try:
            while not self._stop_requested:
                self._sleep(self.tick_s)
                self.flush_if_due()
                self.check_silence()
        finally:
            self._stop_client("shutdown")
            self.flush()
        left = self.buffered_count()
        if left:
            by_hour = {f"{hour:%Y-%m-%dT%H}": n for hour, n in self.buffered_by_hour().items()}
            logger.error("shutdown: %d buffered spots could not be written (by hour: %s)", left, by_hour)
        return left


def _temp_path_for(out_path: Path) -> Path:
    """A temporary name in the hourly file's own directory that readers never
    match: it starts with '.' (not 'pskreporter-') and ends in '.tmp' (not
    '.parquet')."""
    return out_path.with_name(f".{out_path.stem}.{secrets.token_hex(4)}.tmp")


def write_hourly_parquet(raw_payloads: list[dict], hour: dt.datetime, out_path: Path) -> FlushResult:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rejection_counts: dict[str, int] = {}
    n_parsed = 0
    rows: list[dict] = []
    for payload in raw_payloads:
        parsed = parse_pskreporter_payload(payload)
        if parsed is None:
            continue
        n_parsed += 1
        ok, reason = is_qualifying_spot(parsed)
        if not ok:
            rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
            continue
        rows.append(parsed)

    if not rows:
        spots = pl.DataFrame(schema=SPOT_SCHEMA)
    else:
        spots = pl.DataFrame(rows, schema_overrides={"ts": pl.Datetime("us", "UTC")})
        spots = normalize_spot_columns(spots)
        spots = dedup_spots(spots)

    if out_path.exists():
        # normalize_spot_columns on both sides -- see its docstring for why a
        # column-order mismatch here (not just a schema mismatch) can crash
        # this concat even when both frames are nominally SPOT_SCHEMA-shaped.
        existing = normalize_spot_columns(pl.read_parquet(out_path))
        spots = dedup_spots(pl.concat([existing, normalize_spot_columns(spots)], how="vertical_relaxed"))
    # Write beside the target, then swap it in: a reader sees the old file or
    # the new one, never a half-written one, and a failed write leaves the old
    # file as it was.
    tmp_path = _temp_path_for(out_path)
    try:
        spots.write_parquet(tmp_path)
        os.replace(tmp_path, out_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    return FlushResult(
        hour=hour,
        path=out_path,
        n_received=len(raw_payloads),
        n_parsed=n_parsed,
        n_qualifying=spots.height,
        rejection_counts=rejection_counts,
    )
