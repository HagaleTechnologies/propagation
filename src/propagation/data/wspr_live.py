"""Live WSPR spots from wspr.live (PRO-25).

`python -m propagation.data.wspr_live --out-dir DIR` fetches recent WSPR spots
from the free read-only query interface at https://db1.wspr.live/ and merges
them into the hourly spot files `wsprnet-YYYY-MM-DDTHH.parquet` that the live
scorer reads (`python -m propagation.serving.score --spots-dir DIR`).

Each row is mapped exactly as the archive parser (`wsprnet.parse_wsprnet_row`)
maps an archive line, then runs the shared hygiene (`is_qualifying_spot`) and
dedup (`dedup_spots`), so live data looks like the data the models learned
from. The `code` column is never selected or filtered, so every WSPR-family
submode is kept, as in the archive route.

A run starts 10 minutes before the previous run's stored end, sends at most 10
requests in any 60 seconds (wspr.live asks for at most 20 a minute), and
waits longer after an HTTP 429 or 5xx reply. Operator guide: docs/wspr-live.md.
Decisions: docs/DECISIONS/0011-wspr-live-fetcher.md.

Exit codes: 0 fetched, 1 stopped early or failed, 64 usage error, 75 busy.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import secrets
import sys
import time
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import polars as pl

from propagation.contract.cli import _now_arg, _Parser
from propagation.data.dedup import dedup_spots
from propagation.data.hygiene import is_qualifying_spot
from propagation.data.schema import SPOT_SCHEMA, normalize_spot_columns
from propagation.data.spaceweather import LiveFeedError, _one_line, _read_capped
from propagation.data.wsprnet import WSPR_BAND_CODE_TO_BAND, ExtractResult

WSPR_LIVE_URL = "https://db1.wspr.live/"
USER_AGENT = "propagation-wspr-live/1"
BAND_TO_WSPR_CODE: dict[str, int] = {band: code for code, band in WSPR_BAND_CODE_TO_BAND.items()}
ALL_BANDS: tuple[str, ...] = tuple(WSPR_BAND_CODE_TO_BAND.values())
COLUMNS: tuple[str, ...] = (
    "ts", "band", "rx_sign", "rx_loc", "tx_sign", "tx_loc", "frequency", "power", "snr",
)
# The only query this module sends. Every {...} is filled with integers by
# build_query; nothing else ever enters the string.
QUERY_TEMPLATE = (
    "SELECT toUnixTimestamp(time) AS ts, band, rx_sign, rx_loc, tx_sign, tx_loc, "
    "frequency, power, snr FROM wspr.rx "
    "WHERE time >= toDateTime({since}) AND time < toDateTime({until}) "
    "AND band IN ({bands}) ORDER BY time, id LIMIT {limit} FORMAT JSONCompact"
)
DEFAULT_LIMIT = 100_000
MAX_LIMIT = 200_000
MAX_REQUESTS_PER_WINDOW = 10
RATE_WINDOW_S = 60.0
OVERLAP = timedelta(minutes=10)
MAX_LOOKBACK = timedelta(hours=24, minutes=30)
MAX_LOOKBACK_HOURS_LIMIT = 168.0
BACKOFF_BASE_S = 30.0
BACKOFF_MAX_S = 300.0
MAX_ATTEMPTS = 4
MAX_BYTES = 32 * 1024 * 1024
DEADLINE_S = 60.0
ERROR_BODY_BYTES = 2_000
ERROR_MESSAGE_CHARS = 300
STATE_NAME = ".wspr_live_state.json"
STATE_VERSION = 1
LOCK_NAME = ".wspr_live.lock"
FILE_PREFIX = "wsprnet"
EX_BUSY = 75
PROG = "python -m propagation.data.wspr_live"

_UTC = timezone.utc
_MIN_SLEEP_S = 0.01
_MAX_TS = 2**32 - 1  # wspr.live serves ts as UInt32
_INT16_MIN, _INT16_MAX = -(2**15), 2**15 - 1
_INT64_MAX = 2**63 - 1


class WsprLiveError(Exception):
    """wspr.live refused or broke a request, or a page could not be stored."""


# --- query -----------------------------------------------------------------


def _epoch(name: str, value: datetime) -> int:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return int(value.timestamp())


def _band_codes(bands: Iterable[str]) -> list[int]:
    if isinstance(bands, str):
        raise TypeError("bands must be a sequence of band names, not a string")
    names = list(bands)
    if not names:
        raise ValueError("bands must name at least one band")
    unknown = sorted({b for b in names if b not in BAND_TO_WSPR_CODE}, key=str)
    if unknown:
        raise ValueError(f"unknown band(s) {unknown}; known: {', '.join(ALL_BANDS)}")
    return sorted({BAND_TO_WSPR_CODE[b] for b in names})


def build_query(bands: Sequence[str], since: datetime, until: datetime, limit: int) -> str:
    """The one SQL text sent to wspr.live: QUERY_TEMPLATE filled with integers only."""
    codes = _band_codes(bands)
    since_s = _epoch("since", since)
    until_s = _epoch("until", until)
    if until_s <= since_s:
        raise ValueError(f"until ({until.isoformat()}) must be after since ({since.isoformat()})")
    if type(limit) is not int:
        raise TypeError(f"limit must be an int, got {type(limit).__name__}")
    if not 1 <= limit <= MAX_LIMIT:
        raise ValueError(f"limit must be in 1..{MAX_LIMIT}, got {limit}")
    return QUERY_TEMPLATE.format(
        since=int(since_s),
        until=int(until_s),
        bands=", ".join(str(int(c)) for c in codes),
        limit=int(limit),
    )


# --- parsing ---------------------------------------------------------------


def _as_int(value: Any) -> int | None:
    """An int, or a numeric string as the archive parser's int() accepts it.
    Rejects bool, float and anything else."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


def _fields(row: Any) -> tuple[int, int, str, str, str, str, int | None, int, int] | None:
    """One JSONCompact row in COLUMNS order, typed; None when malformed."""
    if not isinstance(row, list) or len(row) != len(COLUMNS):
        return None
    ts, band, rx_sign, rx_loc, tx_sign, tx_loc, frequency, power, snr = row
    ts_i, band_i, power_i, snr_i = _as_int(ts), _as_int(band), _as_int(power), _as_int(snr)
    if ts_i is None or band_i is None or power_i is None or snr_i is None:
        return None
    # Out-of-range values would crash the datetime conversion or the cast to
    # SPOT_SCHEMA (Int16 S/N and power, Int64 frequency) for the whole page.
    if not 0 <= ts_i <= _MAX_TS or not (_INT16_MIN <= power_i <= _INT16_MAX
                                        and _INT16_MIN <= snr_i <= _INT16_MAX):
        return None
    if not all(isinstance(s, str) for s in (rx_sign, rx_loc, tx_sign, tx_loc)):
        return None
    freq_hz = _as_int(frequency)
    if freq_hz is not None and not 0 <= freq_hz <= _INT64_MAX:
        freq_hz = None
    return ts_i, band_i, rx_sign, rx_loc, tx_sign, tx_loc, freq_hz, power_i, snr_i


def _row_dict(fields: tuple[int, int, str, str, str, str, int | None, int, int], band: str) -> dict:
    ts, _code, rx_sign, rx_loc, tx_sign, tx_loc, freq_hz, power, snr = fields
    # Same keys and values as wsprnet.parse_wsprnet_row: archive column 2/3 is
    # the reporter (rx), column 6/7 the transmitter (tx).
    return {
        "source": "wsprnet",
        "ts": ts,
        "band": band,
        "mode": "WSPR",
        "freq_hz": freq_hz,
        "dx_call": tx_sign.strip().upper(),
        "de_call": rx_sign.strip().upper(),
        "dx_grid": (tx_loc.strip().upper() or None),
        "de_grid": (rx_loc.strip().upper() or None),
        "dx_lat": None,
        "dx_lon": None,
        "de_lat": None,
        "de_lon": None,
        "snr_db": snr,
        "tx_dbm": power,
    }


def parse_wspr_live_row(row: Any) -> dict | None:
    """The dict `parse_wsprnet_row` gives for the same spot, or None for a
    malformed row or a band code outside WSPR_BAND_CODE_TO_BAND."""
    fields = _fields(row)
    if fields is None:
        return None
    band = WSPR_BAND_CODE_TO_BAND.get(fields[1])
    if band is None:
        return None
    return _row_dict(fields, band)


def _decode(body: bytes) -> list[Any]:
    """The `data` rows of a JSONCompact body whose `meta` names equal COLUMNS."""
    try:
        payload = json.loads(body)
    except (ValueError, RecursionError) as exc:
        raise WsprLiveError(f"response is not JSON: {_one_line(exc)}") from None
    if not isinstance(payload, dict):
        raise WsprLiveError("response is not a JSONCompact object")
    meta, data = payload.get("meta"), payload.get("data")
    if not isinstance(meta, list) or not isinstance(data, list):
        raise WsprLiveError("response lacks meta or data")
    names = [m.get("name") if isinstance(m, dict) else None for m in meta]
    if names != list(COLUMNS):
        raise WsprLiveError(f"response columns {names} differ from {list(COLUMNS)}")
    return data


def _empty_spots() -> pl.DataFrame:
    return pl.DataFrame(schema=SPOT_SCHEMA)


def _finish(rows: list[dict]) -> pl.DataFrame:
    if not rows:
        return _empty_spots()
    spots = pl.DataFrame(rows, schema_overrides={"ts": pl.Datetime("us", "UTC")})
    return dedup_spots(normalize_spot_columns(spots)).cast(SPOT_SCHEMA)


def _extract_rows(data: Sequence[Any]) -> tuple[ExtractResult, int]:
    """(result, rows that passed hygiene before dedup)."""
    n_parsed = 0
    rejection_counts: dict[str, int] = {}
    rows: list[dict] = []
    for raw in data:
        fields = _fields(raw)
        if fields is None:
            continue
        n_parsed += 1
        band = WSPR_BAND_CODE_TO_BAND.get(fields[1])
        if band is None:
            rejection_counts["unsupported_band"] = rejection_counts.get("unsupported_band", 0) + 1
            continue
        parsed = _row_dict(fields, band)
        parsed["ts"] = datetime.fromtimestamp(parsed["ts"], tz=_UTC)
        ok, reason = is_qualifying_spot(parsed)
        if not ok:
            key = reason or "rejected"
            rejection_counts[key] = rejection_counts.get(key, 0) + 1
            continue
        rows.append(parsed)
    spots = _finish(rows)
    result = ExtractResult(
        spots=spots,
        n_lines_read=len(data),
        n_parsed=n_parsed,
        n_qualifying=spots.height,
        rejection_counts=rejection_counts,
    )
    return result, len(rows)


def extract_wspr_live_response(body: bytes) -> ExtractResult:
    """Spots in SPOT_SCHEMA from one wspr.live JSONCompact body.

    `n_lines_read` counts data rows; `n_parsed` the well-formed ones (an
    unknown band code included, counted as `unsupported_band`);
    `n_qualifying` the rows left after hygiene and dedup."""
    result, _ = _extract_rows(_decode(body))
    return result


# --- rate limit and requests -----------------------------------------------


class RequestBudget:
    """At most `max_requests` request starts in any `window_s` seconds, on a
    wall clock so the budget can be carried across runs (`recent`)."""

    def __init__(
        self,
        max_requests: int = MAX_REQUESTS_PER_WINDOW,
        window_s: float = RATE_WINDOW_S,
        *,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
        recent: Iterable[float] = (),
    ) -> None:
        if max_requests < 1 or window_s <= 0:
            raise ValueError("max_requests must be >= 1 and window_s > 0")
        self.max_requests = max_requests
        self.window_s = window_s
        self._clock = clock
        self._sleep = sleep
        # A start later than now (a clock stepped back since the last run, or
        # a hand-edited state file) would block every request until it passes.
        now = clock()
        past = sorted(float(t) for t in recent if float(t) <= now)
        self._starts: deque[float] = deque(past[-max_requests:])

    def acquire(self) -> float:
        """Wait until one more request may start, record it, return its start time."""
        while True:
            now = self._clock()
            while self._starts and self._starts[0] + self.window_s <= now:
                self._starts.popleft()
            if len(self._starts) < self.max_requests:
                break
            wait = self._starts[0] + self.window_s - now
            self._sleep(min(max(wait, _MIN_SLEEP_S), self.window_s))
        self._starts.append(now)
        while len(self._starts) > self.max_requests:
            self._starts.popleft()
        return now

    @property
    def recent(self) -> list[float]:
        return list(self._starts)


@dataclass
class _Counters:
    requests: int = 0
    retried: int = 0
    backoff_s: float = 0.0


def _retry_after_s(value: str | None) -> int | None:
    if value is None:
        return None
    text = value.strip()
    return int(text) if text.isascii() and text.isdigit() else None


def backoff_s(attempt: int, retry_after: int | None = None) -> float:
    """Wait before retry number attempt+1: 30, 60, 120 s ..., at least
    Retry-After when it is an integer, at most BACKOFF_MAX_S."""
    base = BACKOFF_BASE_S * (2 ** attempt)
    return float(min(BACKOFF_MAX_S, max(retry_after or 0, base)))


def _read_head(resp: httpx.Response) -> str:
    buf = b""
    for chunk in resp.iter_bytes():
        buf += chunk
        if len(buf) >= ERROR_BODY_BYTES:
            break
    text = buf[:ERROR_BODY_BYTES].decode("utf-8", "replace").strip()
    return text.splitlines()[0].strip() if text else ""


def _get(
    client: httpx.Client,
    query: str,
    budget: RequestBudget,
    counters: _Counters,
    *,
    sleep: Callable[[float], None],
    max_bytes: int,
    deadline_s: float,
) -> bytes:
    """GET one query, retrying 429, 5xx and transport errors with backoff."""
    for attempt in range(MAX_ATTEMPTS):
        budget.acquire()
        counters.requests += 1
        if attempt:
            counters.retried += 1
        retry_after: int | None = None
        try:
            deadline_at = time.monotonic() + deadline_s
            with client.stream(
                "GET",
                WSPR_LIVE_URL,
                params={"query": query},
                headers={"User-Agent": USER_AGENT},
                follow_redirects=False,
            ) as resp:
                status = resp.status_code
                if status == 200:
                    return _read_capped(resp.iter_bytes(), max_bytes=max_bytes, deadline_at=deadline_at)
                if status == 429 or 500 <= status <= 599:
                    retry_after = _retry_after_s(resp.headers.get("Retry-After"))
                    reason = f"HTTP {status}"
                else:
                    head = _read_head(resp)
                    message = f"HTTP {status}: {head}" if head else f"HTTP {status}"
                    raise WsprLiveError(message[:ERROR_MESSAGE_CHARS])
        except httpx.TransportError as exc:
            reason = _one_line(exc)
        if attempt == MAX_ATTEMPTS - 1:
            raise WsprLiveError(f"gave up after {MAX_ATTEMPTS} attempts: {reason}")
        wait = backoff_s(attempt, retry_after)
        counters.backoff_s += wait
        sleep(wait)
    raise AssertionError("unreachable")  # pragma: no cover


# --- hourly files ----------------------------------------------------------


@dataclass(frozen=True)
class HourFileWrite:
    path: Path
    rows_before: int
    rows_after: int


def hour_file(out_dir: Path | str, hour: datetime) -> Path:
    """`<out_dir>/wsprnet-YYYY-MM-DDTHH.parquet`, the name the scorer reads."""
    return Path(out_dir) / f"{FILE_PREFIX}-{hour.astimezone(_UTC):%Y-%m-%dT%H}.parquet"


def _temp_path(path: Path) -> Path:
    """Beside `path`, starting with '.' and ending in '.tmp', so no reader matches it."""
    return path.with_name(f".{path.stem}.{secrets.token_hex(4)}.tmp")


def _replace_atomically(path: Path, write: Callable[[Path], None]) -> None:
    tmp = _temp_path(path)
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def merge_into_hour_files(spots: pl.DataFrame, out_dir: Path | str) -> list[HourFileWrite]:
    """Merge `spots` into one file per UTC hour of `ts`, deduped within the
    file, by atomic replace. Returns rows before and after per file."""
    out_dir = Path(out_dir)
    if spots.height == 0:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    spots = normalize_spot_columns(spots).cast(SPOT_SCHEMA)
    hours = spots.get_column("ts").dt.truncate("1h")
    writes: list[HourFileWrite] = []
    for hour in sorted(hours.unique().to_list()):
        part = spots.filter(hours == hour)
        path = hour_file(out_dir, hour)
        before = 0
        if path.exists():
            existing = normalize_spot_columns(pl.read_parquet(path)).cast(SPOT_SCHEMA)
            before = existing.height
            part = pl.concat([existing, part], how="vertical_relaxed")
        merged = dedup_spots(part).cast(SPOT_SCHEMA)
        _replace_atomically(path, merged.write_parquet)
        writes.append(HourFileWrite(path=path, rows_before=before, rows_after=merged.height))
    return writes


# --- state -----------------------------------------------------------------


def _fmt_time(t: datetime) -> str:
    return t.astimezone(_UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_time(text: Any) -> datetime | None:
    if not isinstance(text, str):
        return None
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.utcoffset() is None:
        return None
    return parsed.astimezone(_UTC)


def _new_state() -> dict[str, Any]:
    return {"version": STATE_VERSION, "until": {}, "requests": []}


def read_state(out_dir: Path | str) -> dict[str, Any]:
    """The state file as {"version", "until": {band: datetime}, "requests":
    [unix seconds]}; a fresh state when the file does not exist."""
    path = Path(out_dir) / STATE_NAME
    if not path.exists():
        return _new_state()
    try:
        payload = json.loads(path.read_bytes())
    except (OSError, ValueError, RecursionError) as exc:
        raise WsprLiveError(f"{path}: unreadable state file: {_one_line(exc)}") from None
    if not isinstance(payload, dict) or payload.get("version") != STATE_VERSION:
        version = payload.get("version") if isinstance(payload, dict) else None
        raise WsprLiveError(f"{path}: state version {version!r} is not {STATE_VERSION}")
    raw_until = payload.get("until", {})
    raw_requests = payload.get("requests", [])
    if not isinstance(raw_until, dict) or not isinstance(raw_requests, list):
        raise WsprLiveError(f"{path}: state file has the wrong shape")
    until: dict[str, datetime] = {}
    for band, text in raw_until.items():
        parsed = _parse_time(text)
        if band not in BAND_TO_WSPR_CODE or parsed is None:
            raise WsprLiveError(f"{path}: bad stored end {band!r}: {text!r}")
        until[band] = parsed
    requests: list[float] = []
    for t in raw_requests:
        if isinstance(t, bool) or not isinstance(t, (int, float)):
            raise WsprLiveError(f"{path}: bad request time {t!r}")
        requests.append(float(t))
    return {"version": STATE_VERSION, "until": until, "requests": requests[-MAX_REQUESTS_PER_WINDOW:]}


def write_state(out_dir: Path | str, state: dict[str, Any]) -> None:
    """Write the state file by atomic replace."""
    path = Path(out_dir) / STATE_NAME
    payload = {
        "requests": [float(t) for t in state.get("requests", [])][-MAX_REQUESTS_PER_WINDOW:],
        "until": {band: _fmt_time(t) for band, t in state.get("until", {}).items()},
        "version": STATE_VERSION,
    }
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    _replace_atomically(path, lambda tmp: tmp.write_text(text, encoding="utf-8"))


def _floor_even_minute(t: datetime) -> datetime:
    t = t.astimezone(_UTC).replace(second=0, microsecond=0)
    return t - timedelta(minutes=t.minute % 2)


def _floor_quarter_hour(t: datetime) -> datetime:
    t = t.astimezone(_UTC).replace(second=0, microsecond=0)
    return t - timedelta(minutes=t.minute % 15)


def plan_window(
    state: dict[str, Any], bands: Sequence[str], now: datetime, max_lookback: timedelta = MAX_LOOKBACK
) -> tuple[datetime, datetime]:
    """(since, until) for one run. `until` is `now` floored to the even minute.
    The lookback floor is max_lookback before the earlier of `until` and `now`
    floored to the quarter hour: the scorer's history starts HISTORY_LOOKBACK
    before its issue time, which is `now` floored to the quarter hour
    (serving.score.issue_times). `since` is the earliest per-band start
    (stored end - OVERLAP, or the floor without a stored end), never earlier
    than the floor. since >= until means there is nothing to fetch."""
    _epoch("now", now)
    until = _floor_even_minute(now)
    floor = min(until, _floor_quarter_hour(now)) - max_lookback
    stored: dict[str, datetime] = state.get("until", {})
    starts = []
    for band in bands:
        end = stored.get(band)
        starts.append(floor if end is None else max(end - OVERLAP, floor))
    return min(starts), until


# --- fetch -----------------------------------------------------------------


@dataclass
class FetchSummary:
    out_dir: Path
    since: datetime
    until: datetime
    reached: datetime
    requests: int = 0
    retried: int = 0
    backoff_s: float = 0.0
    rows_read: int = 0
    malformed: int = 0
    passed: int = 0
    rejection_counts: dict[str, int] = field(default_factory=dict)
    writes: dict[Path, HourFileWrite] = field(default_factory=dict)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None

    def add_writes(self, writes: Iterable[HourFileWrite]) -> None:
        for w in writes:
            first = self.writes.get(w.path)
            before = first.rows_before if first is not None else w.rows_before
            self.writes[w.path] = HourFileWrite(path=w.path, rows_before=before, rows_after=w.rows_after)


def _cut_index(data: list[Any], limit: int) -> tuple[int, int | None]:
    """(rows to keep, cut epoch) for a page. A page with fewer than `limit`
    rows is kept whole (cut None); a full page drops its last slot."""
    if len(data) < limit:
        return len(data), None
    cut: int | None = None
    for raw in reversed(data):
        fields = _fields(raw)
        if fields is not None:
            cut = fields[0]
            break
    if cut is None:
        return len(data), None
    keep = len(data)
    while keep > 0:
        fields = _fields(data[keep - 1])
        if fields is not None and fields[0] < cut:
            break
        keep -= 1
    return keep, cut


def _validated_bands(bands: Iterable[str]) -> list[str]:
    _band_codes(bands)
    seen: list[str] = []
    for b in bands:
        if b not in seen:
            seen.append(b)
    return seen


def fetch_wspr_live(
    out_dir: Path | str,
    bands: Sequence[str],
    now: datetime,
    *,
    client: httpx.Client | None = None,
    limit: int = DEFAULT_LIMIT,
    max_lookback: timedelta = MAX_LOOKBACK,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
    max_bytes: int = MAX_BYTES,
    deadline_s: float = DEADLINE_S,
) -> FetchSummary:
    """Fetch and store every requested band's spots from 10 minutes before
    its stored end (or `max_lookback` back from the quarter hour, see
    plan_window) up to `now` floored to the even minute. Stops at the first
    error and reports it in `FetchSummary.error`; pages stored before it stay
    stored and the stored end moves to them.
    Raises WsprLiveError, before any request, for a bad state file."""
    out_dir = Path(out_dir)
    bands = _validated_bands(bands)
    if max_lookback <= timedelta(0):
        raise ValueError("max_lookback must be positive")
    state = read_state(out_dir)
    since, until = plan_window(state, bands, now, max_lookback)
    summary = FetchSummary(out_dir=out_dir, since=since, until=until, reached=min(since, until))
    if since >= until:
        summary.since = summary.reached = until
        return summary

    out_dir.mkdir(parents=True, exist_ok=True)
    budget = RequestBudget(clock=clock, sleep=sleep, recent=state["requests"])
    counters = _Counters()
    owns_client = client is None
    if client is None:
        client = httpx.Client(timeout=httpx.Timeout(60.0, connect=10.0))
    page_since = since
    try:
        while page_since < until:
            query = build_query(bands, page_since, until, limit)
            try:
                body = _get(
                    client, query, budget, counters,
                    sleep=sleep, max_bytes=max_bytes, deadline_s=deadline_s,
                )
                data = _decode(body)
            except (WsprLiveError, LiveFeedError, httpx.HTTPError) as exc:
                summary.error = _one_line(exc)
                break
            finally:
                summary.requests = counters.requests
                summary.retried = counters.retried
                summary.backoff_s = counters.backoff_s
            keep, cut = _cut_index(data, limit)
            if cut is not None and cut <= int(page_since.timestamp()):
                summary.error = _one_line(WsprLiveError(
                    f"the {_fmt_time(page_since)} slot alone holds at least {limit} rows"))
                break
            page_end = until if cut is None else datetime.fromtimestamp(cut, tz=_UTC)
            try:
                result, passed = _extract_rows(data[:keep])
                writes = merge_into_hour_files(result.spots, out_dir)
            except (OSError, ValueError, OverflowError, pl.exceptions.PolarsError) as exc:
                summary.error = _one_line(exc)
                break
            summary.rows_read += result.n_lines_read
            summary.malformed += result.n_lines_read - result.n_parsed
            summary.passed += passed
            for reason, n in result.rejection_counts.items():
                summary.rejection_counts[reason] = summary.rejection_counts.get(reason, 0) + n
            summary.add_writes(writes)
            for band in bands:
                prev = state["until"].get(band)
                if prev is None or page_end > prev:
                    state["until"][band] = page_end
            state["requests"] = budget.recent
            try:
                write_state(out_dir, state)
            except OSError as exc:
                summary.error = _one_line(exc)
                break
            summary.reached = page_end
            page_since = page_end
    finally:
        if owns_client:
            client.close()
    if summary.error is not None and counters.requests:
        # Keep the limiter's memory of this run's requests; the stored ends
        # stay where the last good page left them.
        state["requests"] = budget.recent
        try:
            write_state(out_dir, state)
        except OSError as exc:
            summary.error = f"{summary.error}; state not saved: {_one_line(exc)}"
    return summary


# --- command ---------------------------------------------------------------


def _summary_lines(summary: FetchSummary, out_label: str) -> list[str]:
    head = "fetched" if summary.ok else "stopped"
    if summary.rejection_counts:
        ordered = sorted(summary.rejection_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        rejected = ", ".join(f"{reason} {n:,}" for reason, n in ordered)
    else:
        rejected = "none"
    before = sum(w.rows_before for w in summary.writes.values())
    after = sum(w.rows_after for w in summary.writes.values())
    return [
        f"{head}: {out_label}",
        f"  window    {_fmt_time(summary.since)} to {_fmt_time(summary.until)}, "
        f"complete to {_fmt_time(summary.reached)}",
        f"  requests  {summary.requests} ({summary.retried} retried, {summary.backoff_s:.0f} s backoff; "
        f"at most {MAX_REQUESTS_PER_WINDOW} in any {RATE_WINDOW_S:.0f} s)",
        f"  rows      {summary.rows_read:,} read, {summary.malformed:,} malformed, "
        f"{summary.passed:,} passed hygiene",
        f"  rejected  {rejected}",
        f"  stored    {len(summary.writes)} hourly files, {before:,} -> {after:,} rows ({after - before:+,})",
    ]


def _build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog=PROG,
        description="Fetch recent WSPR spots from wspr.live into hourly spot files "
        "(wsprnet-YYYY-MM-DDTHH.parquet) for the live scorer. See docs/wspr-live.md.",
    )
    parser.add_argument("--out-dir", required=True,
                        help="the spot directory (the scorer's --spots-dir); created if missing")
    parser.add_argument("--bands", default=",".join(ALL_BANDS),
                        help=f"comma-separated band names (default: {','.join(ALL_BANDS)})")
    parser.add_argument("--max-lookback-hours", type=float, default=MAX_LOOKBACK / timedelta(hours=1),
                        help="how far back a band with no recent stored end starts, in hours "
                        "before now floored to the quarter hour (the scorer's issue time), "
                        f"above 0 up to {MAX_LOOKBACK_HOURS_LIMIT:g} (default: 24.5)")
    parser.add_argument("--now", type=_now_arg, default=None,
                        help="RFC 3339 time with a UTC offset, or 'now' (default: the system clock)")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    client: httpx.Client | None = None,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    bands = [b.strip() for b in args.bands.split(",") if b.strip()]
    unknown = [b for b in bands if b not in BAND_TO_WSPR_CODE]
    if not bands or unknown:
        parser.error(f"--bands: unknown band(s) {unknown}; known: {', '.join(ALL_BANDS)}")
    hours = args.max_lookback_hours
    if not 0 < hours <= MAX_LOOKBACK_HOURS_LIMIT:
        parser.error(f"--max-lookback-hours must be above 0 and at most {MAX_LOOKBACK_HOURS_LIMIT:g}: {hours}")
    max_lookback = timedelta(hours=hours)
    now = args.now if args.now is not None else datetime.fromtimestamp(clock(), tz=_UTC)
    out_label = args.out_dir
    out_dir = Path(args.out_dir)
    lock_path = out_dir / LOCK_NAME
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        lock = open(lock_path, "ab")  # held for the whole run below
    except OSError as exc:
        print(f"failed: {_one_line(exc)}", file=sys.stderr)
        return 1
    with lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"busy: another fetch holds {os.path.join(out_label, LOCK_NAME)}")
            return EX_BUSY
        try:
            summary = fetch_wspr_live(
                out_dir, bands, now,
                client=client, max_lookback=max_lookback, clock=clock, sleep=sleep,
            )
        except (WsprLiveError, OSError) as exc:
            print(f"failed: {_one_line(exc)}", file=sys.stderr)
            return 1
    for line in _summary_lines(summary, out_label):
        print(line)
    if not summary.ok:
        print(f"failed: {summary.error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
