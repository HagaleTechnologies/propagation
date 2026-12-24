"""Space-weather inputs in one hourly frame shape, from two sources.

Training reads NASA's OMNI2 hourly archive (spdf.gsfc.nasa.gov) via
`fetch_omni2_range` -- verified live for both 2014 and 2024 during M2
planning. Live serving (M4) reads NOAA SWPC's real-time JSON feeds via
`fetch_swpc_live` (a rolling window of hours-to-days, useless for historical
training), which returns the same columns, dtypes and hourly stamping; the
live rules are in docs/DECISIONS/0008-live-spaceweather-frame.md. The
feature computation in features/spaceweather.py is shared, only the raw
fetch differs per environment.

Definitive vs estimated: unlike propagation.eval.stratify's definitive-Kp
(eval-only per docs/SPEC-labeling.md sec 6), OMNI2's Kp here IS used as a
training feature. For historical months, OMNI2's values have been fixed for
years and reflect no future information relative to a model trained today;
the real train/serve consistency concern is that live serving's nowcast Kp
will be less precise than this historical reprocessed value -- documented
here, not solved by this module (M4's concern).

Stamps are period starts, not availability times: both sources stamp each
row at the start of its hour, repeat Kp over its 3-hour block and F10.7 over
its UTC day. Features use a value only from its period end plus 5 minutes
(docs/DECISIONS/0012-spaceweather-features-join-on-availability-time.md).
"""
from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import polars as pl

OMNI2_URL = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_{year}.dat"

_FILL = {
    "bz_gsm": 999.9, "solar_wind_speed": 9999.0, "kp": 99, "dst": 99999, "f107": 999.9,
}

# The one frame shape both sources produce (column order is part of it).
SPACEWEATHER_SCHEMA: dict[str, Any] = {
    "time": pl.Datetime("us", "UTC"),
    "kp": pl.Float64,
    "f107": pl.Float64,
    "bz_gsm": pl.Float64,
    "solar_wind_speed": pl.Float64,
    "dst": pl.Float64,
}


def _decode_omni2_kp(raw: int) -> float | None:
    """OMNI2 word 39: tens digit = whole Kp, units digit in {0,3,7} = "o"/"+"/"-"
    thirds (e.g. 33="3+"=3+1/3, 40="4o"=4.0, 57="5+"=5+2/3). Units digit 9 is
    the fill value (no data)."""
    if raw == _FILL["kp"]:
        return None
    tens, units = divmod(raw, 10)
    offset = {0: 0.0, 3: 1 / 3, 7: 2 / 3}.get(units)
    if offset is None:
        return None
    return tens + offset


def _parse_omni2(text: str, year: int) -> pl.DataFrame:
    rows = []
    for ln in text.splitlines():
        if not ln.strip():
            continue
        f = ln.split()
        day_of_year = int(f[1])
        hour = int(f[2])
        stamp = datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(
            days=day_of_year - 1, hours=hour,
        )
        kp_raw = int(f[38])
        f107 = float(f[50])
        bz_gsm = float(f[16])
        speed = float(f[24])
        dst = float(f[40])
        rows.append((
            stamp,
            _decode_omni2_kp(kp_raw),
            None if f107 == _FILL["f107"] else f107,
            None if bz_gsm == _FILL["bz_gsm"] else bz_gsm,
            None if speed == _FILL["solar_wind_speed"] else speed,
            None if dst == _FILL["dst"] else dst,
        ))
    return pl.DataFrame(rows, schema=SPACEWEATHER_SCHEMA, orient="row")


def fetch_omni2_year(year: int, cache_dir: Path) -> pl.DataFrame:
    cache = Path(cache_dir) / f"omni2_{year}.dat"
    if not cache.exists():
        resp = httpx.get(OMNI2_URL.format(year=year), timeout=60, follow_redirects=True)
        resp.raise_for_status()
        cache_dir_p = Path(cache_dir)
        cache_dir_p.mkdir(parents=True, exist_ok=True)
        cache.write_text(resp.text)
    return _parse_omni2(cache.read_text(), year)


def fetch_omni2_range(start_year: int, end_year: int, cache_dir: Path) -> pl.DataFrame:
    """Inclusive of both start_year and end_year."""
    frames = [fetch_omni2_year(y, cache_dir) for y in range(start_year, end_year + 1)]
    return pl.concat(frames)


# --- Live SWPC feeds (PRO-24; rules in docs/DECISIONS/0008-live-spaceweather-frame.md) ---

SWPC_BASE = "https://services.swpc.noaa.gov"
# Keyed by the frame column each feed fills, in SPACEWEATHER_SCHEMA order.
SWPC_FEEDS: dict[str, str] = {
    "kp": SWPC_BASE + "/products/noaa-planetary-k-index.json",
    "f107": SWPC_BASE + "/json/f107_cm_flux.json",
    "bz_gsm": SWPC_BASE + "/json/rtsw/rtsw_mag_1m.json",
    "solar_wind_speed": SWPC_BASE + "/json/rtsw/rtsw_wind_1m.json",
    "dst": SWPC_BASE + "/products/kyoto-dst.json",
}
LIVE_MAX_BYTES = 8 * 1024 * 1024  # decoded bytes; the wind file is about 3 MB
LIVE_DEADLINE_S = 30.0  # per feed, wall clock from before the request
MIN_MINUTES_PER_HOUR = 30

_HOUR = timedelta(hours=1)
_KP_BLOCK = timedelta(hours=3)
_F107_FREQUENCY_MHZ = 2800
_F107_READING_HOUR = 20  # SWPC's "Noon" reading, 20:00 UTC

# Valid when lo < v < hi (or <= for an inclusive bound). Bounds mirror OMNI2's
# _FILL sentinels; Dst uses Kyoto's own 9999 missing value.
_LIVE_BOUNDS: dict[str, tuple[float, float, bool]] = {
    # column: (lo, hi, inclusive)
    "kp": (0.0, 9.0, True),
    "f107": (0.0, 999.9, False),
    "bz_gsm": (-999.9, 999.9, False),
    "solar_wind_speed": (0.0, 9999.0, False),
    "dst": (-9999.0, 9999.0, False),
}


class LiveFeedError(Exception):
    """A live feed broke the response size cap or the per-feed deadline."""


@dataclass(frozen=True)
class FeedStatus:
    url: str
    ok: bool  # fetched and parsed without error (may still hold no values)
    newest: datetime | None  # UTC start of the newest source period in the frame
    error: str | None  # one line, set only when ok is False


@dataclass(frozen=True)
class LiveSpaceWeather:
    as_of: datetime  # UTC
    frame: pl.DataFrame  # SPACEWEATHER_SCHEMA, hourly, ascending
    feeds: dict[str, FeedStatus]  # keyed by frame column, schema order

    @property
    def missing(self) -> tuple[str, ...]:
        """Columns with no value in the frame (dead or empty feed), schema order."""
        return tuple(col for col, st in self.feeds.items() if st.newest is None)


def _to_utc(as_of: datetime) -> datetime:
    if as_of.tzinfo is None or as_of.utcoffset() is None:
        raise ValueError("as_of must be timezone-aware")
    return as_of.astimezone(timezone.utc)


def _floor_hour(t: datetime) -> datetime:
    return t.replace(minute=0, second=0, microsecond=0)


def _one_line(exc: BaseException) -> str:
    text = str(exc).strip()
    first = text.splitlines()[0] if text else ""
    return f"{type(exc).__name__}: {first}" if first else type(exc).__name__


def _rows(payload: Any) -> list[dict[str, Any]]:
    if not isinstance(payload, list):
        raise ValueError(f"expected a JSON list, got {type(payload).__name__}")
    for row in payload:
        if not isinstance(row, dict):
            raise ValueError(f"expected JSON objects, got {type(row).__name__}")
    return payload


def _field(row: Mapping[str, Any], key: str) -> Any:
    if key not in row:
        raise ValueError(f"row missing {key!r}")
    return row[key]


def _time_tag(row: Mapping[str, Any]) -> datetime:
    raw = _field(row, "time_tag")
    if not isinstance(raw, str):
        raise ValueError(f"time_tag is not a string: {raw!r}")
    t = datetime.fromisoformat(raw)
    if t.tzinfo is None:
        return t.replace(tzinfo=timezone.utc)
    return t.astimezone(timezone.utc)


def _live_value(v: Any, column: str) -> float | None:
    """A finite number inside the column's bounds, else None. Strings and
    bools are never coerced."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        v = float(v)
    except OverflowError:  # a JSON integer too large for a float
        return None
    if not math.isfinite(v):
        return None
    lo, hi, inclusive = _LIVE_BOUNDS[column]
    ok = lo <= v <= hi if inclusive else lo < v < hi
    return v if ok else None


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _snap_kp(kp: float) -> float | None:
    """Snap to thirds in _decode_omni2_kp's own form so a live 0.67 equals
    OMNI2's decoded 7 exactly."""
    whole, rem = divmod(round(kp * 3), 3)
    v = whole + (0.0, 1 / 3, 2 / 3)[rem]
    return v if 0.0 <= v <= 9.0 else None


def _parse_swpc_kp(
    rows: Any, as_of: datetime,
) -> tuple[dict[datetime, float], datetime | None]:
    """3-hour Kp blocks finished by as_of; each block stamps its 3 hours."""
    blocks: dict[datetime, list[float]] = {}
    for row in _rows(rows):
        start = _time_tag(row)
        raw = _field(row, "Kp")
        if start.hour % 3 or start.minute or start.second or start.microsecond:
            raise ValueError(f"Kp time_tag off a 3-hour boundary: {start.isoformat()}")
        if start + _KP_BLOCK > as_of:
            continue
        v = _live_value(raw, "kp")
        if v is not None:
            blocks.setdefault(start, []).append(v)
    series: dict[datetime, float] = {}
    newest: datetime | None = None
    for start, vals in blocks.items():
        kp = _snap_kp(_mean(vals))
        if kp is None:
            continue
        for h in range(3):
            series[start + h * _HOUR] = kp
        newest = start if newest is None else max(newest, start)
    return series, newest


def _parse_swpc_f107(
    rows: Any, as_of: datetime, grid_end: datetime,
) -> tuple[dict[datetime, float], datetime | None]:
    """The 20:00 UTC 2800 MHz reading of day D fills all 24 hours of D. On the
    grid's last UTC day, a missing reading carries D-1's value; nothing else
    is carried."""
    days: dict[datetime, list[float]] = {}
    for row in _rows(rows):
        t = _time_tag(row)
        raw = _field(row, "flux")
        freq = row.get("frequency")
        if freq is not None and freq != _F107_FREQUENCY_MHZ:
            continue
        if (t.hour, t.minute, t.second, t.microsecond) != (_F107_READING_HOUR, 0, 0, 0):
            continue
        if t > as_of:
            continue
        v = _live_value(raw, "f107")
        if v is not None:
            days.setdefault(_floor_hour(t).replace(hour=0), []).append(v)
    day_values = {day: _mean(vals) for day, vals in days.items()}
    # day -> the reading time whose value fills it
    day_source = {day: day + timedelta(hours=_F107_READING_HOUR) for day in day_values}
    last_day = grid_end.replace(hour=0)
    prev_day = last_day - timedelta(days=1)
    if last_day not in day_values and prev_day in day_values:
        day_values[last_day] = day_values[prev_day]
        day_source[last_day] = day_source[prev_day]
    series: dict[datetime, float] = {}
    newest: datetime | None = None
    for day, v in day_values.items():
        if day > grid_end:
            continue
        for h in range(24):
            series[day + h * _HOUR] = v
        src = day_source[day]
        newest = src if newest is None else max(newest, src)
    return series, newest


def _rtsw_hourly_mean(
    rows: Any, field: str, column: str, as_of: datetime,
) -> tuple[dict[datetime, float], datetime | None]:
    """Hourly mean of the active spacecraft's one-minute values. Readings in
    one minute are averaged first; an hour needs MIN_MINUTES_PER_HOUR
    distinct minutes and must be finished by as_of."""
    minutes: dict[datetime, list[float]] = {}
    for row in _rows(rows):
        t = _time_tag(row)
        raw = _field(row, field)
        active = _field(row, "active")
        if active is not True:
            continue
        if _floor_hour(t) + _HOUR > as_of:
            continue
        v = _live_value(raw, column)
        if v is not None:
            minutes.setdefault(t.replace(second=0, microsecond=0), []).append(v)
    hours: dict[datetime, list[float]] = {}
    for minute, vals in minutes.items():
        hours.setdefault(_floor_hour(minute), []).append(_mean(vals))
    series = {
        hour: _mean(vals) for hour, vals in hours.items() if len(vals) >= MIN_MINUTES_PER_HOUR
    }
    return series, max(series) if series else None


def _parse_swpc_dst(
    rows: Any, as_of: datetime,
) -> tuple[dict[datetime, float], datetime | None]:
    """Hourly Kyoto Dst, each hour used once it is finished by as_of."""
    hours: dict[datetime, list[float]] = {}
    for row in _rows(rows):
        t = _time_tag(row)
        raw = _field(row, "dst")
        if t.minute or t.second or t.microsecond:
            raise ValueError(f"Dst time_tag off the hour: {t.isoformat()}")
        if t + _HOUR > as_of:
            continue
        v = _live_value(raw, "dst")
        if v is not None:
            hours.setdefault(t, []).append(v)
    series = {t: _mean(vals) for t, vals in hours.items()}
    return series, max(series) if series else None


def build_live_frame(
    payloads: Mapping[str, Any],
    as_of: datetime,
    errors: Mapping[str, str] | None = None,
) -> LiveSpaceWeather:
    """Pure assembly of `fetch_swpc_live`'s result from decoded feed payloads
    keyed by frame column (see SWPC_FEEDS). Same rules as `fetch_swpc_live`:
    finished periods only, active spacecraft only, sentinels null, frame on
    an hourly grid ending at the hour before `as_of`'s hour. A column in
    `errors` or absent from `payloads`, or whose payload does not parse, is
    all null and its status has ok=False."""
    as_of = _to_utc(as_of)
    grid_end = _floor_hour(as_of) - _HOUR
    errors = errors or {}
    parsers: dict[str, Callable[[Any], tuple[dict[datetime, float], datetime | None]]] = {
        "kp": lambda rows: _parse_swpc_kp(rows, as_of),
        "f107": lambda rows: _parse_swpc_f107(rows, as_of, grid_end),
        "bz_gsm": lambda rows: _rtsw_hourly_mean(rows, "bz_gsm", "bz_gsm", as_of),
        "solar_wind_speed": lambda rows: _rtsw_hourly_mean(
            rows, "proton_speed", "solar_wind_speed", as_of,
        ),
        "dst": lambda rows: _parse_swpc_dst(rows, as_of),
    }
    columns: dict[str, dict[datetime, float]] = {}
    feeds: dict[str, FeedStatus] = {}
    for col, url in SWPC_FEEDS.items():
        series: dict[datetime, float] = {}
        newest: datetime | None = None
        error: str | None = None
        if col in errors:
            error = errors[col]
        elif col not in payloads:
            error = "no payload"
        else:
            try:
                series, newest = parsers[col](payloads[col])
            except (ValueError, KeyError, TypeError, ArithmeticError) as exc:
                error = _one_line(exc)
                series, newest = {}, None
        series = {t: v for t, v in series.items() if t <= grid_end}
        if not series:
            newest = None
        columns[col] = series
        feeds[col] = FeedStatus(url=url, ok=error is None, newest=newest, error=error)

    stamps = [t for series in columns.values() for t in series]
    rows: list[tuple[Any, ...]] = []
    if stamps:
        t = min(stamps)
        while t <= grid_end:
            rows.append((t, *(columns[col].get(t) for col in SWPC_FEEDS)))
            t += _HOUR
    frame = pl.DataFrame(rows, schema=SPACEWEATHER_SCHEMA, orient="row")
    return LiveSpaceWeather(as_of=as_of, frame=frame, feeds=feeds)


def _read_capped(
    chunks: Iterable[bytes],
    *,
    max_bytes: int,
    deadline_at: float,
    clock: Callable[[], float] = time.monotonic,
) -> bytes:
    """Join response chunks, failing once the decoded size passes max_bytes
    or the clock passes deadline_at (checked after each chunk)."""
    parts: list[bytes] = []
    total = 0
    for chunk in chunks:
        total += len(chunk)
        if total > max_bytes:
            raise LiveFeedError(f"response exceeds max_bytes={max_bytes}")
        if clock() > deadline_at:
            raise LiveFeedError(f"deadline exceeded after {total} bytes")
        parts.append(chunk)
    return b"".join(parts)


def fetch_swpc_live(
    as_of: datetime,
    *,
    client: httpx.Client | None = None,
    max_bytes: int = LIVE_MAX_BYTES,
    deadline_s: float = LIVE_DEADLINE_S,
) -> LiveSpaceWeather:
    """Live space weather as of `as_of` (timezone-aware), in the OMNI2 frame's
    columns, dtypes and stamping, plus a status per feed.

    Reads five public NOAA SWPC feeds (SWPC_FEEDS): planetary Kp (3-hour
    blocks, about 7 days), F10.7 (the 20:00 UTC 2800 MHz reading, about 40
    days), real-time solar wind Bz GSM and proton speed (one-minute RTSW
    files, active spacecraft only, about 24 hours) and Kyoto Dst (hourly).

    Returns a LiveSpaceWeather: `frame` is an hourly grid stamped at the start
    of each hour, Kp repeated for its block's three hours and F10.7 for its
    day's 24 hours, exactly as OMNI2; `feeds` maps each column to a
    FeedStatus (ok, newest source period, one-line error); `missing` names
    the columns with no value. A dead feed leaves its column null and never
    stops the others.

    Live Kp and Dst are provisional: live Kp is SWPC's estimate and Kyoto
    revises Dst after each hour; the OMNI2 archive later holds definitive
    values, which can differ. Train/serve differences that follow are in
    ADR 0008.

    Finished periods only: an hour (or Kp block) is used once it has ended
    by `as_of`, so the newest row is the hour before `as_of`'s hour, 1 to 2
    hours behind `as_of`. Since ADR 0012
    (docs/DECISIONS/0012-spaceweather-features-join-on-availability-time.md)
    `add_spaceweather_features` reads the newest finished period directly,
    so these rows feed its "now" features without a bridge.

    One request per feed, sequential, with connect/read timeouts, a decoded
    size cap of `max_bytes` and a `deadline_s` wall-clock limit. No retries
    (the next serving cycle retries) and no cache (SWPC sends max-age=60).
    """
    as_of = _to_utc(as_of)
    owns_client = client is None
    if client is None:
        client = httpx.Client(timeout=httpx.Timeout(10.0, connect=5.0))
    payloads: dict[str, Any] = {}
    errors: dict[str, str] = {}
    try:
        for col, url in SWPC_FEEDS.items():
            deadline_at = time.monotonic() + deadline_s
            try:
                with client.stream("GET", url, follow_redirects=True) as resp:
                    resp.raise_for_status()
                    body = _read_capped(
                        resp.iter_bytes(), max_bytes=max_bytes, deadline_at=deadline_at,
                    )
                payloads[col] = json.loads(body)
            except (httpx.HTTPError, LiveFeedError, ValueError, RecursionError) as exc:
                errors[col] = _one_line(exc)
    finally:
        if owns_client:
            client.close()
    return build_live_frame(payloads, as_of, errors)


def _main() -> None:
    """Smoke check against the live service:
    `python -m propagation.data.spaceweather` prints each feed's status."""
    result = fetch_swpc_live(datetime.now(timezone.utc))
    print(f"as_of {result.as_of.isoformat()}: {len(result.frame)} hourly rows")
    for col, st in result.feeds.items():
        state = "ok" if st.ok else f"failed ({st.error})"
        newest = st.newest.isoformat() if st.newest else "none"
        print(f"{col}: {state}, newest {newest}")
    if result.missing:
        print("missing: " + ", ".join(result.missing))


if __name__ == "__main__":
    _main()
