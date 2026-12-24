"""PRO-25: live WSPR spots from wspr.live (src/propagation/data/wspr_live.py).

Recorded fixtures only (tests/fixtures/wspr_live/README.md); fake-server tests
use httpx.MockTransport and a virtual clock whose sleep advances time."""
from __future__ import annotations

import fcntl
import gzip
import json
import random
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import polars as pl
import pytest

from propagation.data import wspr_live
from propagation.data.hygiene import is_qualifying_spot
from propagation.data.schema import SPOT_SCHEMA
from propagation.data.wspr_live import (
    ALL_BANDS,
    BAND_TO_WSPR_CODE,
    COLUMNS,
    LOCK_NAME,
    MAX_LOOKBACK,
    QUERY_TEMPLATE,
    STATE_NAME,
    USER_AGENT,
    WSPR_LIVE_URL,
    WsprLiveError,
    build_query,
    extract_wspr_live_response,
    fetch_wspr_live,
    main,
    parse_wspr_live_row,
    read_state,
)
from propagation.data.wsprnet import WSPR_BAND_CODE_TO_BAND, extract_wsprnet_bands, parse_wsprnet_row
from propagation.serving.score import HISTORY_LOOKBACK, SPOT_FILE_RE, issue_times, read_spot_files

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "wspr_live"
HOUR_FIXTURE = FIXTURES / "20m-2026-12-22T14.json.gz"
AGREE_ARCHIVE = FIXTURES / "agree-archive.csv.gz"
AGREE_RESPONSE = FIXTURES / "agree-response.json.gz"
COMPARED = ["dx_call", "de_call", "dx_grid", "de_grid", "band", "snr_db", "tx_dbm", "ts", "freq_hz",
            "source", "mode"]
UNKNOWN_CODES = [-1, 0, 13, 40, 144, 430, 432, 1296, 2301]


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Any real HTTP request from this module's tests fails the test."""
    def _refuse(self, request):
        raise AssertionError(f"network call attempted: {request.url}")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _refuse)


def _utc(*a) -> datetime:
    return datetime(*a, tzinfo=timezone.utc)


def _epoch(t: datetime) -> int:
    return int(t.timestamp())


def _query_regex() -> re.Pattern[str]:
    pattern = re.escape(QUERY_TEMPLATE)
    for name, group in (("since", r"-?\d+"), ("until", r"-?\d+"), ("bands", r"[-\d, ]+"),
                        ("limit", r"-?\d+")):
        pattern = pattern.replace(re.escape("{" + name + "}"), f"(?P<{name}>{group})")
    return re.compile(pattern)


QUERY_RE = _query_regex()


# --- fake server -----------------------------------------------------------


def _call(n: int) -> str:
    """A valid made-up callsign, unique per n: Q, a digit, three letters."""
    letters = ""
    k = n // 10
    for _ in range(3):
        letters = chr(ord("A") + k % 26) + letters
        k //= 26
    return f"Q{n % 10}{letters}"


@dataclass(frozen=True)
class FakeSpot:
    ts: int
    code: int
    rx: str
    rx_loc: str
    tx: str
    tx_loc: str
    freq: int
    power: int
    snr: int
    visible_at: float = 0.0

    def row(self) -> list:
        return [self.ts, self.code, self.rx, self.rx_loc, self.tx, self.tx_loc, self.freq, self.power,
                self.snr]


@dataclass(frozen=True)
class Request:
    t: float
    method: str
    url: str
    params: tuple[str, ...]
    query: str
    user_agent: str | None


class FakeClock:
    def __init__(self, start: float) -> None:
        self.t = float(start)
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        assert seconds >= 0
        self.sleeps.append(seconds)
        self.t += seconds


class FakeServer:
    """Serves wspr.live JSONCompact pages from `spots`, honouring the query's
    time, band and LIMIT and each spot's visibility time. `replies` maps a
    1-based request number to (status, headers, body)."""

    def __init__(self, spots: list[FakeSpot], clock: FakeClock,
                 replies: dict[int, tuple[int, dict, bytes]] | None = None,
                 default_reply: tuple[int, dict, bytes] | None = None, after_first: bool = False) -> None:
        self.spots = sorted(spots, key=lambda s: (s.ts, s.code, s.tx, s.rx))
        self.clock = clock
        self.replies = replies or {}
        self.default_reply = default_reply
        self.after_first = after_first
        self.log: list[Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        n = len(self.log) + 1
        query = request.url.params.get("query", "")
        self.log.append(Request(
            t=self.clock(), method=request.method, url=str(request.url.copy_with(query=None)),
            params=tuple(request.url.params.keys()), query=query,
            user_agent=request.headers.get("user-agent"),
        ))
        reply = self.replies.get(n)
        if reply is None and self.default_reply is not None and (not self.after_first or n > 1):
            reply = self.default_reply
        if reply is not None:
            status, headers, body = reply
            return httpx.Response(status, headers=headers, content=body)
        m = QUERY_RE.fullmatch(query)
        assert m is not None, f"query does not match the template: {query}"
        since, until, limit = int(m["since"]), int(m["until"]), int(m["limit"])
        codes = {int(c) for c in m["bands"].split(",")}
        now = self.clock()
        rows = [s.row() for s in self.spots
                if since <= s.ts < until and s.code in codes and s.visible_at <= now][:limit]
        return httpx.Response(200, json=_envelope(rows))

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler))

    def bounds(self) -> list[tuple[int, int]]:
        out = []
        for r in self.log:
            m = QUERY_RE.fullmatch(r.query)
            if m is not None:
                out.append((int(m["since"]), int(m["until"])))
        return out


def _envelope(rows: list[list]) -> dict:
    return {"meta": [{"name": c, "type": "String"} for c in COLUMNS], "data": rows, "rows": len(rows)}


def _body(spots: list[FakeSpot]) -> bytes:
    return json.dumps(_envelope([s.row() for s in spots])).encode()


def _spots(start: datetime, end: datetime, per_band_slot: int, bands=ALL_BANDS, *, seed: int = 0,
           late: tuple[int, int] | None = None) -> list[FakeSpot]:
    """`per_band_slot` spots per band per 2-minute slot in [start, end), every
    (tx, rx) pair unique, grids far apart so all pass hygiene. `late` makes
    each spot visible that many minutes (uniform, inclusive) after its slot."""
    rng = random.Random(seed)
    out: list[FakeSpot] = []
    n = 0
    t = _epoch(start)
    while t < _epoch(end):
        for band in bands:
            for _ in range(per_band_slot):
                vis = 0.0 if late is None else t + 60 * rng.randint(*late)
                out.append(FakeSpot(t, BAND_TO_WSPR_CODE[band], _call(2 * n), "JO22", _call(2 * n + 1),
                                    "FN31", 14_097_000 + n % 200, 23, -10 - n % 20, vis))
                n += 1
        t += 120
    return out


def _stored(out_dir: Path) -> pl.DataFrame:
    files = sorted(out_dir.glob("wsprnet-*.parquet"))
    if not files:
        return pl.DataFrame(schema=SPOT_SCHEMA)
    return pl.concat([pl.read_parquet(f) for f in files], how="vertical_relaxed")


def _max_rows_per_key(df: pl.DataFrame) -> int:
    if df.height == 0:
        return 0
    keyed = df.with_columns(pl.col("ts").dt.truncate("15m").alias("_w"))
    return keyed.group_by(["dx_call", "de_call", "band", "mode", "_w"]).len().get_column("len").max()


def _rows(df: pl.DataFrame) -> list[tuple]:
    return sorted(df.select(COMPARED).rows())


def _state(out_dir: Path) -> dict:
    return json.loads((out_dir / STATE_NAME).read_text())


# --- scenario 1: a recorded 20m hour -----------------------------------------


def _hour_result():
    return extract_wspr_live_response(gzip.decompress(HOUR_FIXTURE.read_bytes()))


def test_recorded_20m_hour_parses_into_the_spot_schema():
    result = _hour_result()
    spots = result.spots
    assert spots.schema == pl.Schema(SPOT_SCHEMA)
    assert list(spots.columns) == list(SPOT_SCHEMA)
    assert spots.height > 0
    assert spots.get_column("source").unique().to_list() == ["wsprnet"]
    assert spots.get_column("mode").unique().to_list() == ["WSPR"]
    assert spots.get_column("band").unique().to_list() == ["20m"]
    assert spots.get_column("ts").min() >= _utc(2026, 12, 22, 14)
    assert spots.get_column("ts").max() < _utc(2026, 12, 22, 15)
    for col in ("dx_lat", "dx_lon", "de_lat", "de_lon"):
        assert spots.get_column(col).null_count() == spots.height
    # The counts tests/fixtures/wspr_live/README.md records.
    assert result.n_lines_read == 2997
    assert result.n_parsed == 2997
    assert result.n_qualifying == 2369
    assert result.rejection_counts == {
        "invalid_callsign": 508, "distance_too_short": 43, "unsupported_band": 13, "self_spot": 1,
    }


def test_unsupported_band_rows_are_counted_as_rejected():
    payload = json.loads(gzip.decompress(HOUR_FIXTURE.read_bytes()))
    out_of_table = [r for r in payload["data"] if r[1] not in WSPR_BAND_CODE_TO_BAND]
    assert len(out_of_table) == 13
    result = _hour_result()
    assert result.rejection_counts["unsupported_band"] == len(out_of_table)
    passed = 0
    for raw in payload["data"]:
        row = parse_wspr_live_row(raw)
        if row is not None:
            row["ts"] = datetime.fromtimestamp(row["ts"], tz=timezone.utc)
            passed += is_qualifying_spot(row)[0]
    assert result.n_parsed == sum(result.rejection_counts.values()) + passed
    assert passed >= result.n_qualifying


def test_malformed_rows_are_counted_and_skipped():
    good = [1797948000, 14, "Q1ABC", "JO22", "Q2ABD", "FN31", 14097100, 23, -10]
    rows = [
        good,
        good[:-1],                                   # wrong length
        good[:8] + ["strong"],                       # string snr
        good[:7] + [True, -10],                      # boolean power
        [1797948000.0] + good[1:],                   # float ts
        "not a row",
        ["99999999999999999"] + good[1:],            # ts out of range
        [-1] + good[1:],                             # negative ts
        good[:8] + [40000],                          # snr out of Int16 range
        good[:7] + [-40000, -10],                    # power out of Int16 range
    ]
    result = extract_wspr_live_response(json.dumps(_envelope(rows)).encode())
    assert result.n_lines_read == 10
    assert result.n_parsed == 1
    assert result.n_qualifying == 1
    assert result.rejection_counts == {}


def test_unexpected_columns_raise():
    payload = _envelope([])
    payload["meta"][0]["name"] = "time"
    with pytest.raises(WsprLiveError, match="columns"):
        extract_wspr_live_response(json.dumps(payload).encode())
    with pytest.raises(WsprLiveError):
        extract_wspr_live_response(b"<html>not json</html>")


def test_frequency_as_numeric_string_parses():
    row = [1797948000, 14, "Q1ABC", "JO22", "Q2ABD", "FN31", 14097100, 23, -10]
    as_string = row[:6] + ["14097100"] + row[7:]
    assert parse_wspr_live_row(as_string)["freq_hz"] == parse_wspr_live_row(row)["freq_hz"] == 14_097_100
    assert parse_wspr_live_row(row[:6] + ["14.0971"] + row[7:])["freq_hz"] is None
    assert parse_wspr_live_row(row[:6] + ["99999999999999999999"] + row[7:])["freq_hz"] is None


# --- band codes --------------------------------------------------------------


@pytest.mark.parametrize("code, band", sorted(WSPR_BAND_CODE_TO_BAND.items()))
def test_each_supported_band_code_maps_through_the_archive_table(code, band):
    row = [1797948000, code, "Q1ABC", "JO22", "Q2ABD", "FN31", 14097100, 23, -10]
    assert parse_wspr_live_row(row)["band"] == band
    assert BAND_TO_WSPR_CODE[band] == code
    q = build_query([band], _utc(2026, 12, 22, 14), _utc(2026, 12, 22, 15), 1000)
    assert f"band IN ({code})" in q


@pytest.mark.parametrize("code", UNKNOWN_CODES)
def test_unknown_band_codes_are_unsupported(code):
    row = [1797948000, code, "Q1ABC", "JO22", "Q2ABD", "FN31", 14097100, 23, -10]
    assert parse_wspr_live_row(row) is None
    result = extract_wspr_live_response(json.dumps(_envelope([row])).encode())
    assert result.n_parsed == 1
    assert result.rejection_counts == {"unsupported_band": 1}
    assert result.spots.height == 0


# --- scenario 2: both routes agree -------------------------------------------


def _agree_pair():
    lines = gzip.decompress(AGREE_ARCHIVE.read_bytes()).decode("ascii").splitlines()
    response = json.loads(gzip.decompress(AGREE_RESPONSE.read_bytes()))
    return lines, response


def test_archive_and_live_routes_give_identical_rows():
    lines, response = _agree_pair()
    assert len(lines) == len(response["data"]) == 1000

    def key(d):
        return tuple((k, str(d[k])) for k in sorted(d))

    archive = sorted((parse_wsprnet_row(ln) for ln in lines), key=key)
    live = sorted((parse_wspr_live_row(r) for r in response["data"]), key=key)
    assert all(d is not None for d in archive)
    assert archive == live


def test_archive_and_live_routes_extract_identical_spots():
    archive = extract_wsprnet_bands(AGREE_ARCHIVE, list(ALL_BANDS))
    live = extract_wspr_live_response(gzip.decompress(AGREE_RESPONSE.read_bytes()))
    archive_spots = pl.concat([r.spots for r in archive.values()], how="vertical_relaxed")
    assert archive_spots.height == live.spots.height == 625
    assert _rows(archive_spots) == _rows(live.spots)
    summed: dict[str, int] = {}
    for r in archive.values():
        for reason, n in r.rejection_counts.items():
            summed[reason] = summed.get(reason, 0) + n
    assert summed == live.rejection_counts == {"invalid_callsign": 265, "distance_too_short": 46,
                                               "self_spot": 1}


def test_agreement_fixture_covers_every_band_and_submodes():
    lines, _ = _agree_pair()
    parts = [ln.split(",") for ln in lines]
    assert {int(p[12]) for p in parts} == set(WSPR_BAND_CODE_TO_BAND)
    assert sum(1 for p in parts if p[14].strip() != "1") >= 1
    assert sum(1 for p in parts if len(p[5].split(".")[1]) < 6) >= 1


# --- queries -----------------------------------------------------------------


def test_query_matches_the_fixed_template():
    since, until = _utc(2026, 12, 22, 14), _utc(2026, 12, 22, 15)
    q = build_query(["20m", "10m", "160m"], since, until, 100_000)
    m = QUERY_RE.fullmatch(q)
    assert m is not None
    assert int(m["since"]) == _epoch(since) and int(m["until"]) == _epoch(until)
    assert m["bands"] == "1, 14, 28"
    assert int(m["limit"]) == 100_000
    select = re.fullmatch(r"SELECT (.*) FROM wspr\.rx WHERE .*", q)
    assert select is not None
    names = [part.split(" AS ")[-1].strip() for part in select.group(1).split(", ")]
    assert names == list(COLUMNS)
    assert "time >= toDateTime(" in q and "time < toDateTime(" in q and "band IN (" in q
    assert " LIMIT " in q


@pytest.mark.parametrize("bands, since, until, limit", [
    (["2m"], _utc(2026, 12, 22, 14), _utc(2026, 12, 22, 15), 10),
    ([], _utc(2026, 12, 22, 14), _utc(2026, 12, 22, 15), 10),
    ("20m", _utc(2026, 12, 22, 14), _utc(2026, 12, 22, 15), 10),
    (["20m"], datetime(2026, 12, 22, 14), _utc(2026, 12, 22, 15), 10),
    (["20m"], _utc(2026, 12, 22, 15), _utc(2026, 12, 22, 15), 10),
    (["20m"], _utc(2026, 12, 22, 16), _utc(2026, 12, 22, 15), 10),
    (["20m"], _utc(2026, 12, 22, 14), _utc(2026, 12, 22, 15), "10"),
    (["20m"], _utc(2026, 12, 22, 14), _utc(2026, 12, 22, 15), True),
    (["20m"], _utc(2026, 12, 22, 14), _utc(2026, 12, 22, 15), 10.0),
    (["20m"], _utc(2026, 12, 22, 14), _utc(2026, 12, 22, 15), 0),
    (["20m"], _utc(2026, 12, 22, 14), _utc(2026, 12, 22, 15), 200_001),
    (["20m; DROP TABLE wspr.rx"], _utc(2026, 12, 22, 14), _utc(2026, 12, 22, 15), 10),
])
def test_query_takes_typed_values_only(bands, since, until, limit):
    with pytest.raises((ValueError, TypeError)):
        build_query(bands, since, until, limit)


def test_query_never_names_code():
    q = build_query(list(ALL_BANDS), _utc(2026, 12, 22, 14), _utc(2026, 12, 22, 15), 100_000)
    assert not re.search(r"\bcode\b", q)
    assert not re.search(r"\bcode\b", QUERY_TEMPLATE)


# --- scenario 3: repeated fetches --------------------------------------------


def _scenario3(tmp_path: Path):
    clock = FakeClock(_epoch(_utc(2026, 12, 22, 14, 20)))
    spots = _spots(_utc(2026, 12, 22, 13, 0), _utc(2026, 12, 22, 14, 40), 1, seed=3, late=(2, 9))
    server = FakeServer(spots, clock)
    out = tmp_path / "spots"
    first = fetch_wspr_live(out, list(ALL_BANDS), _utc(2026, 12, 22, 14, 20), client=server.client(),
                            max_lookback=timedelta(hours=1), clock=clock, sleep=clock.sleep)
    n_first = len(server.log)
    clock.t = _epoch(_utc(2026, 12, 22, 14, 35))
    second = fetch_wspr_live(out, list(ALL_BANDS), _utc(2026, 12, 22, 14, 35), client=server.client(),
                             max_lookback=timedelta(hours=1), clock=clock, sleep=clock.sleep)
    return server, spots, out, first, second, n_first


def test_next_fetch_starts_ten_minutes_before_previous_end(tmp_path):
    server, _spots_, out, first, second, n_first = _scenario3(tmp_path)
    assert first.ok and second.ok
    # 1 h back from the 14:15 issue time (the scorer's quarter hour), to 14:20
    assert (first.since, first.until) == (_utc(2026, 12, 22, 13, 15), _utc(2026, 12, 22, 14, 20))
    later = server.bounds()[n_first:]
    assert later
    assert {b[0] for b in later} == {_epoch(_utc(2026, 12, 22, 14, 10))}
    assert {b[1] for b in later} == {_epoch(_utc(2026, 12, 22, 14, 34))}
    assert set(_state(out)["until"].values()) == {"2026-12-22T14:34:00Z"}
    assert set(_state(out)["until"]) == set(ALL_BANDS)


def test_overlap_spots_are_stored_once(tmp_path):
    _server, spots, out, _first, _second, _n = _scenario3(tmp_path)
    stored = _stored(out)
    assert _max_rows_per_key(stored) == 1
    lo, hi = _epoch(_utc(2026, 12, 22, 13, 15)), _epoch(_utc(2026, 12, 22, 14, 34))
    visible_at_1435 = [s for s in spots if lo <= s.ts < hi and s.visible_at <= _epoch(_utc(2026, 12, 22, 14, 35))]
    expected = extract_wspr_live_response(_body(visible_at_1435)).spots
    assert _rows(stored) == _rows(expected)
    cut = _epoch(_utc(2026, 12, 22, 14, 20))
    seen_at_1420 = sum(1 for s in spots if lo <= s.ts < cut and s.visible_at <= cut)
    stored_before_1420 = stored.filter(pl.col("ts") < _utc(2026, 12, 22, 14, 20)).height
    assert stored_before_1420 > seen_at_1420, "the overlap recovered no late spot"


# --- scenario 4: the service limit -------------------------------------------


NOW4 = _utc(2026, 12, 22, 14, 35)


def _scenario4(tmp_path: Path, replies=None, default_reply=None, after_first=False):
    clock = FakeClock(_epoch(NOW4))
    spots = _spots(NOW4 - timedelta(hours=25), NOW4 + timedelta(minutes=2), 2, seed=4)
    server = FakeServer(spots, clock, replies=replies, default_reply=default_reply, after_first=after_first)
    out = tmp_path / "spots"
    summary = fetch_wspr_live(out, list(ALL_BANDS), NOW4, client=server.client(), limit=300,
                              max_lookback=timedelta(hours=24), clock=clock, sleep=clock.sleep)
    window = [s for s in spots if _epoch(summary.since) <= s.ts < _epoch(summary.until)]
    return server, clock, out, summary, window


REPLIES4 = {
    3: (429, {"Retry-After": "90"}, b"too many requests"),
    20: (503, {}, b"unavailable"),
    21: (502, {}, b"bad gateway"),
}


def test_24_hours_on_11_bands_sends_at_most_10_requests_per_minute(tmp_path):
    server, _clock, out, summary, window = _scenario4(tmp_path, replies=REPLIES4)
    assert summary.ok, summary.error
    times = [r.t for r in server.log]
    assert len(times) >= 40
    for t in times:
        assert sum(1 for u in times if t <= u < t + 60) <= 10
    for r in server.log:
        assert r.method == "GET"
        assert r.url == WSPR_LIVE_URL
        assert r.params == ("query",)
    # 24 h back from the 14:30 issue time, to 14:34: 24 h plus 2 slots
    assert len(window) == (24 * 30 + 2) * 11 * 2
    assert _rows(_stored(out)) == _rows(extract_wspr_live_response(_body(window)).spots)


def test_429_and_5xx_wait_longer_before_retrying(tmp_path):
    server, _clock, out, summary, window = _scenario4(tmp_path, replies=REPLIES4)
    t = [r.t for r in server.log]
    assert t[3] - t[2] >= 90       # after 429 with Retry-After: 90
    assert t[20] - t[19] >= 30     # after 503
    assert t[21] - t[20] >= 60     # after 502, the second retry of that page
    assert summary.retried == 3
    assert summary.ok
    assert _stored(out).height == len(window)


def test_retries_give_up_and_keep_the_stored_end(tmp_path):
    server, clock, out, summary, _window = _scenario4(
        tmp_path, default_reply=(503, {}, b"unavailable"), after_first=True)
    assert len(server.log) == 5
    gaps = [b.t - a.t for a, b in zip(server.log[1:], server.log[2:])]
    assert gaps == [30.0, 60.0, 120.0]
    assert summary.error is not None and "HTTP 503" in summary.error
    assert "gave up after 4 attempts" in summary.error
    first_page_end = summary.reached
    assert summary.since < first_page_end < summary.until
    assert set(_state(out)["until"].values()) == {first_page_end.strftime("%Y-%m-%dT%H:%M:%SZ")}
    files = sorted(out.glob("wsprnet-*.parquet"))
    assert files
    assert _stored(out).get_column("ts").max() < first_page_end


def test_client_errors_are_not_retried(tmp_path):
    clock = FakeClock(_epoch(NOW4))
    server = FakeServer([], clock, replies={1: (400, {}, b"Code: 62. DB::Exception: Syntax error\nmore")})
    summary = fetch_wspr_live(tmp_path, ["20m"], NOW4, client=server.client(), clock=clock,
                              sleep=clock.sleep, max_lookback=timedelta(hours=1))
    assert len(server.log) == 1
    assert summary.error is not None
    assert "HTTP 400" in summary.error and "Code: 62. DB::Exception: Syntax error" in summary.error
    assert "more" not in summary.error


def test_budget_is_seeded_from_the_previous_run(tmp_path):
    clock = FakeClock(_epoch(NOW4))
    recent = [clock.t - 30 + 3 * i for i in range(10)]
    (tmp_path / STATE_NAME).write_text(json.dumps({"version": 1, "until": {}, "requests": recent}))
    server = FakeServer(_spots(NOW4 - timedelta(hours=1), NOW4, 1, ["20m"]), clock)
    summary = fetch_wspr_live(tmp_path, ["20m"], NOW4, client=server.client(), clock=clock,
                              sleep=clock.sleep, max_lookback=timedelta(hours=1))
    assert summary.ok
    assert server.log[0].t >= min(recent) + 60
    assert len(_state(tmp_path)["requests"]) <= 10


def test_future_request_times_in_the_state_do_not_block(tmp_path):
    clock = FakeClock(_epoch(NOW4))
    future = [clock.t + 3600 + i for i in range(10)]
    (tmp_path / STATE_NAME).write_text(json.dumps({"version": 1, "until": {}, "requests": future}))
    server = FakeServer([], clock)
    summary = fetch_wspr_live(tmp_path, ["20m"], NOW4, client=server.client(), clock=clock,
                              sleep=clock.sleep, max_lookback=timedelta(hours=1))
    assert summary.ok
    assert server.log[0].t == _epoch(NOW4)


def test_non_ascii_retry_after_is_ignored(tmp_path):
    clock = FakeClock(_epoch(NOW4))
    server = FakeServer([], clock, replies={1: (429, {"Retry-After": "\u00b2".encode("latin-1")}, b"")})
    summary = fetch_wspr_live(tmp_path, ["20m"], NOW4, client=server.client(), clock=clock,
                              sleep=clock.sleep, max_lookback=timedelta(hours=1))
    assert summary.ok
    assert len(server.log) == 2
    assert server.log[1].t - server.log[0].t == 30.0


def test_user_agent_is_generic_and_sent_on_every_request(tmp_path):
    assert USER_AGENT == "propagation-wspr-live/1"
    assert re.fullmatch(r"propagation-wspr-live/\d+", USER_AGENT)
    server, _clock, _out, _summary, _window = _scenario4(tmp_path, replies=REPLIES4)
    assert server.log
    assert {r.user_agent for r in server.log} == {USER_AGENT}


# --- paging ------------------------------------------------------------------


def test_full_page_rereads_its_last_slot(tmp_path):
    start = _utc(2026, 12, 22, 14, 20)
    clock = FakeClock(_epoch(start + timedelta(minutes=10)))
    spots = _spots(start, start + timedelta(minutes=6), 4, ["20m"])  # 3 slots of 4
    server = FakeServer(spots, clock)
    summary = fetch_wspr_live(tmp_path, ["20m"], start + timedelta(minutes=10), client=server.client(),
                              limit=6, max_lookback=timedelta(minutes=10), clock=clock, sleep=clock.sleep)
    assert summary.ok
    sinces = [b[0] for b in server.bounds()]
    assert sinces == [_epoch(start), _epoch(start) + 120, _epoch(start) + 240]
    stored = _stored(tmp_path)
    assert stored.height == 12
    assert _max_rows_per_key(stored) == 1


def test_slot_larger_than_limit_is_an_error(tmp_path):
    start = _utc(2026, 12, 22, 14, 20)
    clock = FakeClock(_epoch(start + timedelta(minutes=10)))
    spots = _spots(start, start + timedelta(minutes=2), 5, ["20m"])
    server = FakeServer(spots, clock)
    summary = fetch_wspr_live(tmp_path, ["20m"], start + timedelta(minutes=10), client=server.client(),
                              limit=4, max_lookback=timedelta(minutes=10), clock=clock, sleep=clock.sleep)
    assert summary.error is not None and "holds at least" in summary.error
    assert summary.reached == start
    assert "20m" not in read_state(tmp_path)["until"]
    assert not list(tmp_path.glob("wsprnet-*.parquet"))


def test_oversized_response_is_an_error(tmp_path):
    clock = FakeClock(_epoch(NOW4))
    server = FakeServer(_spots(NOW4 - timedelta(hours=1), NOW4, 2, ["20m"]), clock)
    summary = fetch_wspr_live(tmp_path, ["20m"], NOW4, client=server.client(), clock=clock,
                              sleep=clock.sleep, max_lookback=timedelta(hours=1), max_bytes=100)
    assert len(server.log) == 1
    assert summary.error is not None and "max_bytes" in summary.error
    assert not list(tmp_path.glob("wsprnet-*.parquet"))


# --- files and state ---------------------------------------------------------


def test_hourly_files_match_the_scorer_pattern_and_schema(tmp_path):
    _server, _spots_, out, _first, _second, _n = _scenario3(tmp_path)
    files = sorted(out.glob("wsprnet-*.parquet"))
    assert [f.name for f in files] == ["wsprnet-2026-12-22T13.parquet", "wsprnet-2026-12-22T14.parquet"]
    for f in files:
        assert SPOT_FILE_RE.fullmatch(f.name)
        assert pl.read_parquet(f).schema == pl.Schema(SPOT_SCHEMA)
    for name in (STATE_NAME, LOCK_NAME, ".wsprnet-2026-12-22T14.ab12cd34.tmp",
                 f"{STATE_NAME[:-5]}.ab12cd34.tmp"):
        assert SPOT_FILE_RE.fullmatch(name) is None
    assert not list(out.glob("*.tmp"))


def test_scorer_reads_the_files(tmp_path):
    _server, _spots_, out, _first, _second, _n = _scenario3(tmp_path)
    stored = _stored(out)
    frame, n_files = read_spot_files(out, _utc(2026, 12, 22, 13, 0), _utc(2026, 12, 22, 14, 35), list(ALL_BANDS))
    assert n_files == 2
    assert frame.height == stored.height
    assert frame.get_column("source").unique().to_list() == ["wsprnet"]
    assert _rows(frame) == _rows(stored)


def test_failed_write_leaves_the_old_file(tmp_path, monkeypatch):
    clock = FakeClock(_epoch(_utc(2026, 12, 22, 14, 20)))
    spots = _spots(_utc(2026, 12, 22, 13, 0), _utc(2026, 12, 22, 14, 40), 1, seed=3)
    server = FakeServer(spots, clock)
    out = tmp_path / "spots"
    first = fetch_wspr_live(out, list(ALL_BANDS), _utc(2026, 12, 22, 14, 20), client=server.client(),
                            max_lookback=timedelta(hours=1), clock=clock, sleep=clock.sleep)
    assert first.ok
    target = out / "wsprnet-2026-12-22T14.parquet"
    before = target.read_bytes()

    def _boom(self, *a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(pl.DataFrame, "write_parquet", _boom)
    clock.t = _epoch(_utc(2026, 12, 22, 14, 35))
    second = fetch_wspr_live(out, list(ALL_BANDS), _utc(2026, 12, 22, 14, 35), client=server.client(),
                             max_lookback=timedelta(hours=1), clock=clock, sleep=clock.sleep)
    assert second.error is not None and "disk full" in second.error
    assert target.read_bytes() == before
    assert not list(out.glob("*.tmp"))
    assert set(_state(out)["until"].values()) == {"2026-12-22T14:20:00Z"}


@pytest.mark.parametrize("content", ["{not json", json.dumps({"version": 2, "until": {}, "requests": []})])
def test_bad_state_fails_without_fetching(tmp_path, capsys, content):
    (tmp_path / STATE_NAME).write_text(content)
    clock = FakeClock(_epoch(NOW4))
    server = FakeServer([], clock)
    with pytest.raises(WsprLiveError, match=re.escape(STATE_NAME)):
        fetch_wspr_live(tmp_path, ["20m"], NOW4, client=server.client(), clock=clock, sleep=clock.sleep)
    code = main(["--out-dir", str(tmp_path), "--now", "2026-12-22T14:35:00Z"], client=server.client(),
                clock=clock, sleep=clock.sleep)
    assert code == 1
    assert server.log == []
    err = capsys.readouterr().err
    assert err.startswith("failed: ") and STATE_NAME in err


def test_now_before_stored_end_fetches_nothing(tmp_path, capsys):
    stored = {band: "2026-12-22T14:34:00Z" for band in ALL_BANDS}
    (tmp_path / STATE_NAME).write_text(json.dumps({"version": 1, "until": stored, "requests": []}))
    clock = FakeClock(_epoch(_utc(2026, 12, 22, 14, 0)))
    server = FakeServer([], clock)
    code = main(["--out-dir", str(tmp_path), "--now", "2026-12-22T14:00:00Z"], client=server.client(),
                clock=clock, sleep=clock.sleep)
    assert code == 0
    assert server.log == []
    assert capsys.readouterr().out.startswith("fetched: ")


# --- the command -------------------------------------------------------------


def _command_server(start: datetime, end: datetime):
    clock = FakeClock(_epoch(end))
    spots = _spots(start, end, 1, ["20m", "10m"], seed=13)
    # one spot that fails hygiene, and one on a band the query does not ask for
    extra = [
        FakeSpot(_epoch(start), 14, "BADCALL", "JO22", "Q9ZZZ", "FN31", 14097000, 23, -10),
        FakeSpot(_epoch(start), 7, "Q8YYY", "JO22", "Q7XXX", "FN31", 7040100, 23, -10),
    ]
    return clock, FakeServer(spots + extra, clock), spots


def test_command_prints_summary_and_exits_0(tmp_path, capsys):
    start, end = _utc(2026, 12, 22, 14, 0), _utc(2026, 12, 22, 14, 20)
    clock, server, spots = _command_server(start, end)
    out = tmp_path / "spots"
    code = main(["--out-dir", str(out), "--bands", "20m,10m", "--now", "2026-12-22T14:20:00Z",
                 "--max-lookback-hours", str(1 / 3)], client=server.client(), clock=clock, sleep=clock.sleep)
    assert code == 0
    lines = capsys.readouterr().out.splitlines()
    assert [ln[:12] for ln in lines] == ["fetched: " + str(out)[:3], "  window    ", "  requests  ",
                                         "  rows      ", "  rejected  ", "  stored    "]
    assert lines[0] == f"fetched: {out}"
    # 20 minutes back from the 14:15 issue time, to 14:20
    assert lines[1] == "  window    2026-12-22T13:55:00Z to 2026-12-22T14:20:00Z, complete to 2026-12-22T14:20:00Z"
    assert lines[2] == "  requests  1 (0 retried, 0 s backoff; at most 10 in any 60 s)"
    n = len(spots)
    assert lines[3] == f"  rows      {n + 1:,} read, 0 malformed, {n:,} passed hygiene"
    assert lines[4] == "  rejected  invalid_callsign 1"
    assert lines[5] == f"  stored    1 hourly files, 0 -> {n:,} rows (+{n:,})"


def test_command_exits_1_and_says_where_it_stopped(tmp_path, capsys):
    clock = FakeClock(_epoch(NOW4))
    server = FakeServer([], clock, default_reply=(503, {}, b"unavailable"))
    code = main(["--out-dir", str(tmp_path), "--now", "2026-12-22T14:35:00Z"], client=server.client(),
                clock=clock, sleep=clock.sleep)
    assert code == 1
    captured = capsys.readouterr()
    lines = captured.out.splitlines()
    assert lines[0].startswith("stopped: ")
    assert lines[1] == ("  window    2026-12-21T14:00:00Z to 2026-12-22T14:34:00Z, "
                        "complete to 2026-12-21T14:00:00Z")
    assert lines[2] == "  requests  4 (3 retried, 210 s backoff; at most 10 in any 60 s)"
    assert captured.err.startswith("failed: WsprLiveError: gave up after 4 attempts: HTTP 503")


@pytest.mark.parametrize("args", [
    ["--bands", "20m,2m"],
    ["--now", "2026-12-22T14:35:00"],
    ["--max-lookback-hours", "0"],
    ["--max-lookback-hours", "200"],
])
def test_command_usage_errors_exit_64(tmp_path, args):
    clock = FakeClock(_epoch(NOW4))
    server = FakeServer([], clock)
    with pytest.raises(SystemExit) as excinfo:
        main(["--out-dir", str(tmp_path), *args], client=server.client(), clock=clock, sleep=clock.sleep)
    assert excinfo.value.code == 64
    assert server.log == []


def test_command_exits_75_when_another_run_holds_the_lock(tmp_path, capsys):
    clock = FakeClock(_epoch(NOW4))
    server = FakeServer([], clock)
    with open(tmp_path / LOCK_NAME, "ab") as held:
        fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        code = main(["--out-dir", str(tmp_path)], client=server.client(), clock=clock, sleep=clock.sleep)
    assert code == 75
    assert capsys.readouterr().out.startswith("busy: ")
    assert server.log == []


def test_first_run_lookback_equals_scorer_history(tmp_path):
    assert MAX_LOOKBACK == HISTORY_LOOKBACK
    clock = FakeClock(_epoch(NOW4))
    server = FakeServer([], clock)
    code = main(["--out-dir", str(tmp_path), "--bands", "20m"], client=server.client(), clock=clock,
                sleep=clock.sleep)
    assert code == 0
    until = _utc(2026, 12, 22, 14, 34)
    _generated, valid_from, _valid_until = issue_times(NOW4)
    assert server.bounds() == [(_epoch(valid_from - HISTORY_LOOKBACK), _epoch(until))]


def test_default_window_covers_the_scorer_history_at_every_minute():
    # The scorer reads spots from issue_times(now) valid_from - HISTORY_LOOKBACK,
    # with valid_from on the quarter hour, so a first run (or a run after an
    # outage longer than the lookback) must reach that far back at any minute.
    stale = {"version": 1, "until": {"20m": _utc(2026, 12, 20, 0)}, "requests": []}
    for state in (wspr_live._new_state(), stale):
        for minute in range(60):
            now = _utc(2026, 12, 22, 14, minute, 30)
            since, until = wspr_live.plan_window(state, ["20m"], now)
            _generated, valid_from, _valid_until = issue_times(now)
            assert since <= valid_from - HISTORY_LOOKBACK, (minute, since)
            assert since <= until - MAX_LOOKBACK, (minute, since)
    since, _until = wspr_live.plan_window(wspr_live._new_state(), ["20m"], _utc(2026, 12, 22, 14, 14))
    assert since == _utc(2026, 12, 21, 13, 30)


def test_module_help_runs_as_a_subprocess():
    proc = subprocess.run([sys.executable, "-m", "propagation.data.wspr_live", "--help"],
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0
    assert "--out-dir" in proc.stdout
    assert proc.stderr == ""


# --- fixtures ----------------------------------------------------------------


_RUN = re.compile(r"[A-Za-z0-9]+")


def _fake_only(call: str) -> bool:
    """Every run of 3+ characters, with or without a digit, is a made-up one."""
    return all(run[0] in "Q0" for run in _RUN.findall(call) if len(run) >= 3)


def test_committed_fixtures_hold_only_made_up_callsigns():
    rx, tx = COLUMNS.index("rx_sign"), COLUMNS.index("tx_sign")
    for path in (HOUR_FIXTURE, AGREE_RESPONSE):
        payload = json.loads(gzip.decompress(path.read_bytes()))
        assert payload["data"]
        for row in payload["data"]:
            assert _fake_only(row[rx]) and _fake_only(row[tx]), row
    lines = gzip.decompress(AGREE_ARCHIVE.read_bytes()).decode("ascii").splitlines()
    assert [int(ln.split(",")[0]) for ln in lines] == list(range(1, 1001))
    for ln in lines:
        parts = ln.split(",")
        assert _fake_only(parts[2]) and _fake_only(parts[6]), ln
    readme = (FIXTURES / "README.md").read_text()
    for phrase in ("2026-12-24T12:17Z", "LIMIT 100000", "LIMIT 2000", "Range: bytes=0-1499999",
                   "LIMIT 200000", "every 32nd row", "random.Random(25)", "2,369"):
        assert phrase in readme


def test_state_round_trips(tmp_path):
    state = {"version": 1, "until": {"20m": _utc(2026, 12, 22, 14, 34)}, "requests": [1.5, 2.5]}
    wspr_live.write_state(tmp_path, state)
    assert read_state(tmp_path) == state
