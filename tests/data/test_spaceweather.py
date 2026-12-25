import copy
import gzip
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import polars as pl
import pytest

from propagation.data import spaceweather
from propagation.features.spaceweather import add_spaceweather_features

FIXTURE = Path(__file__).parent.parent / "fixtures" / "omni2_sample.dat"
SWPC_FIXTURES = Path(__file__).parent.parent / "fixtures" / "swpc_live"
SWPC_FILES = {
    "kp": "noaa-planetary-k-index.json",
    "f107": "f107_cm_flux.json",
    "bz_gsm": "rtsw_mag_1m.json",
    "solar_wind_speed": "rtsw_wind_1m.json",
    "dst": "kyoto-dst.json",
}
AS_OF = datetime(2026, 12, 22, 14, 20, tzinfo=timezone.utc)
COLUMNS = ["kp", "f107", "bz_gsm", "solar_wind_speed", "dst"]


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Any real HTTP request from this module's tests fails the test."""
    def _refuse(self, request):
        raise AssertionError(f"network call attempted: {request.url}")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _refuse)


def _utc(*a):
    return datetime(*a, tzinfo=timezone.utc)


def test_parse_omni2_extracts_the_right_columns():
    df = spaceweather._parse_omni2(FIXTURE.read_text(), year=2014)
    assert df.columns == ["time", "kp", "f107", "bz_gsm", "solar_wind_speed", "dst"]
    assert df["time"].to_list() == [_utc(2014, 1, 1, 0), _utc(2014, 1, 1, 1), _utc(2014, 1, 1, 2)]
    # word 39 (Kp) on row 0 is "7" -> tens digit=0, units 7=("-" tier) -> 0.667... see decode below
    assert df["f107"].to_list() == pytest.approx([154.3, 154.3, 154.3])
    assert df["bz_gsm"].to_list() == pytest.approx([0.6, -0.2, -1.8])
    assert df["solar_wind_speed"].to_list() == pytest.approx([399.0, 395.0, 386.0])
    assert df["dst"].to_list() == pytest.approx([4.0, 3.0, 1.0])


def test_decode_omni2_kp():
    # OMNI2 Kp is coded as an integer: tens digit = whole Kp, units digit
    # in {0,3,7} = {"-", "o"/nothing, "+"} i.e. 33 = "3+" = 3.333, 40 = "4o" = 4.0,
    # 57 = "5+" = 5.333... this repo's own Kp convention (see
    # propagation.eval.stratify._parse_gfz) uses thirds (x.0/x.333/x.667);
    # OMNI2's units digit encodes the same thirds on a 0-9 scale (0,3,7=+/-,o).
    assert spaceweather._decode_omni2_kp(33) == pytest.approx(3.333, abs=0.01)
    assert spaceweather._decode_omni2_kp(40) == pytest.approx(4.0, abs=0.01)
    assert spaceweather._decode_omni2_kp(57) == pytest.approx(5.667, abs=0.01)


def test_fetch_omni2_year_caches(tmp_path, monkeypatch):
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        class R:
            status_code = 200
            text = FIXTURE.read_text()
            def raise_for_status(self):
                pass
        return R()

    monkeypatch.setattr(spaceweather.httpx, "get", fake_get)
    spaceweather.fetch_omni2_year(2014, cache_dir=tmp_path)
    df = spaceweather.fetch_omni2_year(2014, cache_dir=tmp_path)
    assert len(calls) == 1
    assert len(df) == 3


def test_fetch_omni2_range_concatenates_years(tmp_path, monkeypatch):
    def fake_get(url, **kwargs):
        class R:
            status_code = 200
            text = FIXTURE.read_text()
            def raise_for_status(self):
                pass
        return R()

    monkeypatch.setattr(spaceweather.httpx, "get", fake_get)
    df = spaceweather.fetch_omni2_range(2014, 2015, cache_dir=tmp_path)
    assert len(df) == 6  # 3 rows/year fixture x 2 years


# --- OMNI2 lead-in year and cache finality (PRO-42, ADR 0014) ---

_BASE_FIELDS = FIXTURE.read_text().splitlines()[0].split()


def _year_text(year, *, real_until=None, kp_code=None, f107=None):
    """A full-year OMNI2 text built from the fixture's first line. Rows at or
    after `real_until` carry fill values (as NASA pre-allocates year files);
    `kp_code(t)` / `f107(t)` override field 38 / 50 per row stamp."""
    start = datetime(year, 1, 1, tzinfo=timezone.utc)
    hours = (datetime(year + 1, 1, 1, tzinfo=timezone.utc) - start) // timedelta(hours=1)
    lines = []
    for i in range(hours):
        t = start + timedelta(hours=i)
        f = list(_BASE_FIELDS)
        f[0], f[1], f[2] = str(year), str(t.timetuple().tm_yday), str(t.hour)
        if kp_code is not None:
            f[38] = str(kp_code(t))
        if f107 is not None:
            f[50] = f"{f107(t):.1f}"
        if real_until is not None and t >= real_until:
            f[38], f[50], f[16], f[24], f[40] = "99", "999.9", "999.9", "9999.", "99999"
        lines.append(" ".join(f))
    return "\n".join(lines) + "\n"


class _Resp:
    def __init__(self, text="", status=200, url="https://example.invalid/"):
        self.text = text
        self.status_code = status
        self._url = url

    def raise_for_status(self):
        if self.status_code >= 400:
            request = httpx.Request("GET", self._url)
            raise httpx.HTTPStatusError(
                f"Server error '{self.status_code}'", request=request,
                response=httpx.Response(self.status_code, request=request),
            )


def _serve(monkeypatch, texts=None, *, error=None, status=200):
    """Patch httpx.get: serve `texts[url]`, raise `error`, or answer
    `status`. Returns the list of requested URLs."""
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        if error is not None:
            raise error
        return _Resp((texts or {}).get(url, ""), status=status, url=url)

    monkeypatch.setattr(spaceweather.httpx, "get", fake_get)
    return calls


def _stage(cache, year, text, mtime):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"omni2_{year}.dat"
    path.write_text(text)
    ts = mtime.timestamp()
    os.utime(path, (ts, ts))
    return path


def _tmp_files(cache):
    return sorted(p.name for p in cache.glob("*.tmp")) + sorted(p.name for p in cache.glob(".*.tmp"))


def test_omni2_year_range_starts_a_year_before_the_earliest_month():
    assert spaceweather.omni2_year_range(["2024-01", "2024-02", "2024-03"]) == (2023, 2024)
    assert spaceweather.omni2_year_range(["2026-12"]) == (2025, 2026)
    assert spaceweather.omni2_year_range(["2025-02", "2024-11"]) == (2023, 2025)


@pytest.mark.parametrize("months", [[], ["2024-1"], ["24-01"]])
def test_omni2_year_range_rejects_empty_or_malformed_months(months):
    with pytest.raises(ValueError):
        spaceweather.omni2_year_range(months)


def test_omni2_final_from_is_1_april_of_the_next_year():
    assert spaceweather.omni2_final_from(2026) == _utc(2027, 4, 1)
    assert spaceweather.omni2_final_from(2023) == _utc(2024, 4, 1)


def test_lead_in_year_fills_the_first_january_window_from_december(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    final = _utc(2025, 6, 1)
    _stage(cache, 2023, _year_text(
        2023, kp_code=lambda t: 30,
        f107=lambda t: 100.0 + t.day if t.month == 12 else 50.0,
    ), final)
    _stage(cache, 2024, _year_text(2024, kp_code=lambda t: 50, f107=lambda t: 200.0), final)
    calls = _serve(monkeypatch)
    window = pl.DataFrame({"window_start": [_utc(2024, 1, 1)]},
                          schema_overrides={"window_start": pl.Datetime("us", "UTC")})
    cols = ["kp_lag48h", "f107_daily", "f107_smoothed_27d"]

    omni = spaceweather.fetch_omni2_range(
        *spaceweather.omni2_year_range(["2024-01", "2024-02", "2024-03"]), cache,
    )
    row = add_spaceweather_features(window, omni, horizon_hours=0.0).row(0, named=True)
    assert calls == []
    assert row["kp_lag48h"] == pytest.approx(3.0)  # Kp block 2023-12-29 18:00-21:00
    assert row["f107_daily"] == pytest.approx(130.0)  # F10.7 of 2023-12-30
    assert row["f107_smoothed_27d"] == pytest.approx(sum(100 + d for d in range(4, 31)) / 27)

    label_year_only = spaceweather.fetch_omni2_range(2024, 2024, cache)
    row = add_spaceweather_features(window, label_year_only, horizon_hours=0.0).row(0, named=True)
    assert {c: row[c] for c in cols} == dict.fromkeys(cols)


@pytest.mark.parametrize(("year", "mtime", "downloads"), [
    pytest.param(2026, _utc(2026, 10, 15), 1, id="unfinished-oct-2026"),
    pytest.param(2025, _utc(2025, 10, 15), 1, id="cached-before-year-end"),
    pytest.param(2024, _utc(2025, 1, 5), 1, id="ended-not-settled"),
    pytest.param(2024, _utc(2025, 3, 31, 23, 59, 59), 1, id="one-second-before-final"),
    pytest.param(2024, _utc(2025, 4, 1), 0, id="final-at-1-april"),
    pytest.param(2023, _utc(2025, 6, 25), 0, id="final-long-after"),
])
def test_cached_year_is_downloaded_again_until_final(tmp_path, monkeypatch, year, mtime, downloads):
    cache = tmp_path / "cache"
    _stage(cache, year, FIXTURE.read_text(), mtime)
    url = spaceweather.OMNI2_URL.format(year=year)
    calls = _serve(monkeypatch, {url: FIXTURE.read_text()})
    df = spaceweather.fetch_omni2_year(year, cache)
    assert len(df) == 3
    assert calls == [url] * downloads


def _stale_2026(cache):
    text = _year_text(2026, real_until=_utc(2026, 10, 15))
    return _stage(cache, 2026, text, _utc(2026, 10, 15)), text


def test_unfinished_year_refresh_replaces_the_cache_and_says_why(tmp_path, monkeypatch, capsys):
    cache = tmp_path / "cache"
    path, _ = _stale_2026(cache)
    served = _year_text(2026)
    _serve(monkeypatch, {spaceweather.OMNI2_URL.format(year=2026): served})
    df = spaceweather.fetch_omni2_year(2026, cache)
    assert path.read_text() == served
    dec20 = df.filter(pl.col("time") == _utc(2026, 12, 20)).row(0, named=True)
    assert dec20["kp"] is not None and dec20["f107"] is not None
    out = capsys.readouterr().out
    assert out.splitlines() == [
        "downloading omni2_2026.dat again (cached copy from 2026-10-15; 2026 counts as final "
        "only in a copy downloaded from 2027-04-01)...",
    ]
    assert _tmp_files(cache) == []


_URL_2026 = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_2026.dat"
_FAILURES = [
    pytest.param({"error": httpx.ConnectError("offline")}, id="network-error"),
    pytest.param({"status": 503}, id="http-error"),
    pytest.param(
        {"texts": {_URL_2026: "<html><body>Service unavailable</body></html>"}}, id="html-body",
    ),
]


@pytest.mark.parametrize("failure", _FAILURES)
def test_failed_refresh_keeps_the_cached_copy_and_warns(tmp_path, monkeypatch, capsys, failure):
    cache = tmp_path / "cache"
    path, staged = _stale_2026(cache)
    before = (path.read_bytes(), path.stat().st_mtime)
    _serve(monkeypatch, **failure)
    df = spaceweather.fetch_omni2_year(2026, cache)
    assert df.equals(spaceweather._parse_omni2(staged, 2026))
    assert (path.read_bytes(), path.stat().st_mtime) == before
    err = capsys.readouterr().err.strip()
    assert err.startswith("Warning: could not download omni2_2026.dat (")
    assert err.endswith("using the cached copy from 2026-10-15.")
    assert _tmp_files(cache) == []


@pytest.mark.parametrize(("failure", "raises", "match"), [
    pytest.param({"error": httpx.ConnectError("offline")}, httpx.ConnectError, "offline",
                 id="network-error"),
    pytest.param({"texts": {_URL_2026: "<html><body>Service unavailable</body></html>"}},
                 ValueError, "is not an OMNI2 year file", id="html-body"),
])
def test_failed_download_without_a_cached_copy_raises(tmp_path, monkeypatch, failure, raises, match):
    cache = tmp_path / "cache"
    cache.mkdir()
    _serve(monkeypatch, **failure)
    with pytest.raises(raises, match=match):
        spaceweather.fetch_omni2_year(2026, cache)
    assert list(cache.glob("omni2_*")) == []
    assert _tmp_files(cache) == []


def test_failed_refresh_with_an_unreadable_stale_copy_raises_the_download_error(
    tmp_path, monkeypatch, capsys,
):
    cache = tmp_path / "cache"
    _stage(cache, 2026, "<html><body>not omni2</body></html>", _utc(2026, 10, 15))
    _serve(monkeypatch, error=httpx.ConnectError("offline"))
    with pytest.raises(httpx.ConnectError, match="offline"):
        spaceweather.fetch_omni2_year(2026, cache)
    assert "using the cached copy" not in capsys.readouterr().err
    assert _tmp_files(cache) == []


def test_interrupted_download_never_leaves_a_partial_cache_file(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    path, _ = _stale_2026(cache)
    before = path.read_bytes()
    _serve(monkeypatch, {_URL_2026: _year_text(2026)})

    def interrupted(src, dst):
        raise KeyboardInterrupt

    monkeypatch.setattr(spaceweather.os, "replace", interrupted)
    with pytest.raises(KeyboardInterrupt):
        spaceweather.fetch_omni2_year(2026, cache)
    assert path.read_bytes() == before
    assert _tmp_files(cache) == []


def test_unreadable_final_cache_file_is_downloaded_again(tmp_path, monkeypatch, capsys):
    cache = tmp_path / "cache"
    text = FIXTURE.read_text()
    cut = text.rstrip("\n")
    cut = cut[: cut.rindex("\n") + 12]  # last line cut after its first fields
    path = _stage(cache, 2024, cut, _utc(2025, 6, 1))
    with pytest.raises(IndexError):
        spaceweather._parse_omni2(cut, 2024)
    url = spaceweather.OMNI2_URL.format(year=2024)
    calls = _serve(monkeypatch, {url: text})
    df = spaceweather.fetch_omni2_year(2024, cache)
    assert calls == [url]
    assert len(df) == 3
    assert path.read_text() == text
    assert capsys.readouterr().out.splitlines() == [
        "downloading omni2_2024.dat again (cached copy does not parse)...",
    ]


# --- Live SWPC frame (PRO-24) ---


def _fixture_payloads():
    return {col: json.loads((SWPC_FIXTURES / name).read_text()) for col, name in SWPC_FILES.items()}


def _replay(as_of=AS_OF, payloads=None):
    return spaceweather.build_live_frame(payloads or _fixture_payloads(), as_of)


def _at(frame, t, col):
    vals = frame.filter(pl.col("time") == t)[col].to_list()
    assert len(vals) == 1, f"no single row at {t}"
    return vals[0]


def _tag(t):
    return t.strftime("%Y-%m-%dT%H:%M:%S")


def _rtsw_rows(field, start, n, value_fn, *, source="SOLAR1", active=True, step_s=60):
    return [
        {"time_tag": _tag(start + timedelta(seconds=i * step_s)), "active": active,
         "source": source, field: value_fn(i)}
        for i in range(n)
    ]


def _omni2_schema():
    return spaceweather._parse_omni2(FIXTURE.read_text(), 2014).schema


def _handler(overrides=None):
    """MockTransport handler serving the fixture whose name matches the path's
    last segment; `overrides` maps a column to a callable(request) -> Response."""
    overrides = overrides or {}
    by_name = {name: col for col, name in SWPC_FILES.items()}

    def handle(request):
        name = request.url.path.rsplit("/", 1)[-1]
        col = by_name[name]
        if col in overrides:
            return overrides[col](request)
        return httpx.Response(200, content=(SWPC_FIXTURES / name).read_bytes())

    return handle


def _client(overrides=None):
    return httpx.Client(transport=httpx.MockTransport(_handler(overrides)))


def test_live_frame_has_omni2_schema_and_hourly_grid():
    frame = _replay().frame
    assert frame.schema == _omni2_schema()
    assert frame.columns == ["time", *COLUMNS]
    assert len(frame) == 974
    times = frame["time"].to_list()
    assert times[0] == _utc(2026, 11, 12, 0)
    assert times[-1] == _utc(2026, 12, 22, 13)
    assert all(b - a == timedelta(hours=1) for a, b in zip(times, times[1:]))
    assert frame.filter(pl.col("time") >= _utc(2026, 12, 22, 14)).is_empty()


def test_live_frame_covers_48h_kp_and_27d_f107():
    frame = _replay().frame
    kp48 = frame.filter(
        (pl.col("time") >= _utc(2026, 12, 20, 12)) & (pl.col("time") <= _utc(2026, 12, 22, 11))
    )["kp"]
    assert len(kp48) == 48
    assert kp48.null_count() == 0
    assert _at(frame, _utc(2026, 12, 22, 12), "kp") is None
    assert _at(frame, _utc(2026, 12, 22, 13), "kp") is None
    for h in (9, 10, 11):
        assert _at(frame, _utc(2026, 12, 22, h), "kp") == spaceweather._decode_omni2_kp(7)
    for h in (21, 22, 23):
        assert _at(frame, _utc(2026, 12, 20, h), "kp") == 3.0
    f107 = frame.filter(pl.col("time") >= _utc(2026, 11, 25, 0))["f107"]
    assert len(f107) == 662
    assert f107.null_count() == 0
    last_two_days = frame.filter(pl.col("time") >= _utc(2026, 12, 21, 0))["f107"].to_list()
    assert last_two_days == [84.0] * len(last_two_days)
    # The 2026-12-22 readings (87.0 at 17:00 and 20:00, 88.0 at 22:00) reach no row of their day.
    today = frame.filter(pl.col("time") >= _utc(2026, 12, 22, 0))
    assert len(today) == 14
    assert not today.filter(pl.col("f107").is_in([87.0, 88.0])).height


def test_unfinished_hours_are_left_out():
    frame = _replay().frame
    for col in ("bz_gsm", "solar_wind_speed"):
        newest = frame.filter(pl.col(col).is_not_null())["time"].max()
        assert newest == _utc(2026, 12, 22, 13)
    wind = json.loads((SWPC_FIXTURES / SWPC_FILES["solar_wind_speed"]).read_text())
    active_13 = [
        r["proton_speed"] for r in wind
        if r["active"] is True and r["time_tag"].startswith("2026-12-22T13:")
    ]
    assert len(active_13) == 60
    t13, t12 = _utc(2026, 12, 22, 13), _utc(2026, 12, 22, 12)
    expected = sum(active_13) / len(active_13)
    assert _at(frame, t13, "solar_wind_speed") == pytest.approx(expected, rel=1e-12)
    assert _at(frame, t13, "solar_wind_speed") == pytest.approx(310.798333, abs=1e-6)
    assert _at(frame, t13, "bz_gsm") == pytest.approx(1.155)
    assert _at(frame, t12, "solar_wind_speed") == pytest.approx(311.261667, abs=1e-6)
    assert _at(frame, t12, "bz_gsm") == pytest.approx(0.696333, abs=1e-6)
    assert _at(frame, t13, "dst") == 19.0
    assert _at(frame, t12, "dst") == 17.0
    # The 14:00 Dst row and the 20 active 14:00 wind minutes reach no row.
    assert frame["time"].max() == t13
    assert 18.0 not in frame.filter(pl.col("time") >= t12)["dst"].to_list()


@pytest.mark.parametrize("feed", ["wind", "dst", "kp", "after_as_of"])
def test_period_must_be_finished_before_as_of(feed):
    h14 = _utc(2026, 12, 22, 14)
    if feed == "wind":
        rows = _rtsw_rows("proton_speed", h14, 40, lambda i: 400.0 + i)
        payloads = {"solar_wind_speed": rows}
        early = spaceweather.build_live_frame(payloads, _utc(2026, 12, 22, 14, 40)).frame
        assert early.filter(pl.col("time") == h14).is_empty()
        assert early["solar_wind_speed"].null_count() == len(early)
        later = spaceweather.build_live_frame(payloads, _utc(2026, 12, 22, 15)).frame
        assert _at(later, h14, "solar_wind_speed") == pytest.approx(
            sum(400.0 + i for i in range(40)) / 40
        )
    elif feed == "dst":
        payloads = {"dst": [{"time_tag": _tag(h14), "dst": -42}]}
        early = spaceweather.build_live_frame(
            payloads, datetime(2026, 12, 22, 14, 59, 59, tzinfo=timezone.utc)
        )
        assert early.frame.is_empty() and early.missing == tuple(COLUMNS)
        later = spaceweather.build_live_frame(payloads, _utc(2026, 12, 22, 15)).frame
        assert _at(later, h14, "dst") == -42.0
    elif feed == "kp":
        payloads = {"kp": [{"time_tag": _tag(_utc(2026, 12, 22, 12)), "Kp": 4.33}]}
        early = spaceweather.build_live_frame(
            payloads, datetime(2026, 12, 22, 14, 59, 59, tzinfo=timezone.utc)
        )
        assert early.frame.is_empty()
        later = spaceweather.build_live_frame(payloads, _utc(2026, 12, 22, 15)).frame
        assert later["time"].to_list() == [_utc(2026, 12, 22, h) for h in (12, 13, 14)]
        assert later["kp"].to_list() == [spaceweather._decode_omni2_kp(43)] * 3
    else:
        payloads = {
            "dst": [{"time_tag": _tag(_utc(2026, 12, 22, h)), "dst": h} for h in range(10, 20)],
            "solar_wind_speed": _rtsw_rows(
                "proton_speed", _utc(2026, 12, 22, 12), 240, lambda i: 300.0
            ),
        }
        frame = spaceweather.build_live_frame(payloads, AS_OF).frame
        assert frame["time"].max() == _utc(2026, 12, 22, 13)
        assert frame["dst"].to_list() == [10.0, 11.0, 12.0, 13.0]


def test_inactive_spacecraft_do_not_change_the_hourly_mean():
    h = _utc(2026, 12, 22, 10)
    a_rows = _rtsw_rows("proton_speed", h, 60, lambda i: 350.0 + i, source="A")

    def with_b(value_fn):
        b_rows = _rtsw_rows("proton_speed", h, 60, value_fn, source="B", active=False)
        return {"solar_wind_speed": a_rows + b_rows}

    as_of = _utc(2026, 12, 22, 11)
    base = spaceweather.build_live_frame(with_b(lambda i: 500.0), as_of).frame
    assert _at(base, h, "solar_wind_speed") == pytest.approx(sum(350.0 + i for i in range(60)) / 60)
    for value in (9000.0, -500.0, None):
        other = spaceweather.build_live_frame(with_b(lambda i, v=value: v), as_of).frame
        assert other.equals(base)

    payloads = _fixture_payloads()
    active_only = copy.deepcopy(payloads)
    for col in ("bz_gsm", "solar_wind_speed"):
        active_only[col] = [r for r in active_only[col] if r["active"] is True]
    replay = _replay(payloads=payloads).frame
    assert _replay(payloads=active_only).frame.equals(replay)
    # An all-source mean would differ, so the check above can catch a regression.
    all_sources = [
        r["proton_speed"] for r in payloads["solar_wind_speed"]
        if r["time_tag"].startswith("2026-12-22T13:") and r["proton_speed"] is not None
    ]
    assert sum(all_sources) / len(all_sources) == pytest.approx(315.444713, abs=1e-6)
    assert _at(replay, _utc(2026, 12, 22, 13), "solar_wind_speed") != pytest.approx(
        315.444713, abs=1e-3
    )


def test_hourly_mean_needs_30_distinct_minutes():
    h = _utc(2026, 12, 22, 9)
    as_of = _utc(2026, 12, 22, 10)

    def speed(rows):
        frame = spaceweather.build_live_frame({"solar_wind_speed": rows}, as_of).frame
        vals = frame.filter(pl.col("time") == h)["solar_wind_speed"].to_list()
        return vals[0] if vals else None

    assert speed(_rtsw_rows("proton_speed", h, 29, lambda i: 400.0)) is None
    assert speed(_rtsw_rows("proton_speed", h, 30, lambda i: 400.0 + i)) == pytest.approx(414.5)

    # A valid and a null active row in one minute count as one minute.
    rows = _rtsw_rows("proton_speed", h, 29, lambda i: 400.0)
    dup = {"time_tag": _tag(h + timedelta(minutes=28)), "active": True, "source": "SOLAR1",
           "proton_speed": None}
    assert speed(rows + [dup]) is None
    assert speed(_rtsw_rows("proton_speed", h, 30, lambda i: 400.0) + [dup]) == 400.0

    # Two valid rows in one minute are averaged before the hourly mean.
    rows = _rtsw_rows("proton_speed", h, 30, lambda i: 400.0)
    rows.append({"time_tag": _tag(h), "active": True, "source": "SOLAR1", "proton_speed": 460.0})
    assert speed(rows) == pytest.approx((430.0 + 29 * 400.0) / 30)

    # A row stamped at :10 seconds counts toward its minute.
    rows = _rtsw_rows("proton_speed", h, 29, lambda i: 400.0)
    rows.append({"time_tag": _tag(h + timedelta(minutes=45, seconds=10)), "active": True,
                 "source": "SOLAR1", "proton_speed": 430.0})
    assert speed(rows) == pytest.approx((29 * 400.0 + 430.0) / 30)


_COMMON_BAD = [None, float("nan"), float("inf"), True, "308.2"]
_SENTINELS = {
    "kp": [-1, 9.33, 99],
    "f107": [0, -1, 999.9],
    "bz_gsm": [999.9, -999.9, -9999.9],
    "solar_wind_speed": [0, -1, 9999, -99999],
    "dst": [9999, -9999, 99999, -99999],
}
_REAL_EDGES = {"kp": [0.0, 9.0], "dst": [-589], "bz_gsm": [-45.3], "solar_wind_speed": [2500]}


def _one_period_payload(col, value):
    """A payload holding one finished period for `col`, and the as_of and
    frame stamp that period lands on."""
    if col == "kp":
        return {"kp": [{"time_tag": "2026-12-22T06:00:00", "Kp": value}]}, _utc(2026, 12, 22, 6)
    if col == "f107":
        return {"f107": [{"time_tag": "2026-12-21T20:00:00", "frequency": 2800,
                          "flux": value}]}, _utc(2026, 12, 21, 20)
    if col == "dst":
        return {"dst": [{"time_tag": "2026-12-22T06:00:00", "dst": value}]}, _utc(2026, 12, 22, 6)
    field = "bz_gsm" if col == "bz_gsm" else "proton_speed"
    return {col: _rtsw_rows(field, _utc(2026, 12, 22, 6), 60, lambda i: value)}, _utc(
        2026, 12, 22, 6
    )


@pytest.mark.parametrize("col", COLUMNS)
def test_missing_and_sentinel_values_become_null(col):
    for bad in _COMMON_BAD + _SENTINELS[col]:
        payloads, _ = _one_period_payload(col, bad)
        result = spaceweather.build_live_frame(payloads, AS_OF)
        assert result.feeds[col].ok is True, bad
        assert result.frame[col].null_count() == len(result.frame), bad
        assert col in result.missing, bad
    for real in _REAL_EDGES.get(col, []):
        payloads, stamp = _one_period_payload(col, real)
        frame = spaceweather.build_live_frame(payloads, AS_OF).frame
        assert _at(frame, stamp, col) == pytest.approx(float(real)), real


def test_as_of_must_be_timezone_aware():
    naive = datetime(2026, 12, 22, 14, 20)
    with pytest.raises(ValueError):
        spaceweather.build_live_frame(_fixture_payloads(), naive)

    calls = []

    def handler(request):
        calls.append(request.url)
        return httpx.Response(200, content=b"[]")

    with pytest.raises(ValueError):
        spaceweather.fetch_swpc_live(
            naive, client=httpx.Client(transport=httpx.MockTransport(handler))
        )
    assert calls == []

    eastern = datetime(2026, 12, 22, 9, 20, tzinfo=timezone(timedelta(hours=-5)))
    shifted = _replay(as_of=eastern)
    assert shifted.as_of == AS_OF
    assert shifted.frame.equals(_replay().frame)


def test_live_frame_feeds_the_spaceweather_features():
    labels = pl.DataFrame(
        {"window_start": [_utc(2026, 12, 22, 14)]},
        schema_overrides={"window_start": pl.Datetime("us", "UTC")},
    )
    out = add_spaceweather_features(labels, _replay().frame)
    row = out.row(0, named=True)
    # Each value counts from its period end + 5 min (ADR 0012): the newest
    # finished Kp block, hour and UTC day as of 14:00.
    assert row["kp_now"] == pytest.approx(2 / 3)
    assert row["kp_lag3h"] == pytest.approx(1.0)
    assert row["kp_lag6h"] == pytest.approx(1.0)
    assert row["kp_lag12h"] == pytest.approx(4 / 3)
    assert row["kp_lag24h"] == pytest.approx(7 / 3)
    assert row["kp_lag48h"] == pytest.approx(1 / 3)
    assert row["bz_gsm_now"] == pytest.approx(0.696333, abs=1e-6)
    assert row["solar_wind_speed_now"] == pytest.approx(311.261667, abs=1e-6)
    assert row["dst_now"] == pytest.approx(17.0)
    assert row["f107_daily"] == pytest.approx(84.0)
    assert row["f107_smoothed_27d"] == pytest.approx(104.518519, abs=1e-6)


def test_empty_feed_is_listed_as_missing():
    payloads = _fixture_payloads()
    payloads["dst"] = []
    result = spaceweather.build_live_frame(payloads, AS_OF)
    assert result.feeds["dst"].ok is True
    assert result.feeds["dst"].newest is None
    assert result.missing == ("dst",)

    with _client({"dst": lambda r: httpx.Response(200, content=b"[]")}) as client:
        fetched = spaceweather.fetch_swpc_live(AS_OF, client=client)
    assert fetched.feeds["dst"].ok is True
    assert fetched.feeds["dst"].newest is None
    assert fetched.missing == ("dst",)


def _all_ok():
    with _client() as client:
        return spaceweather.fetch_swpc_live(AS_OF, client=client)


def test_dead_dst_feed_does_not_stop_the_rest():
    ok = _all_ok()
    with _client({"dst": lambda r: httpx.Response(503)}) as client:
        result = spaceweather.fetch_swpc_live(AS_OF, client=client)
    frame = result.frame
    assert frame.schema["dst"] == pl.Float64
    assert frame["dst"].null_count() == len(frame) > 0
    for col in ("kp", "f107", "bz_gsm", "solar_wind_speed"):
        assert frame[col].equals(ok.frame[col])
    assert result.missing == ("dst",)
    status = result.feeds["dst"]
    assert status.ok is False
    assert status.newest is None
    assert "503" in status.error
    assert "\n" not in status.error


def test_fetch_swpc_live_reports_status_per_feed():
    result = _all_ok()
    assert list(result.feeds) == COLUMNS
    for col, status in result.feeds.items():
        assert status.ok is True
        assert status.error is None
        assert status.url == spaceweather.SWPC_FEEDS[col]
    newest = {col: st.newest for col, st in result.feeds.items()}
    assert newest == {
        "kp": _utc(2026, 12, 22, 9),
        "f107": _utc(2026, 12, 21, 20),
        "bz_gsm": _utc(2026, 12, 22, 13),
        "solar_wind_speed": _utc(2026, 12, 22, 13),
        "dst": _utc(2026, 12, 22, 13),
    }
    assert result.missing == ()
    assert result.as_of == AS_OF
    assert result.frame.equals(_replay().frame)


def _raise(exc_type):
    def handler(request):
        raise exc_type("boom", request=request)
    return handler


def _wind_without_active(request):
    rows = json.loads((SWPC_FIXTURES / SWPC_FILES["solar_wind_speed"]).read_text())
    for row in rows:
        row.pop("active")
    return httpx.Response(200, content=json.dumps(rows).encode())


def _wind_bad_time_tag(request):
    rows = json.loads((SWPC_FIXTURES / SWPC_FILES["solar_wind_speed"]).read_text())
    rows[0]["time_tag"] = "not-a-time"
    return httpx.Response(200, content=json.dumps(rows).encode())


@pytest.mark.parametrize(
    ("override", "exc_name"),
    [
        (_raise(httpx.ReadTimeout), "ReadTimeout"),
        (_raise(httpx.ConnectError), "ConnectError"),
        (lambda r: httpx.Response(200, content=b"not json"), "JSONDecodeError"),
        (lambda r: httpx.Response(200, content=b'{"rows": []}'), "ValueError"),
        (_wind_without_active, "ValueError"),
        (_wind_bad_time_tag, "ValueError"),
    ],
    ids=["timeout", "connect", "not-json", "object", "no-active", "bad-time-tag"],
)
def test_feed_failures_are_isolated(override, exc_name):
    ok = _all_ok()
    with _client({"solar_wind_speed": override}) as client:
        result = spaceweather.fetch_swpc_live(AS_OF, client=client)
    status = result.feeds["solar_wind_speed"]
    assert status.ok is False
    assert status.error.startswith(exc_name)
    assert "\n" not in status.error
    assert result.frame["solar_wind_speed"].null_count() == len(result.frame)
    for col in ("kp", "f107", "bz_gsm", "dst"):
        assert result.frame[col].equals(ok.frame[col])
    assert result.missing == ("solar_wind_speed",)


def test_all_feeds_dead_gives_empty_frame_with_schema():
    with _client({col: (lambda r: httpx.Response(503)) for col in COLUMNS}) as client:
        result = spaceweather.fetch_swpc_live(AS_OF, client=client)
    assert result.frame.is_empty()
    assert result.frame.schema == _omni2_schema()
    assert result.missing == tuple(COLUMNS)
    assert all(st.ok is False for st in result.feeds.values())


def test_size_cap_counts_decoded_bytes():
    for path in SWPC_FIXTURES.glob("*.json"):
        assert path.stat().st_size < 35_000, path.name
    decoded = b"[" + b",".join([b'{"time_tag":"2026-12-22T00:00:00"}'] * 26_000) + b"]"
    body = gzip.compress(decoded)
    assert len(body) < 100_000 < len(decoded)
    assert len(decoded) >= 900_000

    def gz(request):
        return httpx.Response(200, content=body, headers={"content-encoding": "gzip"})

    ok = _all_ok()
    with _client({"solar_wind_speed": gz}) as client:
        result = spaceweather.fetch_swpc_live(AS_OF, client=client, max_bytes=100_000)
    status = result.feeds["solar_wind_speed"]
    assert status.ok is False
    assert "LiveFeedError" in status.error and "max_bytes=100000" in status.error
    for col in ("kp", "f107", "bz_gsm", "dst"):
        assert result.frame[col].equals(ok.frame[col])


def test_read_capped_enforces_deadline_and_cap():
    assert spaceweather.LIVE_MAX_BYTES == 8 * 1024 * 1024
    assert spaceweather.LIVE_DEADLINE_S == 30.0

    ticks = iter([1.0, 2.0, 50.0])
    with pytest.raises(spaceweather.LiveFeedError, match="deadline"):
        spaceweather._read_capped(
            [b"a", b"b", b"c"], max_bytes=100, deadline_at=10.0, clock=lambda: next(ticks)
        )
    with pytest.raises(spaceweather.LiveFeedError, match="max_bytes"):
        spaceweather._read_capped(
            [b"aaaa", b"bbbb"], max_bytes=6, deadline_at=10.0, clock=lambda: 0.0
        )
    assert spaceweather._read_capped(
        [b"ab", b"cd"], max_bytes=4, deadline_at=10.0, clock=lambda: 0.0
    ) == b"abcd"


def test_owned_client_has_timeouts_and_is_closed(monkeypatch):
    made = []
    real_client = httpx.Client

    def factory(**kwargs):
        client = real_client(transport=httpx.MockTransport(_handler()))
        made.append((kwargs, client))
        return client

    monkeypatch.setattr(spaceweather.httpx, "Client", factory)
    result = spaceweather.fetch_swpc_live(AS_OF)
    assert len(made) == 1
    kwargs, client = made[0]
    assert kwargs == {"timeout": httpx.Timeout(10.0, connect=5.0)}
    assert client.is_closed
    assert result.missing == ()


def test_swpc_feed_urls():
    base = "https://services.swpc.noaa.gov"
    assert spaceweather.SWPC_FEEDS == {
        "kp": base + "/products/noaa-planetary-k-index.json",
        "f107": base + "/json/f107_cm_flux.json",
        "bz_gsm": base + "/json/rtsw/rtsw_mag_1m.json",
        "solar_wind_speed": base + "/json/rtsw/rtsw_wind_1m.json",
        "dst": base + "/products/kyoto-dst.json",
    }


def test_no_network_guard_blocks_real_requests():
    with pytest.raises(AssertionError, match="network call attempted"):
        httpx.Client().get("https://services.swpc.noaa.gov/products/kyoto-dst.json")


def test_module_main_prints_feed_status(monkeypatch, capsys):
    real_client = httpx.Client

    def factory(**kwargs):
        return real_client(transport=httpx.MockTransport(
            _handler({"dst": lambda r: httpx.Response(503)})
        ))

    monkeypatch.setattr(spaceweather.httpx, "Client", factory)
    spaceweather._main()
    out = capsys.readouterr().out
    assert "kp: ok, newest" in out
    assert "dst: failed (HTTPStatusError: " in out
    assert out.rstrip().endswith("missing: dst")


def test_overflowing_and_deeply_nested_feeds_are_isolated():
    payloads = _fixture_payloads()
    payloads["kp"] = [{"time_tag": "2026-12-22T06:00:00", "Kp": 10**400}]
    payloads["dst"] = [{"time_tag": "9999-12-31T23:00:00", "dst": 5}]
    result = spaceweather.build_live_frame(payloads, AS_OF)
    assert result.feeds["kp"].ok is True and result.feeds["kp"].newest is None
    assert result.feeds["dst"].ok is False
    assert result.feeds["dst"].error.startswith("OverflowError")
    assert result.missing == ("kp", "dst")

    nested = b"[" * 100_000 + b"]" * 100_000
    ok = _all_ok()
    with _client({"dst": lambda r: httpx.Response(200, content=nested)}) as client:
        fetched = spaceweather.fetch_swpc_live(AS_OF, client=client)
    assert fetched.feeds["dst"].ok is False
    assert fetched.missing == ("dst",)
    for col in ("kp", "f107", "bz_gsm", "solar_wind_speed"):
        assert fetched.frame[col].equals(ok.frame[col])
