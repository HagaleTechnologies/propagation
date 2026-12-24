import json
import os
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import polars as pl
import pytest

from propagation.data.schema import SUPPORTED_BANDS
from propagation.models import p533
from propagation.models.p533 import BAND_FREQ_MHZ, P533Model, P533Result, parse_report, render_input_card
from propagation.models.p533_build import binary_path


def test_every_supported_band_has_a_frequency():
    assert set(BAND_FREQ_MHZ) == SUPPORTED_BANDS


def test_frequencies_are_the_primary_ft8_dial_frequency():
    expected = {
        "160m": 1.840, "80m": 3.573, "60m": 5.357, "40m": 7.074,
        "30m": 10.136, "20m": 14.074, "17m": 18.100, "15m": 21.074,
        "12m": 24.915, "10m": 28.074, "6m": 50.313,
    }
    assert BAND_FREQ_MHZ == expected


FIXTURE = Path(__file__).parent.parent / "fixtures" / "p533_report_sample.txt"


def test_render_input_card_contains_all_parameters():
    card = render_input_card(
        tx_lat=35.0, tx_lon=-90.0, rx_lat=45.0, rx_lon=135.0,
        month=7, hour_utc=14, ssn=123.4, freq_mhz=14.074,
        data_dir=Path("/repo/baselines/p533/upstream/ITURHFProp/Data"),
    )
    for token in (
        "Path.L_tx.lat 35.0000", "Path.L_tx.lng -90.0000",
        "Path.L_rx.lat 45.0000", "Path.L_rx.lng 135.0000",
        "Path.month 7", "Path.SSN 123", "Path.frequency 14.0740",
        "Path.txpower -10.0",
        "Path.BW 2500.0", "Path.SNRr -21.0",
        'RptFilFormat "RPT_BCR | RPT_SNR"',
    ):
        assert token in card, token


def test_render_input_card_hour_convention():
    # ITURHFProp hours are 1..24 UTC (verify against vendored README; if the
    # vendored version is 0..23, change _HOUR_OFFSET and this test together).
    card = render_input_card(
        tx_lat=0, tx_lon=0, rx_lat=10, rx_lon=10,
        month=1, hour_utc=0, ssn=10, freq_mhz=14.074, data_dir=Path("/d"),
    )
    assert "Path.hour 1" in card


def test_parse_report_extracts_bcr_and_snr():
    result = parse_report(FIXTURE.read_text())
    assert result == P533Result(reliability_pct=78.24, snr_db=-10.2)


def test_parse_report_raises_on_missing_columns():
    with pytest.raises(ValueError, match="BCR"):
        parse_report("no data here\n")


def test_p533_score_invokes_binary_and_parses(monkeypatch, tmp_path):
    seen = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        # Read the input-card contents now, while the temp dir p533_score
        # created is still alive — it is cleaned up before p533_score
        # returns, so the path itself is unreadable afterward.
        seen["card"] = Path(cmd[1]).read_text()
        # ITURHFProp usage: iturhfprop <input> <output> — write the report.
        Path(cmd[2]).write_text(FIXTURE.read_text())
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(p533.subprocess, "run", fake_run)
    result = p533.p533_score(
        tx_lat=35.0, tx_lon=-90.0, rx_lat=45.0, rx_lon=135.0,
        band="20m", month=7, hour=14, ssn=120.0,
    )
    assert result == P533Result(reliability_pct=78.24, snr_db=-10.2)
    assert "iturhfprop" in Path(seen["cmd"][0]).name
    assert "Path.frequency 14.0740" in seen["card"]


def test_p533_score_raises_on_nonzero_exit(monkeypatch):
    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 3, stdout="", stderr="boom")

    monkeypatch.setattr(p533.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="exit 3"):
        p533.p533_score(0, 0, 10, 10, "20m", 1, 0, 10.0)


def test_p533_score_rejects_frequency_outside_hf_range(monkeypatch):
    # 6m (50.313 MHz) is outside P.533's valid 1.0-30.0 MHz range; the
    # vendored binary segfaults on it rather than erroring cleanly, so
    # p533_score must reject it before ever invoking the subprocess.
    def fake_run(cmd, **kwargs):
        raise AssertionError("subprocess.run must not be called for an out-of-range frequency")

    monkeypatch.setattr(p533.subprocess, "run", fake_run)
    with pytest.raises(ValueError, match="valid frequency range"):
        p533.p533_score(0, 0, 10, 10, "6m", 1, 0, 10.0)


@pytest.mark.skipif(not binary_path().exists(), reason="run `uv run build-p533` first")
def test_p533_score_against_real_binary():
    # A path that must be reliably open: 1000 km mid-latitude 20m, midday, high SSN.
    result = p533.p533_score(
        tx_lat=40.0, tx_lon=-100.0, rx_lat=40.0, rx_lon=-88.0,
        band="20m", month=7, hour=18, ssn=150.0,
    )
    assert 0.0 <= result.reliability_pct <= 100.0
    assert result.reliability_pct > 50.0
    assert -40.0 <= result.snr_db <= 60.0


SSN_FIXTURE = Path(__file__).parent.parent / "fixtures" / "swpc_solar_cycle_sample.json"


def test_ssn_by_month_prefers_smoothed_falls_back_to_observed(tmp_path, monkeypatch):
    def fake_get(url, **kwargs):
        assert url == p533.SWPC_SOLAR_CYCLE_URL
        class R:
            status_code = 200
            def json(self):
                return json.loads(SSN_FIXTURE.read_text())
            def raise_for_status(self):
                pass
        return R()

    monkeypatch.setattr(p533.httpx, "get", fake_get)
    out = p533.ssn_by_month(["2026-04", "2026-05"], cache_dir=tmp_path)
    assert out == {"2026-04": 133.0, "2026-05": 128.7}


def test_ssn_by_month_uses_cache_second_time(tmp_path, monkeypatch):
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        class R:
            status_code = 200
            def json(self):
                return json.loads(SSN_FIXTURE.read_text())
            def raise_for_status(self):
                pass
        return R()

    monkeypatch.setattr(p533.httpx, "get", fake_get)
    p533.ssn_by_month(["2026-04"], cache_dir=tmp_path)
    p533.ssn_by_month(["2026-04"], cache_dir=tmp_path)
    assert len(calls) == 1


def test_ssn_by_month_raises_on_unknown_month(tmp_path, monkeypatch):
    monkeypatch.setattr(
        p533, "_fetch_solar_cycle",
        lambda cache_dir: json.loads(SSN_FIXTURE.read_text()),
    )
    with pytest.raises(KeyError, match="1999-01"):
        p533.ssn_by_month(["1999-01"], cache_dir=tmp_path)


def _cells(rows):
    return pl.DataFrame(
        rows,
        schema={
            "window_start": pl.Datetime("us", "UTC"),
            "tx_field": pl.Utf8, "rx_field": pl.Utf8, "band": pl.Utf8,
        },
        orient="row",
    )


def test_predict_memoizes_by_hour(monkeypatch):
    calls = []

    def fake_score(tx_lat, tx_lon, rx_lat, rx_lon, band, month, hour, ssn):
        calls.append((band, month, hour))
        return P533Result(reliability_pct=80.0, snr_db=10.0)

    monkeypatch.setattr(p533, "p533_score", fake_score)
    model = P533Model(ssn_by_month={"2026-06": 120.0})
    ts = datetime(2026, 6, 15, 14, 0, tzinfo=timezone.utc)
    cells = _cells([
        (ts, "EM", "PM", "20m"),
        (ts.replace(minute=15), "EM", "PM", "20m"),   # same hour -> memo hit
        (ts.replace(minute=30), "EM", "PM", "20m"),
        (ts.replace(hour=15), "EM", "PM", "20m"),     # new hour -> new call
    ])
    out = model.predict(cells)
    assert out["p_open"].to_list() == [0.8, 0.8, 0.8, 0.8]
    assert len(calls) == 2  # 4 windows, 2 distinct (month,hour) keys
    assert out.columns == ["window_start", "tx_field", "rx_field", "band", "p_open"]
    assert len(out) == 4


def test_predict_abstains_when_ssn_month_missing(monkeypatch):
    monkeypatch.setattr(
        p533, "p533_score",
        lambda *a, **k: P533Result(reliability_pct=80.0, snr_db=10.0),
    )
    model = P533Model(ssn_by_month={"2026-06": 120.0})
    cells = _cells([
        (datetime(2026, 7, 1, 0, 0, tzinfo=timezone.utc), "EM", "PM", "20m"),
    ])
    out = model.predict(cells)
    assert out["p_open"].to_list() == [None]


def test_predict_abstains_on_failed_score(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("iturhfprop exit 1: ...")

    monkeypatch.setattr(p533, "p533_score", boom)
    model = P533Model(ssn_by_month={"2026-06": 120.0})
    cells = _cells([
        (datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc), "EM", "PM", "20m"),
    ])
    out = model.predict(cells)
    assert out["p_open"].to_list() == [None]


def test_predict_fans_unique_keys_across_thread_pool(monkeypatch):
    # Real eval sets carry hundreds of thousands of unique (path, hour) keys;
    # predict() must compute each exactly once via the thread pool (not once
    # per row) and return results in the original row order regardless of
    # which thread finishes first.
    calls = []
    call_lock = threading.Lock()

    def fake_score(tx_lat, tx_lon, rx_lat, rx_lon, band, month, hour, ssn):
        with call_lock:
            calls.append((band, month, hour))
        # Vary "cost" so completion order differs from submission order.
        time.sleep(0.01 if hour % 2 == 0 else 0.0)
        return P533Result(reliability_pct=float(hour), snr_db=0.0)

    monkeypatch.setattr(p533, "p533_score", fake_score)
    model = P533Model(ssn_by_month={"2026-06": 120.0}, max_workers=4)
    ts = datetime(2026, 6, 15, 0, 0, tzinfo=timezone.utc)
    rows = [(ts.replace(hour=h), "EM", "PM", "20m") for h in range(20)] * 5
    cells = _cells(rows)
    out = model.predict(cells)
    assert len(calls) == 20  # 100 rows, 20 unique hours -> 20 calls, not 100
    assert out["p_open"].to_list() == [float(row[0].hour) / 100.0 for row in rows]


def test_predict_reuses_disk_cache_across_model_instances(monkeypatch, tmp_path):
    # M3's multi-horizon sweep re-instantiates P533Model per horizon on keys
    # that don't depend on horizon_hours at all (path/band/month/hour/SSN) --
    # a disk cache lets a fresh instance skip the subprocess entirely for
    # keys a prior instance (or prior script run) already computed.
    calls = []

    def fake_score(tx_lat, tx_lon, rx_lat, rx_lon, band, month, hour, ssn):
        calls.append((band, month, hour))
        return P533Result(reliability_pct=80.0, snr_db=10.0)

    monkeypatch.setattr(p533, "p533_score", fake_score)
    cache_path = tmp_path / "p533_scores.parquet"
    ts = datetime(2026, 6, 15, 14, 0, tzinfo=timezone.utc)
    cells = _cells([(ts, "EM", "PM", "20m")])

    model1 = P533Model(ssn_by_month={"2026-06": 120.0}, cache_path=cache_path)
    out1 = model1.predict(cells)
    assert out1["p_open"].to_list() == [0.8]
    assert len(calls) == 1

    model2 = P533Model(ssn_by_month={"2026-06": 120.0}, cache_path=cache_path)
    out2 = model2.predict(cells)
    assert out2["p_open"].to_list() == [0.8]
    assert len(calls) == 1  # cache hit -- no new subprocess call


def test_predict_caches_abstains_on_disk_too(monkeypatch, tmp_path):
    # An engine failure (e.g. a band outside P.533's HF range) is
    # deterministic for a given key -- cache the abstain too, so a fresh
    # instance doesn't retry a call that will fail the same way again.
    calls = []

    def boom(*a, **k):
        calls.append(1)
        raise RuntimeError("iturhfprop exit 1: ...")

    monkeypatch.setattr(p533, "p533_score", boom)
    cache_path = tmp_path / "p533_scores.parquet"
    ts = datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc)
    cells = _cells([(ts, "EM", "PM", "20m")])

    model1 = P533Model(ssn_by_month={"2026-06": 120.0}, cache_path=cache_path)
    out1 = model1.predict(cells)
    assert out1["p_open"].to_list() == [None]
    assert len(calls) == 1

    model2 = P533Model(ssn_by_month={"2026-06": 120.0}, cache_path=cache_path)
    out2 = model2.predict(cells)
    assert out2["p_open"].to_list() == [None]
    assert len(calls) == 1  # cached abstain -- no retry


def test_predict_without_cache_path_does_not_touch_disk(monkeypatch, tmp_path):
    monkeypatch.setattr(
        p533, "p533_score",
        lambda *a, **k: P533Result(reliability_pct=80.0, snr_db=10.0),
    )
    model = P533Model(ssn_by_month={"2026-06": 120.0})
    ts = datetime(2026, 6, 15, 14, 0, tzinfo=timezone.utc)
    cells = _cells([(ts, "EM", "PM", "20m")])
    model.predict(cells)
    assert list(tmp_path.iterdir()) == []


def _fixture_get(calls, payload=None, fail=False):
    def fake_get(url, **kwargs):
        calls.append(url)
        assert url == p533.SWPC_SOLAR_CYCLE_URL
        if fail:
            raise p533.httpx.ConnectError("offline")

        class R:
            status_code = 200

            def json(self):
                return payload if payload is not None else json.loads(SSN_FIXTURE.read_text())

            def raise_for_status(self):
                pass
        return R()
    return fake_get


def test_ssn_on_or_before_falls_back_to_newest_month(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(p533.httpx, "get", _fixture_get(calls))
    now = time.time()
    assert p533.ssn_on_or_before("2026-07", tmp_path, now=now) == ("2026-06", 119.4)
    assert p533.ssn_on_or_before("2026-05", tmp_path, now=now) == ("2026-05", 128.7)
    assert p533.ssn_on_or_before("2026-04", tmp_path, now=now) == ("2026-04", 133.0)
    # The first call fetched; the fresh cache is not refetched for 2026-07.
    assert len(calls) == 1


def test_ssn_on_or_before_refreshes_stale_cache(tmp_path, monkeypatch):
    old = json.loads(SSN_FIXTURE.read_text())[:2]  # through 2026-05
    cache = tmp_path / "swpc_solar_cycle.json"
    cache.write_text(json.dumps(old))
    stale = time.time() - 2 * 86_400
    os.utime(cache, (stale, stale))
    calls = []
    monkeypatch.setattr(p533.httpx, "get", _fixture_get(calls))
    assert p533.ssn_on_or_before("2026-06", tmp_path) == ("2026-06", 119.4)
    assert len(calls) == 1
    assert [r["time-tag"] for r in json.loads(cache.read_text())] == ["2026-04", "2026-05", "2026-06"]


def test_ssn_on_or_before_keeps_table_when_refresh_fails(tmp_path, monkeypatch):
    old = json.loads(SSN_FIXTURE.read_text())[:2]
    cache = tmp_path / "swpc_solar_cycle.json"
    cache.write_text(json.dumps(old))
    stale = time.time() - 2 * 86_400
    os.utime(cache, (stale, stale))
    calls = []
    monkeypatch.setattr(p533.httpx, "get", _fixture_get(calls, fail=True))
    assert p533.ssn_on_or_before("2026-06", tmp_path) == ("2026-05", 128.7)
    assert len(calls) == 1
    assert json.loads(cache.read_text()) == old


def test_ssn_on_or_before_raises_before_first_month(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(p533.httpx, "get", _fixture_get(calls))
    with pytest.raises(KeyError, match="2026-03"):
        p533.ssn_on_or_before("2026-03", tmp_path)


def test_ssn_on_or_before_refetches_a_corrupt_cache(tmp_path, monkeypatch):
    cache = tmp_path / "swpc_solar_cycle.json"
    cache.write_text('[{"time-tag": "2026-0')  # truncated by a killed run
    calls = []
    monkeypatch.setattr(p533.httpx, "get", _fixture_get(calls))
    assert p533.ssn_on_or_before("2026-07", tmp_path) == ("2026-06", 119.4)
    assert len(calls) == 1
    assert [r["time-tag"] for r in json.loads(cache.read_text())] == ["2026-04", "2026-05", "2026-06"]


def test_ssn_on_or_before_skips_rows_without_a_numeric_ssn(tmp_path):
    rows = json.loads(SSN_FIXTURE.read_text())
    rows.append({"time-tag": "2026-07", "ssn": None, "smoothed_ssn": -1})
    (tmp_path / "swpc_solar_cycle.json").write_text(json.dumps(rows))
    assert p533.ssn_on_or_before("2026-07", tmp_path) == ("2026-06", 119.4)
