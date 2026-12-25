import datetime as dt
import errno
import json
import logging
import os
import threading
from pathlib import Path

import polars as pl
import pytest
from paho.mqtt.packettypes import PacketTypes
from paho.mqtt.reasoncodes import ReasonCode

from propagation.data import pskreporter as pskr_module
from propagation.data.pskreporter import (
    FlushResult,
    PSKReporterAccumulator,
    _temp_path_for,
    parse_pskreporter_payload,
    pskr_topic,
    write_hourly_parquet,
)

REAL_PAYLOAD = {
    "sq": 30142870791, "f": 21074653, "md": "FT8", "rp": -5,
    "t": 1662407712, "t_tx": 1662407697,
    "sc": "SP2EWQ", "sl": "JO93fn42", "rc": "CU3AT", "rl": "HM68jp36",
    "sa": 269, "ra": 149, "b": "15m",
}


def test_pskr_topic_wildcards():
    assert pskr_topic() == "pskr/filter/v2/+/#"
    assert pskr_topic("20m") == "pskr/filter/v2/20m/#"


def test_parse_pskreporter_payload_maps_fields():
    row = parse_pskreporter_payload(REAL_PAYLOAD)
    assert row["source"] == "pskreporter"
    assert row["band"] == "15m"
    assert row["mode"] == "FT8"
    assert row["dx_call"] == "SP2EWQ"
    assert row["de_call"] == "CU3AT"
    assert row["dx_grid"] == "JO93fn42"
    assert row["de_grid"] == "HM68jp36"
    assert row["snr_db"] == -5
    assert row["freq_hz"] == 21074653
    assert row["tx_dbm"] is None
    # t_tx (normalized), not t, is the canonical timestamp
    assert row["ts"] == dt.datetime.fromtimestamp(1662407697, tz=dt.timezone.utc)


def test_parse_pskreporter_payload_falls_back_to_t_without_t_tx():
    payload = dict(REAL_PAYLOAD)
    del payload["t_tx"]
    row = parse_pskreporter_payload(payload)
    assert row["ts"] == dt.datetime.fromtimestamp(1662407712, tz=dt.timezone.utc)


def test_parse_pskreporter_payload_rejects_missing_fields():
    assert parse_pskreporter_payload({"sq": 1}) is None


def test_write_hourly_parquet_applies_hygiene_and_dedup(tmp_path):
    self_spot = dict(REAL_PAYLOAD, sc="SP2EWQ", rc="SP2EWQ")  # same base call -> self_spot
    out_path = tmp_path / "pskreporter-2022-09-05T20.parquet"
    result = write_hourly_parquet([REAL_PAYLOAD, self_spot], hour=dt.datetime(2022, 9, 5, 20, tzinfo=dt.timezone.utc), out_path=out_path)
    assert result.n_received == 2
    assert result.n_parsed == 2
    assert result.rejection_counts.get("self_spot") == 1
    assert result.n_qualifying == 1
    assert out_path.exists()
    spots = pl.read_parquet(out_path)
    assert spots.height == 1
    assert spots["source"][0] == "pskreporter"


def test_write_hourly_parquet_merges_into_existing_file(tmp_path):
    # Simulates a process restart mid-hour: a second flush to the same hourly
    # file must merge+dedup with what's already on disk, not overwrite it --
    # this is what makes "resume without manual restart" actually not lose
    # already-flushed data.
    out_path = tmp_path / "pskreporter-2022-09-05T20.parquet"
    other = dict(REAL_PAYLOAD, sc="W1AW", rc="K1ABC", sl="FN31", rl="FN42")
    write_hourly_parquet([REAL_PAYLOAD], hour=dt.datetime(2022, 9, 5, 20, tzinfo=dt.timezone.utc), out_path=out_path)
    write_hourly_parquet([other], hour=dt.datetime(2022, 9, 5, 20, tzinfo=dt.timezone.utc), out_path=out_path)
    spots = pl.read_parquet(out_path)
    assert spots.height == 2
    assert set(spots["dx_call"].to_list()) == {"SP2EWQ", "W1AW"}


def test_write_hourly_parquet_second_flush_after_all_rejected_first_flush(tmp_path):
    """Regression for a real crash hit during PRO-9's live soak test
    (2026-09-03): the empty-`rows` branch builds `spots` via
    `pl.DataFrame(schema=SPOT_SCHEMA)` (dx_field/de_field in their
    SPOT_SCHEMA-declared position), while the non-empty branch builds it
    from parsed dicts (which never carry dx_field/de_field -- those are
    derived later, downstream in features/universe.py) and appends the two
    missing columns at the END instead. Two flushes to the same hour with
    different row-emptiness landed those two orderings on disk vs. in
    memory and crashed `pl.concat(..., how="vertical_relaxed")` with
    `ComputeError: schema names differ: got dx_lat, expected dx_field` --
    uncaught, which killed the whole accumulator process, not just this
    flush. A second flush to an already-flushed hour is a real occurrence
    on live traffic (out-of-order t_tx across independently-clocked
    reporting stations near an hour boundary), not just a process-restart
    edge case like test_write_hourly_parquet_merges_into_existing_file
    above already covers."""
    out_path = tmp_path / "pskreporter-2022-09-05T20.parquet"
    hour = dt.datetime(2022, 9, 5, 20, tzinfo=dt.timezone.utc)
    unparseable = {"sq": 1}  # missing f/md/rp/sc/rc -> parse_pskreporter_payload returns None -> rows=[]
    first = write_hourly_parquet([unparseable], hour=hour, out_path=out_path)
    assert first.n_qualifying == 0
    assert out_path.exists()

    second = write_hourly_parquet([REAL_PAYLOAD], hour=hour, out_path=out_path)  # must not raise
    assert second.n_qualifying == 1
    assert pl.read_parquet(out_path).height == 1


def test_write_hourly_parquet_first_flush_nonempty_second_flush_all_rejected(tmp_path):
    """Same bug, opposite order: the FIRST flush has real rows (append-order
    on disk), the SECOND has none (schema-order in memory) -- must also not
    raise, and must leave the first flush's row intact."""
    out_path = tmp_path / "pskreporter-2022-09-05T20.parquet"
    hour = dt.datetime(2022, 9, 5, 20, tzinfo=dt.timezone.utc)
    write_hourly_parquet([REAL_PAYLOAD], hour=hour, out_path=out_path)
    write_hourly_parquet([{"sq": 1}], hour=hour, out_path=out_path)  # must not raise
    assert pl.read_parquet(out_path).height == 1


UTC = dt.timezone.utc


def _at(hour: int, minute: int = 0, second: int = 0) -> dt.datetime:
    return dt.datetime(2026, 12, 22, hour, minute, second, tzinfo=UTC)


class _FakeClock:
    """The one injected clock (D2): tests move `now` by hand."""

    def __init__(self, now: dt.datetime):
        self.now = now

    def __call__(self) -> dt.datetime:
        return self.now


def _spot(when: dt.datetime, i: int) -> dict:
    """A REAL_PAYLOAD variant stamped at `when`, distinct per `i` and valid
    under the hygiene callsign rule (W0AW, W1AW, ... W99999AW)."""
    t_tx = int(when.timestamp())
    return dict(REAL_PAYLOAD, t_tx=t_tx, t=t_tx + 15, sq=i, sc=f"W{i}AW")


class _RecordingFlush:
    """Fake on_flush: records (hour, payloads) and writes nothing."""

    def __init__(self):
        self.calls: list[tuple[dt.datetime, list[dict]]] = []

    def __call__(self, buffer, hour, out_path):
        self.calls.append((hour, list(buffer)))
        n = len(buffer)
        return FlushResult(hour=hour, path=out_path, n_received=n, n_parsed=n, n_qualifying=n)


class _FakeMqttClient:
    """Stands in for paho.mqtt.client.Client -- no network, records what the
    accumulator would have done to a real client."""

    def __init__(self):
        self.on_connect = None
        self.on_message = None
        self.on_disconnect = None
        self.on_subscribe = None
        self.subscriptions: list[str] = []
        self.calls: list[str] = []

    def subscribe(self, topic):
        self.subscriptions.append(topic)

    def connect_async(self, host, port):
        self.calls.append("connect_async")

    def loop_start(self):
        self.calls.append("loop_start")

    def disconnect(self):
        self.calls.append("disconnect")

    def loop_stop(self):
        self.calls.append("loop_stop")


class _Msg:
    def __init__(self, payload: bytes):
        self.payload = payload


def _acc(tmp_path, clock, **kwargs) -> PSKReporterAccumulator:
    return PSKReporterAccumulator(out_dir=tmp_path, client_factory=_FakeMqttClient, clock=clock, **kwargs)


def _hour_file(tmp_path, hour: dt.datetime) -> Path:
    return tmp_path / f"pskreporter-{hour:%Y-%m-%dT%H}.parquet"


def test_accumulator_subscribes_on_every_connect_including_reconnect():
    fake = _FakeMqttClient()
    PSKReporterAccumulator(out_dir="unused", band="20m", client_factory=lambda: fake)
    assert fake.on_connect is not None
    fake.on_connect(fake, None, {}, 0)
    fake.on_connect(fake, None, {}, 0)  # simulated reconnect
    assert fake.subscriptions == ["pskr/filter/v2/20m/#", "pskr/filter/v2/20m/#"]


def test_hour_change_alone_never_flushes(tmp_path):
    """AC4: a spot from a new hour opens a second buffer; it never writes."""
    record = _RecordingFlush()
    acc = _acc(tmp_path, _FakeClock(_at(20, 0, 30)), on_flush=record)

    assert acc.ingest(_spot(_at(19, 59, 0), 1))
    assert acc.ingest(_spot(_at(19, 59, 15), 2))
    assert acc.ingest(_spot(_at(20, 0, 0), 3))
    assert record.calls == []  # an hour change alone writes nothing

    results = acc.flush()  # explicit flush (e.g. shutdown) drains every hour, oldest first
    assert [r.hour for r in results] == [_at(19), _at(20)]
    assert [(hour, len(batch)) for hour, batch in record.calls] == [(_at(19), 2), (_at(20), 1)]
    assert acc.buffered_count() == 0


def test_accumulator_flush_on_empty_buffer_is_noop(tmp_path):
    acc = PSKReporterAccumulator(out_dir=tmp_path, client_factory=_FakeMqttClient)
    assert acc.flush() == []


def test_spots_reach_disk_on_the_timer(tmp_path):
    """AC1 (ticket scenario 1): spots at 14:01 are on disk once the 2-minute
    timer is due, without waiting for the hour to change."""
    clock = _FakeClock(_at(14, 1))
    acc = _acc(tmp_path, clock, flush_interval_s=120)
    for i in range(5):
        assert acc.ingest(_spot(_at(14, 1), i))
    out_path = _hour_file(tmp_path, _at(14))

    clock.now = _at(14, 2, 30)
    assert acc.flush_if_due() == []
    assert not out_path.exists()

    clock.now = _at(14, 4)
    results = acc.flush_if_due()
    assert len(results) == 1
    spots = pl.read_parquet(out_path)
    assert spots.height == 5
    assert sorted(spots["dx_call"].to_list()) == sorted(f"W{i}AW" for i in range(5))
    assert acc.buffered_count() == 0


def test_run_forever_flushes_on_timer_and_stops_cleanly(tmp_path):
    """AC2: the running loop writes on the timer, not only at stop."""
    clock = _FakeClock(_at(14, 1))
    out_path = _hour_file(tmp_path, _at(14))
    seen: list[tuple[dt.datetime, bool]] = []
    holder: dict[str, PSKReporterAccumulator] = {}

    def fake_sleep(seconds):
        clock.now = clock.now + dt.timedelta(seconds=seconds)
        seen.append((clock.now, out_path.exists()))
        if clock.now >= _at(14, 5):
            holder["acc"].request_stop()

    fake = _FakeMqttClient()
    acc = PSKReporterAccumulator(
        out_dir=tmp_path, client_factory=lambda: fake, clock=clock, sleep=fake_sleep, flush_interval_s=120
    )
    holder["acc"] = acc
    for i in range(3):
        acc.ingest(_spot(_at(14, 1), i))

    assert acc.run_forever() == 0

    first_seen = next(when for when, exists in seen if exists)
    assert _at(14, 3, 0) < first_seen <= _at(14, 3, 1)
    assert fake.calls[:2] == ["connect_async", "loop_start"]
    assert fake.calls[-2:] == ["disconnect", "loop_stop"]
    assert pl.read_parquet(out_path).height == 3
    assert acc.buffered_count() == 0


def test_late_messages_do_not_cause_flush_storm(tmp_path):
    """AC3 (ticket scenario 2): interleaved 13:59/14:00 messages never write
    on ingest; one due flush writes each hour's file exactly once."""
    writes: list[Path] = []

    def counting_write(buffer, hour, out_path):
        writes.append(out_path)
        return write_hourly_parquet(buffer, hour, out_path)

    clock = _FakeClock(_at(14, 0, 30))
    acc = _acc(tmp_path, clock, on_flush=counting_write, flush_interval_s=120)
    for i in range(1000):
        when = _at(13, 59, 30) if i % 2 == 0 else _at(14, 0, 0)
        assert acc.ingest(_spot(when, i))
    assert writes == []

    clock.now = _at(14, 2, 30)
    results = acc.flush_if_due()
    assert len(results) == 2
    assert len(writes) == 2
    assert sorted(p.name for p in writes) == [
        "pskreporter-2026-12-22T13.parquet",
        "pskreporter-2026-12-22T14.parquet",
    ]
    for hour in (13, 14):
        spots = pl.read_parquet(_hour_file(tmp_path, _at(hour)))
        assert spots.height == 500
        assert set(spots["ts"].dt.hour().to_list()) == {hour}


def test_failed_write_keeps_old_file_and_buffer(tmp_path, monkeypatch):
    """AC7 (ticket scenario 4): a write that fails partway leaves the old file
    readable and the new spots buffered for the next try."""
    out_path = _hour_file(tmp_path, _at(14))
    write_hourly_parquet([_spot(_at(14, 0, 15), i) for i in range(100)], _at(14), out_path)
    assert pl.read_parquet(out_path).height == 100
    original_bytes = out_path.read_bytes()

    acc = _acc(tmp_path, _FakeClock(_at(14, 1)))
    for i in range(100, 150):
        assert acc.ingest(_spot(_at(14, 0, 45), i))

    def partial_write(self, file, *args, **kwargs):
        with open(file, "wb") as fh:
            fh.write(b"PAR1 half-written")
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(pl.DataFrame, "write_parquet", partial_write)
    assert acc.flush() == []
    assert pl.read_parquet(out_path).height == 100
    assert out_path.read_bytes() == original_bytes
    assert acc.buffered_count() == 50
    assert acc.failed_flushes == 1
    assert sorted(os.listdir(tmp_path)) == [out_path.name]

    monkeypatch.undo()
    results = acc.flush()
    assert len(results) == 1
    assert pl.read_parquet(out_path).height == 150
    assert acc.buffered_count() == 0


def test_unreadable_existing_file_is_not_overwritten(tmp_path):
    """AC8: the write path never replaces a file it cannot read."""
    out_path = _hour_file(tmp_path, _at(14))
    out_path.write_bytes(b"PAR1 truncated garbage")
    with pytest.raises(Exception):
        write_hourly_parquet([_spot(_at(14, 0, 15), 1)], _at(14), out_path)
    assert out_path.read_bytes() == b"PAR1 truncated garbage"
    assert sorted(os.listdir(tmp_path)) == [out_path.name]


def test_temp_name_is_invisible_to_readers(tmp_path):
    """AC8: the temporary file sits next to the hourly file and never matches
    the readers' globs (scripts/eval_m3.py globs pskreporter-*.parquet)."""
    out_path = _hour_file(tmp_path, _at(14))
    tmp = _temp_path_for(out_path)
    assert tmp.parent == out_path.parent
    assert tmp.name.startswith(".pskreporter-2026-12-22T14.")
    assert tmp.name.endswith(".tmp")
    tmp.write_bytes(b"partial")
    assert list(tmp_path.glob("pskreporter-*.parquet")) == []
    assert list(tmp_path.glob("*.parquet")) == []


def test_hourly_file_keeps_default_permissions(tmp_path):
    """AC8: the atomic replace does not leave the hourly file with a
    mkstemp-style 0o600 mode."""
    reference = tmp_path / "reference"
    with open(reference, "wb"):
        pass
    out_path = _hour_file(tmp_path, _at(14))
    write_hourly_parquet([_spot(_at(14, 0, 15), 1)], _at(14), out_path)
    assert (out_path.stat().st_mode & 0o777) == (reference.stat().st_mode & 0o777)


def _no_time_payload(value=..., t=...):
    payload = dict(_spot(_at(14), 1))
    del payload["t_tx"]
    del payload["t"]
    if value is not ...:
        payload["t_tx"] = value
    if t is not ...:
        payload["t"] = t
    return payload


@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        (_no_time_payload(), "no_time"),
        (_no_time_payload(None, None), "no_time"),
        (_no_time_payload("abc"), "no_time"),
        (_no_time_payload(float("nan")), "no_time"),
        (_no_time_payload(float("inf")), "no_time"),
        (_no_time_payload(1e30), "no_time"),
        (_no_time_payload(10**20), "no_time"),
        (_no_time_payload(-(10**20)), "no_time"),
        (_no_time_payload(True), "no_time"),
        ([REAL_PAYLOAD], "malformed"),
        (None, "malformed"),
        (1662407697, "malformed"),
        ("a string", "malformed"),
        (_spot(_at(14, 10, 1), 1), "too_far_ahead"),
        (_spot(_at(11, 59, 59), 1), "too_late"),
    ],
    ids=[
        "no-t_tx-no-t", "both-null", "abc", "nan", "inf", "1e30", "1e20", "minus-1e20", "bool",
        "list", "none", "number", "string", "too-far-ahead", "too-late",
    ],
)
def test_ingest_drops_and_counts(tmp_path, payload, reason):
    """AC9: unusable or out-of-window messages are dropped and counted."""
    acc = _acc(tmp_path, _FakeClock(_at(14)))
    assert acc.ingest(payload) is False
    assert acc.buffered_count() == 0
    assert acc.dropped[reason] == 1
    assert sum(acc.dropped.values()) == 1


@pytest.mark.parametrize(
    ("payload", "hour"),
    [
        (_spot(_at(14, 10, 0), 1), _at(14)),  # exactly 10 min ahead: kept
        (_spot(_at(12, 0, 0), 1), _at(12)),  # exactly 2 h behind: kept
        (_no_time_payload(t=int(_at(13, 30).timestamp())), _at(13)),  # no t_tx: uses t
        (_no_time_payload(None, int(_at(13, 30).timestamp())), _at(13)),  # t_tx null: uses t
    ],
    ids=["ahead-edge", "behind-edge", "t-fallback", "t_tx-null-fallback"],
)
def test_ingest_window_edges_and_t_fallback(tmp_path, payload, hour):
    """AC9: the window edges are kept, and `t` stands in for a missing t_tx."""
    acc = _acc(tmp_path, _FakeClock(_at(14)))
    assert acc.ingest(payload) is True
    assert acc.buffered_by_hour() == {hour: 1}
    assert sum(acc.dropped.values()) == 0


def test_on_message_never_raises(tmp_path, monkeypatch):
    """AC10: nothing escapes paho's callback thread."""
    acc = _acc(tmp_path, _FakeClock(_at(14)))
    acc._on_message(None, None, _Msg(b"not json"))
    acc._on_message(None, None, _Msg(b'{"t_tx": "\x80\x81"}'))
    acc._on_message(None, None, _Msg(json.dumps([REAL_PAYLOAD]).encode()))
    acc._on_message(None, None, _Msg(b"[" * 100_000))
    assert acc.dropped["malformed"] == 4

    acc._on_message(None, None, _Msg(b'{"t_tx": Infinity}'))
    assert acc.dropped["no_time"] == 1

    def boom(payload):
        raise RuntimeError("ingest blew up")

    monkeypatch.setattr(acc, "ingest", boom)
    acc._on_message(None, None, _Msg(json.dumps(_spot(_at(14), 1)).encode()))
    assert acc.dropped["ingest_error"] == 1
    assert acc.buffered_count() == 0


@pytest.mark.parametrize(
    "poison",
    [
        {"sc": 123}, {"md": 7}, {"f": float("inf")}, {"rc": ["K1ABC"]}, {"sl": 123}, {"b": ["15m"]},
        {"f": 10**40}, {"f": 10**30}, {"f": True}, {"rp": 10**6},
        # JSON allows a lone-surrogate escape; json.loads returns it as a str
        # that Parquet cannot encode.
        {"md": "FT8\ud800"}, {"sl": "JO93fn42\ud800"}, {"rl": "HM68jp36\udc00"},
    ],
    ids=[
        "sc-int", "md-int", "f-inf", "rc-list", "sl-int", "b-list", "f-1e40", "f-1e30", "f-bool", "rp-1e6",
        "md-surrogate", "sl-surrogate", "rl-surrogate",
    ],
)
def test_poison_payload_cannot_block_an_hour(tmp_path, poison):
    """AC11: one payload with the wrong types or unencodable text is skipped, not raised."""
    bad = dict(REAL_PAYLOAD, **poison)
    assert parse_pskreporter_payload(bad) is None
    out_path = tmp_path / "pskreporter-2022-09-05T20.parquet"
    result = write_hourly_parquet([REAL_PAYLOAD, bad], hour=dt.datetime(2022, 9, 5, 20, tzinfo=UTC), out_path=out_path)
    assert (result.n_received, result.n_parsed, result.n_qualifying) == (2, 1, 1)
    assert pl.read_parquet(out_path).height == 1


def test_buffer_cap_drops_oldest_and_logs(tmp_path, caplog):
    """AC12: over the cap the oldest spots go first, and the drop is logged."""

    def always_fail(buffer, hour, out_path):
        raise OSError(errno.EIO, "disk on fire")

    acc = _acc(tmp_path, _FakeClock(_at(14, 1, 30)), on_flush=always_fail, max_buffered_spots=10)
    ingested = [_spot(_at(13, 59), i) for i in range(6)] + [_spot(_at(14, 1), i) for i in range(6, 12)]
    for payload in ingested:
        assert acc.ingest(payload)

    def buffered_in_order():
        return [p for hour in sorted(acc._buffers) for p in acc._buffers[hour]]

    assert acc.buffered_count() == 10
    assert acc.buffered_by_hour() == {_at(13): 4, _at(14): 6}
    assert acc.dropped["buffer_cap"] == 2
    assert buffered_in_order() == ingested[2:]

    with caplog.at_level(logging.INFO, logger="propagation.data.pskreporter"):
        assert acc.flush() == []
    assert acc.failed_flushes == 2
    assert acc.buffered_count() == 10
    assert buffered_in_order() == ingested[2:]
    assert "buffer cap of 10 spots reached: dropped the 2 oldest spots" in caplog.text


def test_concurrent_ingest_and_flush_lose_and_duplicate_nothing(tmp_path):
    """AC13: paho's thread appends while the main thread flushes."""
    record = _RecordingFlush()
    acc = _acc(tmp_path, _FakeClock(_at(14, 0, 30)), on_flush=record)
    n = 20_000
    messages = [
        _Msg(json.dumps(_spot(_at(13, 59, 50) if i % 3 == 0 else _at(14, 0, 10), i)).encode())
        for i in range(n)
    ]

    def producer():
        for msg in messages:
            acc._on_message(None, None, msg)

    thread = threading.Thread(target=producer)
    thread.start()
    while thread.is_alive():
        acc.flush()
    thread.join()
    acc.flush()

    seen = [p["sq"] for _, batch in record.calls for p in batch]
    assert sorted(seen) == list(range(n))
    assert acc.buffered_count() == 0
    assert sum(acc.dropped.values()) == 0


def test_backward_clock_step_counts_as_due(tmp_path):
    """AC14: an NTP step backwards must not stall flushing."""
    record = _RecordingFlush()
    clock = _FakeClock(_at(14, 1))
    acc = _acc(tmp_path, clock, on_flush=record, flush_interval_s=120)
    assert acc.ingest(_spot(_at(14, 0, 30), 1))
    clock.now = _at(13, 30)
    results = acc.flush_if_due()
    assert len(results) == 1
    assert acc.buffered_count() == 0


def test_flush_log_names_the_file(tmp_path, caplog):
    """The INFO line per written hour is what an operator tails."""
    acc = _acc(tmp_path, _FakeClock(_at(14, 1)))
    acc.ingest(_spot(_at(14, 0, 30), 1))
    with caplog.at_level(logging.INFO, logger=pskr_module.logger.name):
        acc.flush()
    assert "wrote pskreporter-2026-12-22T14.parquet: 1 buffered payloads, 1 rows in file" in caplog.text


# --- PRO-51: silence watchdog and subscribe/connect results -----------------

TOPIC_ALL = "pskr/filter/v2/+/#"
TOPIC_20M = "pskr/filter/v2/20m/#"


def _deliver(fake: _FakeMqttClient, when: dt.datetime, i: int = 1) -> None:
    """One spot through paho's message callback, so the arrival stamp moves
    (ingest() alone does not stamp)."""
    fake.on_message(fake, None, _Msg(json.dumps(_spot(when, i)).encode()))


def _connected_acc(tmp_path, clock, **kwargs):
    """An accumulator on a fake client, connected at the clock's time."""
    fake = _FakeMqttClient()
    acc = PSKReporterAccumulator(
        out_dir=tmp_path,
        client_factory=lambda: fake,
        clock=clock,
        on_flush=_RecordingFlush(),
        **kwargs,
    )
    fake.on_connect(fake, None, {}, 0)
    return acc, fake


def _records(caplog, level: int | None = None, text: str | None = None):
    return [
        r
        for r in caplog.records
        if (level is None or r.levelno == level) and (text is None or text in r.getMessage())
    ]


@pytest.mark.parametrize(
    "codes, expected",
    [
        ([128], "128"),
        ([ReasonCode(PacketTypes.SUBACK, identifier=0x80)], "Unspecified error"),
        ([0], None),
    ],
    ids=["int-128", "reasoncode-0x80", "granted-0"],
)
def test_refused_subscription_logs_error(tmp_path, caplog, codes, expected):
    """AC6 (ticket scenario 3): a failing SUBACK code is logged at ERROR."""
    acc, fake = _connected_acc(tmp_path, _FakeClock(_at(12)))
    with caplog.at_level(logging.INFO, logger=pskr_module.logger.name):
        fake.on_subscribe(fake, None, 1, codes, None)
    errors = _records(caplog, logging.ERROR)
    if expected is None:
        assert errors == []
        infos = _records(caplog, logging.INFO, f"subscribed to {TOPIC_ALL}")
        assert len(infos) == 1
    else:
        assert len(errors) == 1
        assert TOPIC_ALL in errors[0].getMessage()
        assert expected in errors[0].getMessage()


def test_on_subscribe_never_raises(tmp_path, caplog):
    """AC6: odd SUBACK arguments never escape paho's network-thread callback."""
    acc, fake = _connected_acc(tmp_path, _FakeClock(_at(12)))
    with caplog.at_level(logging.INFO, logger=pskr_module.logger.name):
        for codes in (None, "notalist", [object()], (0, 128)):
            fake.on_subscribe(fake, None, 1, codes, None)
    assert len(_records(caplog, logging.ERROR, TOPIC_ALL)) == 1  # only the (0, 128) tuple


def test_refused_connect_logs_error_and_does_not_subscribe(tmp_path, caplog):
    """AC7: a refused CONNACK is logged at ERROR and nothing is subscribed."""
    fake = _FakeMqttClient()
    PSKReporterAccumulator(out_dir=tmp_path, client_factory=lambda: fake, clock=_FakeClock(_at(12)))
    with caplog.at_level(logging.INFO, logger=pskr_module.logger.name):
        fake.on_connect(fake, None, {}, ReasonCode(PacketTypes.CONNACK, identifier=0x87))
    assert len(_records(caplog, logging.ERROR)) == 1
    assert _records(caplog, text="subscribing to") == []
    assert fake.subscriptions == []
    fake.on_connect(fake, None, {}, ReasonCode(PacketTypes.CONNACK, identifier=0))
    assert fake.subscriptions == [TOPIC_ALL]


def test_silence_warning_names_last_message_and_topic(tmp_path, caplog):
    """AC1 (ticket scenario 1): connected, last spot at 12:00, a WARNING at
    12:10 naming the last message time and the topic."""
    clock = _FakeClock(_at(12))
    acc, fake = _connected_acc(tmp_path, clock)
    _deliver(fake, _at(12))
    with caplog.at_level(logging.INFO, logger=pskr_module.logger.name):
        clock.now = _at(12, 9, 59)
        acc.check_silence()
        assert _records(caplog, text="no message") == []
        clock.now = _at(12, 10)
        acc.check_silence()
    warnings = _records(caplog, logging.WARNING)
    assert len(warnings) == 1
    assert "2026-12-22T12:00:00+00:00" in warnings[0].getMessage()
    assert TOPIC_ALL in warnings[0].getMessage()
    assert fake.calls == []


def test_silence_warning_repeats_at_most_once_per_flush_interval(tmp_path, caplog):
    """AC2: the warning repeats once per flush interval (120 s), no more."""
    clock = _FakeClock(_at(12))
    acc, fake = _connected_acc(tmp_path, clock)
    _deliver(fake, _at(12))
    with caplog.at_level(logging.INFO, logger=pskr_module.logger.name):
        for when in (_at(12, 10), _at(12, 10, 1), _at(12, 11), _at(12, 11, 59)):
            clock.now = when
            acc.check_silence()
        assert len(_records(caplog, logging.WARNING, "no message since")) == 1
        clock.now = _at(12, 12)
        acc.check_silence()
    assert len(_records(caplog, logging.WARNING, "no message since")) == 2
    assert fake.calls == []


def test_new_message_restarts_the_silence_warning_clock(tmp_path, caplog):
    """AC2: a message clears the throttle; the next warning is ten minutes
    after it, naming the new last message time."""
    clock = _FakeClock(_at(12))
    acc, fake = _connected_acc(tmp_path, clock)
    _deliver(fake, _at(12))
    clock.now = _at(12, 12)
    acc.check_silence()
    assert len(_records(caplog, logging.WARNING, "no message since")) == 1
    clock.now = _at(12, 12, 30)
    _deliver(fake, _at(12, 12, 30), 2)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=pskr_module.logger.name):
        for when in (_at(12, 14), _at(12, 22)):
            clock.now = when
            acc.check_silence()
        assert _records(caplog, text="no message") == []
        clock.now = _at(12, 22, 30)
        acc.check_silence()
    warnings = _records(caplog, logging.WARNING)
    assert len(warnings) == 1
    assert "2026-12-22T12:12:30+00:00" in warnings[0].getMessage()


def test_silence_warning_when_no_message_ever_arrived(tmp_path, caplog):
    """AC3: a collector that never received anything is reported too."""
    clock = _FakeClock(_at(12))
    acc, fake = _connected_acc(tmp_path, clock)
    with caplog.at_level(logging.INFO, logger=pskr_module.logger.name):
        clock.now = _at(12, 10)
        acc.check_silence()
    warnings = _records(caplog, logging.WARNING)
    assert len(warnings) == 1
    assert "since startup" in warnings[0].getMessage()
    assert TOPIC_ALL in warnings[0].getMessage()


def test_backward_clock_step_rearms_silence_timer(tmp_path, caplog):
    """AC10: a backward clock step re-arms the timers from the new now and
    still names the true last message time."""
    clock = _FakeClock(_at(12))
    acc, fake = _connected_acc(tmp_path, clock)
    _deliver(fake, _at(12))
    with caplog.at_level(logging.INFO, logger=pskr_module.logger.name):
        clock.now = _at(12, 5)
        acc.check_silence()
        clock.now = _at(11)
        acc.check_silence()
        clock.now = _at(11, 9, 59)
        acc.check_silence()
        assert _records(caplog, text="no message") == []
        clock.now = _at(11, 10)
        acc.check_silence()
    warnings = _records(caplog, logging.WARNING)
    assert len(warnings) == 1
    assert "2026-12-22T12:00:00+00:00" in warnings[0].getMessage()
    assert fake.calls == []


def test_reconnect_without_messages_does_not_hide_the_silence_warning(tmp_path, caplog):
    """AC1/AC4: a broker that keeps reconnecting but sends nothing is still
    reported at 10 minutes after the last message; each accepted connect only
    defers the forced restart."""
    clock = _FakeClock(_at(12))
    acc, fake = _connected_acc(tmp_path, clock)
    _deliver(fake, _at(12))
    with caplog.at_level(logging.INFO, logger=pskr_module.logger.name):
        for minute in (5, 10, 15, 20, 25, 30, 35):
            clock.now = _at(12, minute)
            fake.on_connect(fake, None, {}, 0)  # paho's own reconnect, no message
            acc.check_silence()
    silence = _records(caplog, logging.WARNING, "no message since")
    assert len(silence) == 6  # 12:10, 12:15, ... 12:35
    assert all("2026-12-22T12:00:00+00:00" in r.getMessage() for r in silence)
    assert fake.calls == []  # restart deferred: the last connect was moments ago

    caplog.clear()
    with caplog.at_level(logging.INFO, logger=pskr_module.logger.name):
        clock.now = _at(13, 5)  # 30 minutes after the last accepted connect
        acc.check_silence()
    assert len(_records(caplog, logging.WARNING, "restarting the connection")) == 1
    assert fake.calls == ["disconnect", "loop_stop", "connect_async", "loop_start"]


def test_long_silence_restarts_connection_and_resubscribes(tmp_path, caplog):
    """AC4 (ticket scenario 2): 30 minutes of silence restarts the
    connection, logs it, and the fresh connection subscribes again."""
    clock = _FakeClock(_at(12))
    acc, fake = _connected_acc(tmp_path, clock)
    _deliver(fake, _at(12))
    with caplog.at_level(logging.INFO, logger=pskr_module.logger.name):
        clock.now = _at(12, 30)
        acc.check_silence()
    warnings = _records(caplog, logging.WARNING)
    assert len(warnings) == 1
    message = warnings[0].getMessage()
    assert "restarting the connection" in message
    assert TOPIC_ALL in message
    assert "0:30:00" in message
    assert "2026-12-22T12:00:00+00:00" in message
    assert fake.calls == ["disconnect", "loop_stop", "connect_async", "loop_start"]

    fake.on_connect(fake, None, {}, 0)  # the fresh connection's CONNACK
    assert fake.subscriptions == [TOPIC_ALL, TOPIC_ALL]

    caplog.clear()
    with caplog.at_level(logging.INFO, logger=pskr_module.logger.name):
        clock.now = _at(12, 30, 1)
        acc.check_silence()
    assert _records(caplog, logging.WARNING) == []
    assert fake.calls == ["disconnect", "loop_stop", "connect_async", "loop_start"]


def test_deliberate_restart_disconnect_is_not_logged_as_unexpected(tmp_path, caplog, monkeypatch):
    """AC4: the restart's own disconnect is not the 'paho will reconnect'
    warning."""
    acc, fake = _connected_acc(tmp_path, _FakeClock(_at(12)))
    monkeypatch.setattr(acc, "_restarting", True)
    with caplog.at_level(logging.DEBUG, logger=pskr_module.logger.name):
        fake.on_disconnect(fake, None, {}, 0)
    assert _records(caplog, text="paho will reconnect") == []
    assert len(_records(caplog, logging.DEBUG, "silence restart")) == 1


def test_restart_disconnect_callback_during_restart_is_debug(tmp_path, caplog):
    """AC4: a client that fires on_disconnect inside disconnect() (as paho
    does) logs it at DEBUG during the restart, and at WARNING afterwards."""
    clock = _FakeClock(_at(12))
    acc, fake = _connected_acc(tmp_path, clock)

    def disconnect():
        fake.calls.append("disconnect")
        fake.on_disconnect(fake, None, {}, 0)

    fake.disconnect = disconnect
    with caplog.at_level(logging.DEBUG, logger=pskr_module.logger.name):
        clock.now = _at(12, 30)
        acc.check_silence()
        assert _records(caplog, text="paho will reconnect") == []
        fake.on_disconnect(fake, None, {}, 0)
    assert len(_records(caplog, logging.WARNING, "paho will reconnect")) == 1


def test_run_forever_warns_and_restarts_on_silence(tmp_path, caplog):
    """AC5: the run loop drives the watchdog beside the flush timer."""
    clock = _FakeClock(_at(12))
    holder: dict[str, PSKReporterAccumulator] = {}

    def fake_sleep(seconds):
        clock.now = clock.now + dt.timedelta(seconds=seconds)
        if clock.now >= _at(12, 31):
            holder["acc"].request_stop()

    acc, fake = _connected_acc(tmp_path, clock, sleep=fake_sleep, flush_interval_s=120)
    holder["acc"] = acc
    _deliver(fake, _at(12))

    with caplog.at_level(logging.INFO, logger=pskr_module.logger.name):
        assert acc.run_forever() == 0

    silence = _records(caplog, logging.WARNING, "no message since")
    assert len(silence) == 10  # 12:10, 12:12, ... 12:28
    assert all("2026-12-22T12:00:00+00:00" in r.getMessage() for r in silence)
    assert all(TOPIC_ALL in r.getMessage() for r in silence)
    assert len(_records(caplog, logging.WARNING, "restarting the connection")) == 1
    assert fake.calls[:2] == ["connect_async", "loop_start"]
    assert fake.calls.count("connect_async") == 2
    first = fake.calls.index("disconnect")
    assert fake.calls[first : first + 4] == ["disconnect", "loop_stop", "connect_async", "loop_start"]
    assert fake.calls[-2:] == ["disconnect", "loop_stop"]
    assert len(fake.calls) == 8


def test_single_band_silence_watchdog_off_by_default(tmp_path, caplog):
    """AC8: a single band can be legitimately quiet; no watchdog by default."""
    clock = _FakeClock(_at(12))
    acc, fake = _connected_acc(tmp_path, clock, band="20m")
    _deliver(fake, _at(12))
    with caplog.at_level(logging.INFO, logger=pskr_module.logger.name):
        for when in (_at(12, 10), _at(13), _at(13, 55)):
            clock.now = when
            acc.check_silence()
        fake.on_subscribe(fake, None, 1, [128], None)
    assert _records(caplog, logging.WARNING) == []
    assert fake.calls == []
    errors = _records(caplog, logging.ERROR)  # scenario 3 applies to a single band too
    assert len(errors) == 1 and TOPIC_20M in errors[0].getMessage()


def test_single_band_silence_watchdog_on_when_explicit(tmp_path, caplog):
    """AC8: explicit thresholds turn the watchdog on for a single band."""
    clock = _FakeClock(_at(12))
    acc, fake = _connected_acc(
        tmp_path, clock, band="20m", silence_warn_s=600, silence_reconnect_s=1800
    )
    _deliver(fake, _at(12))
    with caplog.at_level(logging.INFO, logger=pskr_module.logger.name):
        clock.now = _at(12, 10)
        acc.check_silence()
        warnings = _records(caplog, logging.WARNING)
        assert len(warnings) == 1 and TOPIC_20M in warnings[0].getMessage()
        assert fake.calls == []
        clock.now = _at(12, 30)
        acc.check_silence()
    assert fake.calls == ["disconnect", "loop_stop", "connect_async", "loop_start"]
    fake.on_connect(fake, None, {}, 0)
    assert fake.subscriptions == [TOPIC_20M, TOPIC_20M]


@pytest.mark.parametrize(
    "warn, reconnect, ok",
    [
        (0, None, False),
        (-600, None, False),
        (None, 0, False),
        (None, -1800, False),
        (1800, 600, False),
        (600, 600, False),
        (None, None, True),
        (600, 1800, True),
        (600, None, True),
        (None, 1800, True),
    ],
)
def test_silence_argument_validation(tmp_path, warn, reconnect, ok):
    """AC9: each threshold is positive or None; warn stays below restart."""
    def build():
        return _acc(tmp_path, _FakeClock(_at(12)), silence_warn_s=warn, silence_reconnect_s=reconnect)

    if ok:
        build()
    else:
        with pytest.raises(ValueError, match="silence_"):
            build()
