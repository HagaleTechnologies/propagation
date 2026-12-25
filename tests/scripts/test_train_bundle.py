"""PRO-27 training command tests (AC9-AC11): a small WSPRnet archive and an
OMNI2 cache in a temporary data directory, no network."""
import datetime as dt
import gzip
import os
import sys
from pathlib import Path

import httpx
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))
import train_bundle  # noqa: E402

import propagation.data.spaceweather as spaceweather  # noqa: E402
from propagation.features.matrix import SPACEWEATHER_COLUMNS  # noqa: E402
from propagation.models.bundle import ModelBundle  # noqa: E402

FIXTURES = Path(__file__).parent.parent / "fixtures"
CUTOFF = dt.datetime(2026, 1, 21, tzinfo=dt.UTC)
TXS = [("K1JT", "FN20"), ("W7YSB", "DM42"), ("G4ABC", "IO91"), ("JA1XYZ", "PM95")]
RXS = [("W6SZ", "DM14"), ("K7ZTM", "DN41"), ("F5CCC", "JN18"), ("VK2AAA", "QF56")]
LATE_TX = ("ZL1DDD", "RF72")
LATE_RX = ("DL1ABC", "JO31")


def _row(i: int, ts: dt.datetime, tx: tuple[str, str], rx: tuple[str, str], snr: int) -> str:
    # WSPRnet CSV: id, epoch, reporter, reporter grid, snr, MHz, call, grid,
    # dBm, drift, km, azimuth, band code (14 = 20m), version, code
    return (
        f"{i},{int(ts.timestamp())},{rx[0]},{rx[1]},{snr},14.097100,{tx[0]},{tx[1]},"
        f"23,0,3000,90,14,2.6.1,0\n"
    )


def _write_archive(
    raw_dir: Path, last_pre_cutoff_day: int, with_late: bool, *, year: int = 2026, month: int = 1,
) -> int:
    """Writes raw/wsprspots-<year>-<month>.csv.gz; returns the number of spots
    before the day after last_pre_cutoff_day (CUTOFF for the default month).

    Pre-cutoff spots sit at hh:05, hh:20, hh:35, hh:50, one per 15-minute
    window, so dedup_spots (one row per pair and window) keeps every one and
    the extracted count equals the fixture count."""
    assert not with_late or (year, month) == (2026, 1), "late spots are written for 2026-01 only"
    rng = np.random.default_rng(7)
    rows: list[str] = []
    n_pre = 0
    start = dt.datetime(year, month, 18, 0, 5, tzinfo=dt.UTC)
    end = dt.datetime(year, month, last_pre_cutoff_day + 1, tzinfo=dt.UTC)
    ts = start
    while ts < end:
        diurnal = 0.5 + 0.4 * np.sin(2 * np.pi * (ts.hour + ts.minute / 60) / 24)
        for tx in TXS:
            for rx in RXS:
                forced = ts == end - dt.timedelta(minutes=10) and tx == TXS[0] and rx == RXS[0]
                if forced or rng.uniform() < 0.25 * diurnal + 0.05:
                    rows.append(_row(len(rows) + 1, ts, tx, rx, int(rng.integers(-28, 5))))
                    n_pre += 1
        ts += dt.timedelta(minutes=15)
    if with_late:
        ts = CUTOFF + dt.timedelta(minutes=10)
        rows.append(_row(len(rows) + 1, ts, LATE_TX, LATE_RX, -10))
        rows.append(_row(len(rows) + 1, ts, TXS[0], LATE_RX, -12))
        while ts < dt.datetime(2026, 1, 23, tzinfo=dt.UTC):
            for tx in [*TXS, LATE_TX]:
                for rx in [*RXS, LATE_RX]:
                    if (tx, rx) in ((LATE_TX, LATE_RX), (TXS[0], LATE_RX)) and ts == CUTOFF + dt.timedelta(minutes=10):
                        continue
                    if rng.uniform() < 0.3:
                        rows.append(_row(len(rows) + 1, ts, tx, rx, int(rng.integers(-28, 5))))
            ts += dt.timedelta(minutes=15)
    raw_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(raw_dir / f"wsprspots-{year:04d}-{month:02d}.csv.gz", "wt", encoding="ascii") as f:
        f.writelines(rows)
    return n_pre


_TEMPLATE = (FIXTURES / "omni2_sample.dat").read_text().splitlines()[0].split()


def _omni_text() -> str:
    lines = []
    for doy in range(1, 32):
        for hour in range(24):
            fields = list(_TEMPLATE)
            fields[0], fields[1], fields[2] = "2026", str(doy), str(hour)
            lines.append(" ".join(fields))
    return "\n".join(lines) + "\n"


def _write_omni(cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "omni2_2026.dat").write_text(_omni_text())


def _year_text(year: int, real_until: dt.datetime | None = None) -> str:
    """A full OMNI2 year from the fixture's first line; rows at or after
    real_until carry fill values, as NASA pre-allocates year files."""
    start = dt.datetime(year, 1, 1, tzinfo=dt.UTC)
    lines = []
    for i in range((dt.datetime(year + 1, 1, 1, tzinfo=dt.UTC) - start) // dt.timedelta(hours=1)):
        t = start + dt.timedelta(hours=i)
        fields = list(_TEMPLATE)
        fields[0], fields[1], fields[2] = str(year), str(t.timetuple().tm_yday), str(t.hour)
        if real_until is not None and t >= real_until:
            fields[38], fields[50], fields[16], fields[24], fields[40] = "99", "999.9", "999.9", "9999.", "99999"
        lines.append(" ".join(fields))
    return "\n".join(lines) + "\n"


def _stage(cache_dir: Path, year: int, text: str, mtime: dt.datetime) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"omni2_{year}.dat"
    path.write_text(text)
    os.utime(path, (mtime.timestamp(), mtime.timestamp()))
    return path


@pytest.fixture
def omni_calls(monkeypatch):
    """Replaces train_bundle.fetch_omni2_range with a recorder serving the
    January 2026 fixture year; returns the recorded (y0, y1, cache_dir)."""
    calls: list[tuple] = []

    def _fetch(y0, y1, cache_dir):
        calls.append((y0, y1, cache_dir))
        return spaceweather._parse_omni2(_omni_text(), 2026)

    monkeypatch.setattr(train_bundle, "fetch_omni2_range", _fetch)
    return calls


@pytest.fixture
def spies(monkeypatch):
    seen: dict[str, list] = {"uptime": [], "universe": [], "labels": [], "extract": []}

    def _no_network(*a, **k):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(train_bundle, "download_wsprnet_archive", _no_network)
    monkeypatch.setattr(spaceweather.httpx, "get", _no_network)
    monkeypatch.setattr(train_bundle, "_utc_today", lambda: dt.date(2026, 1, 21))

    def _spy(name, real):
        def wrapper(spots, *args, **kwargs):
            seen[name].append(spots["ts"].max())
            return real(spots, *args, **kwargs)
        return wrapper

    monkeypatch.setattr(train_bundle, "build_receiver_uptime", _spy("uptime", train_bundle.build_receiver_uptime))
    monkeypatch.setattr(train_bundle, "build_universe", _spy("universe", train_bundle.build_universe))
    monkeypatch.setattr(train_bundle, "build_labels", _spy("labels", train_bundle.build_labels))
    real_extract = train_bundle.extract_wsprnet_bands

    def _extract(*args, **kwargs):
        seen["extract"].append(args)
        return real_extract(*args, **kwargs)

    monkeypatch.setattr(train_bundle, "extract_wsprnet_bands", _extract)
    return seen


def _argv(data_dir: Path, *extra: str, horizons=("0", "3"), end="2026-01-20") -> list[str]:
    return [
        "--bands", "20m", "--horizons", *horizons, "--train-months", "2026-01",
        "--train-end", end, "--data-dir", str(data_dir), *extra,
    ]


def test_train_command_writes_bundle_through_end_date(tmp_path, spies, omni_calls, capsys):
    data_dir = tmp_path / "data"
    n_pre = _write_archive(data_dir / "raw", last_pre_cutoff_day=20, with_late=True)
    _write_omni(data_dir / "cache")

    assert train_bundle.main(_argv(data_dir)) == 0

    out = capsys.readouterr().out
    dest = data_dir / "bundles" / "gbt-2026.01.21"  # default version = UTC run date
    assert dest.is_dir()
    assert f"Wrote bundle {dest}" in out
    bundle = ModelBundle.load(dest)
    assert bundle.model_ref == {"id": "gbt", "version": "2026.01.21", "trained_through": "2026-01-20"}
    assert bundle.trained_through == dt.date(2026, 1, 20)
    assert bundle.horizons_s == [0, 10800]
    assert bundle.sources == ["omni2", "wsprnet"]
    assert bundle.bands == ["20m"]
    assert bundle.training["requested_end_date"] == "2026-01-20"
    assert bundle.training["n_spots_by_source"] == {"wsprnet": n_pre}
    table = bundle.confidence.table
    assert table["n_labels"].sum() == bundle.training["n_label_rows"]
    assert table.filter(table["tx_field"] == "RF").height == 0
    assert table.filter(table["rx_field"] == "JO").height == 0
    for name in ("uptime", "universe", "labels"):
        assert spies[name], f"{name} never called"
        assert all(ts < CUTOFF for ts in spies[name]), name


def test_trained_through_reflects_data_when_it_ends_early(tmp_path, spies, omni_calls, capsys):
    data_dir = tmp_path / "data"
    _write_archive(data_dir / "raw", last_pre_cutoff_day=19, with_late=False)
    _write_omni(data_dir / "cache")

    assert train_bundle.main(_argv(data_dir, horizons=("0",))) == 0

    out = capsys.readouterr().out
    bundle = ModelBundle.load(data_dir / "bundles" / "gbt-2026.01.21")
    assert bundle.trained_through == dt.date(2026, 1, 19)
    assert bundle.training["requested_end_date"] == "2026-01-20"
    assert bundle.horizons_s == [0]
    assert (
        "Note: the latest training data is 2026-01-19, before --train-end 2026-01-20; "
        "the bundle records trained_through 2026-01-19."
    ) in out


@pytest.mark.parametrize(
    "argv",
    [
        ["--bands", "20m", "--horizons", "0", "--train-months", "2026-02", "--train-end", "2026-01-20"],
        ["--bands", "20m", "--horizons", "25", "--train-months", "2026-01", "--train-end", "2026-01-20"],
        ["--bands", "20m", "--horizons", "-1", "--train-months", "2026-01", "--train-end", "2026-01-20"],
        ["--bands", "20m", "--horizons", "0.0001", "--train-months", "2026-01", "--train-end", "2026-01-20"],
        ["--bands", "20m", "--horizons", "0", "0", "--train-months", "2026-01", "--train-end", "2026-01-20"],
        ["--bands", "2m", "--horizons", "0", "--train-months", "2026-01", "--train-end", "2026-01-20"],
        ["--bands", "20m", "--horizons", "0", "--train-months", "2026-01", "--train-end", "2026-01-20",
         "--version", "a/b"],
    ],
    ids=["month-after-end", "horizon-25", "horizon-negative", "horizon-fraction", "horizon-repeated",
         "band-2m", "bad-version"],
)
def test_usage_errors_exit_2(tmp_path, spies, capsys, argv):
    data_dir = tmp_path / "data"
    assert train_bundle.main([*argv, "--data-dir", str(data_dir)]) == 2
    err = capsys.readouterr().err
    assert any(line.startswith("Error: ") for line in err.splitlines()), err
    assert not (data_dir / "bundles").exists()
    assert spies["extract"] == []


def test_existing_destination_is_refused(tmp_path, spies, capsys):
    data_dir = tmp_path / "data"
    dest = data_dir / "bundles" / "gbt-2026.01.21"
    dest.mkdir(parents=True)
    (dest / "keep.txt").write_text("keep")
    assert train_bundle.main(_argv(data_dir, horizons=("0",))) == 2
    err = capsys.readouterr().err
    assert f"Error: {dest} already exists. Pass --version to write a new bundle." in err
    assert [p.name for p in dest.iterdir()] == ["keep.txt"]
    assert (dest / "keep.txt").read_text() == "keep"
    assert spies["extract"] == []


# --- PRO-42: lead-in year, unfinished-year refresh, null shares (ADR 0014) ---


def test_train_command_reads_the_previous_year_and_records_null_shares(tmp_path, spies, omni_calls, capsys):
    data_dir = tmp_path / "data"
    _write_archive(data_dir / "raw", last_pre_cutoff_day=20, with_late=True)

    assert train_bundle.main(_argv(data_dir)) == 0

    assert omni_calls == [(2025, 2026, data_dir / "cache")]
    out = capsys.readouterr().out
    lines = [ln for ln in out.splitlines() if ln.startswith("space weather null share, ")]
    assert len(lines) == 2
    assert lines[0].startswith("space weather null share, train h=0h, ")
    assert lines[1].startswith("space weather null share, train h=3h, ")
    for line in lines:
        assert all(f"{col} " in line for col in SPACEWEATHER_COLUMNS), line
    training = ModelBundle.load(data_dir / "bundles" / "gbt-2026.01.21").training
    sw = training["space_weather"]
    assert sw["omni2_years"] == [2025, 2026]
    assert [(m["matrix"], m["horizon_hours"]) for m in sw["matrices"]] == [("train", 0.0), ("train", 3.0)]
    for m in sw["matrices"]:
        assert m["rows"] == training["n_label_rows"]
        assert list(m["null_share"]) == SPACEWEATHER_COLUMNS
        assert all(isinstance(v, float) and 0.0 <= v <= 1.0 for v in m["null_share"].values())
    assert f"kp_now {sw['matrices'][0]['null_share']['kp_now']:.2%}," in lines[0]


def _december_run(tmp_path, monkeypatch, get):
    """A 2026-12 bundle trained through 2026-12-20 with omni2_2025.dat final
    and omni2_2026.dat downloaded on 2026-10-15 (fill values after it)."""
    data_dir = tmp_path / "data"
    _write_archive(data_dir / "raw", last_pre_cutoff_day=20, with_late=False, year=2026, month=12)
    cache = data_dir / "cache"
    _stage(cache, 2025, _year_text(2025), dt.datetime(2026, 6, 1, tzinfo=dt.UTC))
    stale = _stage(
        cache, 2026, _year_text(2026, real_until=dt.datetime(2026, 10, 15, tzinfo=dt.UTC)),
        dt.datetime(2026, 10, 15, tzinfo=dt.UTC),
    )
    monkeypatch.setattr(train_bundle, "_utc_today", lambda: dt.date(2026, 12, 21))
    monkeypatch.setattr(spaceweather.httpx, "get", get)
    argv = [
        "--bands", "20m", "--horizons", "0", "--train-months", "2026-12",
        "--train-end", "2026-12-20", "--data-dir", str(data_dir),
    ]
    code = train_bundle.main(argv)
    return code, data_dir, stale


class _Resp:
    def __init__(self, text: str):
        self.text = text
        self.status_code = 200

    def raise_for_status(self):
        pass


def test_train_command_downloads_an_unfinished_year_again(tmp_path, spies, monkeypatch, capsys):
    url_2026 = spaceweather.OMNI2_URL.format(year=2026)
    served = _year_text(2026)
    urls: list[str] = []

    def _get(url, **kwargs):
        urls.append(url)
        if url != url_2026:
            raise AssertionError(f"unexpected download {url}")
        return _Resp(served)

    code, data_dir, stale = _december_run(tmp_path, monkeypatch, _get)

    assert code == 0
    assert urls == [url_2026]
    assert stale.read_text() == served
    out = capsys.readouterr().out
    assert "downloading omni2_2026.dat again (cached copy from 2026-10-15;" in out
    bundle = ModelBundle.load(data_dir / "bundles" / "gbt-2026.12.21")
    assert bundle.training["space_weather"]["omni2_years"] == [2025, 2026]
    assert bundle.training["space_weather"]["matrices"][0]["null_share"]["kp_now"] == 0.0


def test_train_command_keeps_a_stale_year_offline_and_records_the_nulls(tmp_path, spies, monkeypatch, capsys):
    def _offline(url, **kwargs):
        raise httpx.ConnectError("offline")

    code, data_dir, _ = _december_run(tmp_path, monkeypatch, _offline)

    assert code == 0
    captured = capsys.readouterr()
    assert "Warning: could not download omni2_2026.dat (ConnectError:" in captured.err
    bundle = ModelBundle.load(data_dir / "bundles" / "gbt-2026.12.21")
    assert bundle.training["space_weather"]["matrices"][0]["null_share"]["kp_now"] == 1.0
