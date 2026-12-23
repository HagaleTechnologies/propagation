"""PRO-27 training command tests (AC9-AC11): a small WSPRnet archive and an
OMNI2 cache in a temporary data directory, no network."""
import datetime as dt
import gzip
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))
import train_bundle  # noqa: E402

import propagation.data.spaceweather as spaceweather  # noqa: E402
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


def _write_archive(raw_dir: Path, last_pre_cutoff_day: int, with_late: bool) -> int:
    """Writes raw/wsprspots-2026-01.csv.gz; returns the number of spots before CUTOFF.

    Pre-cutoff spots sit at hh:05, hh:20, hh:35, hh:50, one per 15-minute
    window, so dedup_spots (one row per pair and window) keeps every one and
    the extracted count equals the fixture count."""
    rng = np.random.default_rng(7)
    rows: list[str] = []
    n_pre = 0
    start = dt.datetime(2026, 1, 18, 0, 5, tzinfo=dt.UTC)
    end = dt.datetime(2026, 1, last_pre_cutoff_day + 1, tzinfo=dt.UTC)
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
    with gzip.open(raw_dir / "wsprspots-2026-01.csv.gz", "wt", encoding="ascii") as f:
        f.writelines(rows)
    return n_pre


def _write_omni(cache_dir: Path) -> None:
    template = (FIXTURES / "omni2_sample.dat").read_text().splitlines()[0].split()
    lines = []
    for doy in range(1, 32):
        for hour in range(24):
            fields = list(template)
            fields[0], fields[1], fields[2] = "2026", str(doy), str(hour)
            lines.append(" ".join(fields))
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "omni2_2026.dat").write_text("\n".join(lines) + "\n")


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


def test_train_command_writes_bundle_through_end_date(tmp_path, spies, capsys):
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


def test_trained_through_reflects_data_when_it_ends_early(tmp_path, spies, capsys):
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
