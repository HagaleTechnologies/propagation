import gzip as _gzip_mod
import io as _io_mod
import sys
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import httpx
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))
from eval_m3 import (  # noqa: E402
    BAND_GROUPS,
    RbnArchiveError,
    _acceptance_wsprnet_loader,
    _band_group,
    _build_rbn_spots_for_month,
    _download_rbn_month,
    _merge_band_spots,
    _rbn_month_archive_paths,
    enforce_blocked_cv_gap,
    write_band_group_reports,
)
from propagation.data.rbn import download_rbn_archive as real_download_rbn_archive  # noqa: E402
from propagation.data.schema import SPOT_SCHEMA  # noqa: E402
from propagation.data.wsprnet import download_wsprnet_archive as real_download_wsprnet_archive  # noqa: E402

RBN_FIXTURE = Path(__file__).parent.parent / "fixtures" / "rbn_sample.csv"

_FAKE_LOCATIONS = {
    "BD8CS": (39.9, 116.4), "BY8DX": (31.2, 121.5), "W1NT": (41.5, -71.3),
    "K9EI": (41.6, -87.0), "TI7W": (10.0, -84.0), "ND7K": (36.0, -112.0),
    "N4KS": (33.0, -84.0), "KM3T": (39.0, -76.0),
}


def _fake_resolver(call: str):
    return _FAKE_LOCATIONS.get(call)


def test_band_group_maps_every_band_to_exactly_one_group():
    from propagation.features.history import BAND_ORDER
    seen = set()
    for band in BAND_ORDER:
        group = _band_group(band)
        assert group in BAND_GROUPS
        assert band in BAND_GROUPS[group]
        seen.add(band)
    assert seen == set(BAND_ORDER)


def test_band_group_rejects_unknown_band():
    with pytest.raises(ValueError, match="not in any BAND_GROUPS"):
        _band_group("999m")


def _labels_at(*hours_from_epoch):
    epoch = datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc)
    ts = [epoch + timedelta(hours=h) for h in hours_from_epoch]
    return pl.DataFrame({"window_start": ts}, schema_overrides={"window_start": pl.Datetime("us", "UTC")})


def test_enforce_blocked_cv_gap_scales_with_max_horizon():
    # max_horizon_hours=24 -> required gap = max(48, 24+24) = 48 (floor);
    # max_horizon_hours=30 -> required gap = max(48, 30+24) = 54, so an
    # exactly-48h gap that passed at horizon<=24 must now fail.
    train_labels = _labels_at(0)
    eval_labels = _labels_at(48)
    enforce_blocked_cv_gap(train_labels, eval_labels, max_horizon_hours=24.0)  # must not raise
    with pytest.raises(ValueError, match="blocked-CV gap violation"):
        enforce_blocked_cv_gap(train_labels, eval_labels, max_horizon_hours=30.0)


class ConstantModel:
    def __init__(self, p):
        self._p = p

    def predict(self, labels):
        return labels.with_columns(pl.lit(self._p).cast(pl.Float64).alias("p_open"))


def test_write_band_group_reports_writes_one_table_per_group(tmp_path):
    ts = datetime(2026, 6, 15, 6, 0, tzinfo=timezone.utc)
    labels = pl.DataFrame({
        "window_start": [ts, ts, ts],
        "tx_field": ["EM", "EM", "EM"], "rx_field": ["PM", "PM", "PM"],
        "band": ["20m", "160m", "6m"], "open": [1, 0, 1],
    }, schema_overrides={"window_start": pl.Datetime("us", "UTC")})
    models = {"climatology": ConstantModel(0.7), "p533": ConstantModel(0.6), "gbt": ConstantModel(0.5)}
    results = write_band_group_reports(models, labels, horizon_hours=0.0, out_dir=tmp_path)
    assert set(results) == {"low", "mid", "high"}
    for group in ("low", "mid", "high"):
        table = (tmp_path / group / "h0" / "headline_table.csv").read_text()
        assert table.count("\n") == 4  # header + 3 model rows


def _spot_row(band: str, **overrides) -> dict:
    row = dict.fromkeys(SPOT_SCHEMA)
    row["band"] = band
    row.update(overrides)
    return row


def test_merge_band_spots_concats_matching_band():
    base = pl.DataFrame([_spot_row("20m", source="wsprnet")], schema=SPOT_SCHEMA)
    extra = pl.DataFrame(
        [_spot_row("20m", source="rbn"), _spot_row("40m", source="rbn")], schema=SPOT_SCHEMA
    )
    merged = _merge_band_spots(base, extra, band="20m")
    assert merged.height == 2
    assert set(merged["source"].to_list()) == {"wsprnet", "rbn"}


def test_merge_band_spots_no_matching_band_is_noop():
    base = pl.DataFrame([_spot_row("20m", source="wsprnet")], schema=SPOT_SCHEMA)
    extra = pl.DataFrame([_spot_row("40m", source="rbn")], schema=SPOT_SCHEMA)
    merged = _merge_band_spots(base, extra, band="20m")
    assert merged.height == 1


def test_merge_band_spots_none_or_empty_extra_is_noop():
    base = pl.DataFrame([_spot_row("20m", source="wsprnet")], schema=SPOT_SCHEMA)
    assert _merge_band_spots(base, None, band="20m").height == 1
    assert _merge_band_spots(base, pl.DataFrame(schema=SPOT_SCHEMA), band="20m").height == 1


def test_rbn_month_archive_paths_covers_every_day(tmp_path):
    entries = _rbn_month_archive_paths("2024-02", tmp_path)  # 2024 is a leap year
    assert len(entries) == 29
    assert entries[0] == (date(2024, 2, 1), tmp_path / "rbn-20240201.zip")
    assert entries[-1] == (date(2024, 2, 29), tmp_path / "rbn-20240229.zip")


def test_download_rbn_month_skips_files_that_already_exist(tmp_path, monkeypatch):
    import eval_m3

    def _boom(*a, **kw):
        raise AssertionError("download_rbn_archive should not be called for an existing file")

    monkeypatch.setattr(eval_m3, "download_rbn_archive", _boom)
    for _date, p in _rbn_month_archive_paths("2024-05", tmp_path):
        with zipfile.ZipFile(p, "w"):
            pass
    result = _download_rbn_month("2024-05", tmp_path)
    assert len(result.paths) == 31  # May has 31 days
    assert all(p.exists() for p in result.paths)
    assert result.skipped == []


def _not_found(*_args, **_kwargs):
    req = httpx.Request("GET", "https://example.invalid")
    resp = httpx.Response(404, request=req)
    raise httpx.HTTPStatusError("not found", request=req, response=resp)


def test_download_rbn_month_skips_a_day_with_no_archive_rather_than_aborting(tmp_path, monkeypatch):
    import eval_m3

    monkeypatch.setattr(eval_m3, "download_rbn_archive", _not_found)
    result = _download_rbn_month("2024-01", tmp_path)
    assert result.paths == []  # every day 404s -- skipped, not raised
    assert result.skipped == [date(2024, 1, d) for d in range(1, 32)]


def test_build_rbn_spots_for_month_aggregates_across_days_and_filters_band(tmp_path, monkeypatch):
    import eval_m3

    for day in (1, 2):
        zip_path = tmp_path / f"rbn-202401{day:02d}.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr(f"202401{day:02d}.csv", RBN_FIXTURE.read_text())
    monkeypatch.setattr(eval_m3, "download_rbn_archive", _not_found)  # remaining days 404

    spots = _build_rbn_spots_for_month("2024-01", ["20m"], tmp_path, resolve_location=_fake_resolver)
    # 4 qualifying 20m spots per day per test_rbn.py's fixture-derived count, x 2 days
    assert spots.height == 8
    assert set(spots["band"].unique().to_list()) == {"20m"}
    assert set(spots["source"].unique().to_list()) == {"rbn"}


def test_build_rbn_spots_for_month_empty_when_no_archives_available(tmp_path, monkeypatch):
    import eval_m3

    monkeypatch.setattr(eval_m3, "download_rbn_archive", _not_found)
    spots = _build_rbn_spots_for_month("2024-01", ["20m"], tmp_path, resolve_location=_fake_resolver)
    assert spots.height == 0
    assert spots.schema == pl.DataFrame(schema=SPOT_SCHEMA).schema


# ---------------------------------------------------------------------------
# PRO-45: only a 404 skips an RBN day; anything else fails naming the day
# ---------------------------------------------------------------------------


def _small_zip() -> bytes:
    buf = _io_mod.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("day.csv", "")
    return buf.getvalue()


class _DroppingStream(httpx.SyncByteStream):
    """Yields `head`, then the connection drops."""

    def __init__(self, head: bytes):
        self._head = head

    def __iter__(self):
        yield self._head
        raise httpx.ReadError("connection dropped")


def _rbn_mock(monkeypatch, bad_day: str, bad_response):
    """Route eval_m3's RBN downloads through MockTransport. `bad_day` (the
    last URL segment, e.g. "20240511.zip") gets `bad_response()`; every other
    day gets a small valid zip. Returns the list of requested segments."""
    import eval_m3

    requested = []
    body = _small_zip()

    def handler(request):
        segment = request.url.path.rsplit("/", 1)[-1]
        requested.append(segment)
        if segment == bad_day:
            return bad_response()
        return httpx.Response(200, content=body)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(
        eval_m3, "download_rbn_archive", lambda d, p: real_download_rbn_archive(d, p, client=client)
    )
    return requested


@pytest.mark.parametrize("status", [403, 429, 500, 503])
def test_download_rbn_month_fails_naming_the_day_on_a_non_404_status(tmp_path, monkeypatch, status):
    headers = {"Retry-After": "120"} if status == 503 else {}
    requested = _rbn_mock(
        monkeypatch, "20240511.zip", lambda: httpx.Response(status, headers=headers, content=b"busy")
    )
    with pytest.raises(RbnArchiveError) as excinfo:
        _download_rbn_month("2024-05", tmp_path)
    message = str(excinfo.value)
    assert "2024-05-11" in message
    assert str(status) in message
    if status == 503:
        assert "Retry-After: 120" in message
    assert isinstance(excinfo.value.__cause__, httpx.HTTPStatusError)
    for day in range(1, 11):
        assert (tmp_path / f"rbn-202405{day:02d}.zip").exists()
    assert not (tmp_path / "rbn-20240511.zip").exists()
    assert requested[-1] == "20240511.zip"
    assert len(requested) == 11  # no request for days 12 to 31


def test_download_rbn_month_fails_naming_the_day_on_a_dropped_connection(tmp_path, monkeypatch):
    _rbn_mock(
        monkeypatch, "20240511.zip",
        lambda: httpx.Response(200, stream=_DroppingStream(b"x" * (1024 * 1024))),
    )
    with pytest.raises(RbnArchiveError) as excinfo:
        _download_rbn_month("2024-05", tmp_path)
    assert "2024-05-11" in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, httpx.ReadError)
    assert not (tmp_path / "rbn-20240511.zip").exists()
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []


def test_download_rbn_month_skips_and_records_a_day_the_archive_lacks(tmp_path, monkeypatch):
    _rbn_mock(monkeypatch, "20240512.zip", lambda: httpx.Response(404, content=b"not found"))
    result = _download_rbn_month("2024-05", tmp_path)
    assert result.skipped == [date(2024, 5, 12)]
    assert len(result.paths) == 30
    assert tmp_path / "rbn-20240512.zip" not in result.paths


def test_build_rbn_spots_for_month_records_skipped_days(tmp_path, monkeypatch):
    import eval_m3

    for day in (1, 2):
        zip_path = tmp_path / f"rbn-202401{day:02d}.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr(f"202401{day:02d}.csv", RBN_FIXTURE.read_text())
    monkeypatch.setattr(eval_m3, "download_rbn_archive", _not_found)  # remaining days 404

    skipped: list[date] = []
    spots = _build_rbn_spots_for_month(
        "2024-01", ["20m"], tmp_path, resolve_location=_fake_resolver, skipped=skipped
    )
    assert skipped == [date(2024, 1, d) for d in range(3, 32)]
    assert spots.height == 8


def test_build_rbn_spots_for_month_keeps_skipped_days_when_a_later_day_fails(tmp_path, monkeypatch):
    import eval_m3

    def fake_download(day, path):
        if day == date(2024, 5, 12):
            _not_found()
        if day == date(2024, 5, 20):
            req = httpx.Request("GET", "https://example.invalid")
            raise httpx.HTTPStatusError("busy", request=req, response=httpx.Response(503, request=req))
        with zipfile.ZipFile(path, "w"):
            pass

    monkeypatch.setattr(eval_m3, "download_rbn_archive", fake_download)
    skipped: list[date] = []
    with pytest.raises(RbnArchiveError, match="2024-05-20"):
        _build_rbn_spots_for_month(
            "2024-05", ["20m"], tmp_path, resolve_location=_fake_resolver, skipped=skipped
        )
    assert skipped == [date(2024, 5, 12)]


def test_acceptance_wsprnet_loader_redownloads_after_an_interrupted_download(tmp_path, monkeypatch):
    import eval_m3

    body = _gzip_mod.compress((Path(__file__).parent.parent / "fixtures" / "wspr_sample.csv").read_bytes())
    calls = []

    def handler(request):
        calls.append(str(request.url))
        if len(calls) == 1:
            return httpx.Response(200, stream=_DroppingStream(body[: len(body) // 2]))
        return httpx.Response(200, content=body)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(
        eval_m3, "download_wsprnet_archive",
        lambda y, m, p: real_download_wsprnet_archive(y, m, p, client=client),
    )
    raw = tmp_path / "raw"
    loader = _acceptance_wsprnet_loader(raw)
    with pytest.raises(httpx.ReadError):
        loader("2024-05", "20m")
    assert not (raw / "wsprspots-2024-05.csv.gz").exists()

    spots = loader("2024-05", "20m")
    assert spots.height > 0
    assert len(calls) == 2


# ---------------------------------------------------------------------------
# PRO-10 acceptance mode (public M2 gate + optional cqdx comparison)
# ---------------------------------------------------------------------------

import argparse  # noqa: E402
import gzip as _gzip  # noqa: E402
import io as _io  # noqa: E402
import json as _json  # noqa: E402

from eval_m3 import (  # noqa: E402
    AcceptanceUsageError,
    build_acceptance_labels,
    eval_cohort_sha256,
    load_cqdx_month,
    load_pskreporter_month,
    run_acceptance,
)

_ACC_TRAIN = ("2026-01",)
_ACC_EVAL = ("2026-03", "2026-04", "2026-05")


def _acc_spot(ts, source, dx="K1BBB", de="W1AAA", dxg="DM79", deg="FN31", band="20m", mode="FT8", snr=-10):
    return {
        "source": source, "ts": ts, "band": band, "mode": mode, "freq_hz": 14074000,
        "dx_call": dx, "de_call": de, "dx_grid": dxg, "de_grid": deg,
        "dx_field": None, "de_field": None, "dx_lat": None, "dx_lon": None,
        "de_lat": None, "de_lon": None, "snr_db": snr, "tx_dbm": None,
    }


def _acc_windows(ym, days=(2, 3)):
    y, m = (int(x) for x in ym.split("-"))
    return [datetime(y, m, day, hour, 5, tzinfo=timezone.utc) for day in days for hour in (0, 4)]


def _acc_month_spots(ym, days=(2, 3)):
    """Three public sources, each with unique transmissions in four 15-min
    windows: two positive cells plus crossed (monitor x evidence) negatives
    per window."""
    rows = []
    for ts in _acc_windows(ym, days):
        rows.append(_acc_spot(ts, "wsprnet", dx="K1BBB", de="W1AAA", dxg="DM79", deg="FN31"))
        rows.append(_acc_spot(ts, "rbn", dx="K4GGG", de="W3FFF", dxg="EM12", deg="EN50"))
        rows.append(_acc_spot(ts, "pskreporter", dx="K7HHH", de="W2EEE", dxg="EM12", deg="FN31"))
    return pl.DataFrame(rows, schema=SPOT_SCHEMA)


def _private_month_spots(ym):
    """cqdx backfill output rows for one month: one unique private training
    transmission, one exact duplicate of a public wsprnet transmission (same
    dedup key, cqdx loses priority), and one private spot whose observation
    falls in a HOLDOUT month (must never reach training)."""
    train_ts = _acc_windows(ym)[0]
    holdout_ts = _acc_windows("2026-03")[0]
    rows = [
        _acc_spot(train_ts, "cqdx", dx="K8JJJ", de="W1AAA", dxg="DM79", deg="FN31"),
        _acc_spot(train_ts, "cqdx", dx="K1BBB", de="W1AAA", dxg="DM79", deg="FN31", snr=-3),
        _acc_spot(holdout_ts, "cqdx", dx="K9KKK", de="W1AAA", dxg="DM79", deg="FN31"),
    ]
    return pl.DataFrame(rows, schema=SPOT_SCHEMA)


def _write_psk_hours(psk_dir, ym):
    psk_dir.mkdir(parents=True, exist_ok=True)
    frame = _acc_month_spots(ym).filter(pl.col("source") == "pskreporter")
    for ts in _acc_windows(ym):
        hour_rows = frame.filter(pl.col("ts").dt.truncate("1h") == ts.replace(minute=0))
        hour_rows.write_parquet(psk_dir / f"pskreporter-{ts:%Y-%m-%dT%H}.parquet")


def _kp_fixture():
    blocks, kps = [], []
    for ym in (*_ACC_TRAIN, *_ACC_EVAL):
        y, m = (int(x) for x in ym.split("-"))
        blocks += [
            datetime(y, m, 2, 0, tzinfo=timezone.utc), datetime(y, m, 2, 3, tzinfo=timezone.utc),
            datetime(y, m, 3, 0, tzinfo=timezone.utc), datetime(y, m, 3, 3, tzinfo=timezone.utc),
        ]
        kps += [6.7, 2.0, 1.0, 1.3]
    return pl.DataFrame(
        {"block_start": blocks, "kp": kps},
        schema_overrides={"block_start": pl.Datetime("us", "UTC")},
    )


def _omni_fixture():
    times = [datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(days=d) for d in range(0, 200, 7)]
    return pl.DataFrame(
        {"time": times, "kp": [2.0] * len(times), "f107": [150.0] * len(times),
         "bz_gsm": [0.0] * len(times), "solar_wind_speed": [400.0] * len(times),
         "dst": [-5.0] * len(times)},
        schema_overrides={"time": pl.Datetime("us", "UTC")},
    )


class FakeModel:
    """Constant or per-row prediction stub with fit() recording its input."""

    model_id = "fake"

    def __init__(self, p_open):
        self._p_open = p_open
        self.fit_input = None

    def fit(self, matrix):
        self.fit_input = matrix
        return self

    def predict(self, cohort):
        if callable(self._p_open):
            ps = [self._p_open(row) for row in cohort.iter_rows(named=True)]
        else:
            ps = [self._p_open] * cohort.height
        return cohort.with_columns(pl.Series("p_open", ps, dtype=pl.Float64))


def _identity_matrix(labels, full_history, omni, horizon_hours):
    return labels


def _acc_args(tmp_path, bands=("20m",), horizons=(0.0,), train=_ACC_TRAIN, eval_months=_ACC_EVAL):
    return argparse.Namespace(
        bands=list(bands), horizons=list(horizons), train_months=list(train),
        eval_months=list(eval_months), data_dir=tmp_path / "data", p533_workers=1,
    )


def _public_loaders(spot_frames):
    """Loaders returning pre-built spot frames, one source each."""
    def loader(source):
        return lambda ym, band: spot_frames[ym].filter(
            (pl.col("source") == source) & (pl.col("band") == band)
        )
    return loader("wsprnet"), loader("rbn"), loader("pskreporter")


def _run_acc(args, *, wspr, rbn, psk, kp=None, omni=None, clim=None, gbt=None, p533=None,
             cqdx_loader=None, labels_builder=build_acceptance_labels,
             matrix_builder=_identity_matrix, stderr=None, rbn_skipped_days=None):
    return run_acceptance(
        args,
        wsprnet_loader=wspr,
        rbn_loader=rbn,
        rbn_skipped_days=rbn_skipped_days,
        pskreporter_loader=psk,
        cqdx_loader=cqdx_loader,
        kp_fetch=kp or (lambda cache_dir: _kp_fixture()),
        omni_fetch=omni or (lambda y0, y1, cache_dir: _omni_fixture()),
        climatology_factory=clim or (lambda: FakeModel(0.5)),
        gbt_factory=gbt or (lambda: FakeModel(lambda row: float(row["open"]))),
        p533_factory=p533 or (lambda: FakeModel(0.6)),
        labels_builder=labels_builder,
        matrix_builder=matrix_builder,
        stderr=stderr if stderr is not None else _io.StringIO(),
    )


def _spot_frames(months):
    return {ym: _acc_month_spots(ym) for ym in months}


def test_public_acceptance_uses_only_public_sources(tmp_path, monkeypatch):
    # R2 client creation must fail loudly if anything in this path touches it
    import builtins

    real_import = builtins.__import__

    def _no_boto(name, *a, **kw):
        if name == "boto3":
            raise AssertionError("acceptance mode must not import boto3 or contact R2")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", _no_boto)

    psk_dir = tmp_path / "inputs" / "pskreporter"
    for ym in (*_ACC_TRAIN, *_ACC_EVAL):
        _write_psk_hours(psk_dir, ym)
    # private parquet sitting BESIDE the public inputs must be ignored
    cqdx_dir = tmp_path / "inputs" / "beside"
    cqdx_dir.mkdir(parents=True)
    _private_month_spots(_ACC_TRAIN[0]).write_parquet(cqdx_dir / "cqdx-2026-01-02.parquet")

    spot_frames = _spot_frames((*_ACC_TRAIN, *_ACC_EVAL))
    wspr, rbn, _ = _public_loaders(spot_frames)
    seen_sources = []

    def spy_labels(spots):
        seen_sources.extend(spots["source"].unique().to_list())
        return build_acceptance_labels(spots)

    args = _acc_args(tmp_path)
    code = _run_acc(
        args, wspr=wspr, rbn=rbn,
        psk=lambda ym, band: load_pskreporter_month(psk_dir, ym, band),
        labels_builder=spy_labels,
    )
    assert code == 0
    assert set(seen_sources) == {"wsprnet", "rbn", "pskreporter"}

    report = _json.loads((tmp_path / "data" / "reports" / "m3" / "acceptance" / "20m" / "public.json").read_text())
    assert report["status"] == "pass" and report["cqdx_comparison"] is None
    assert report["rbn_skipped_days"] == []
    for split in ("train", "eval"):
        assert report["public_spots"][split]["cqdx"] == 0
        for source in ("wsprnet", "rbn", "pskreporter"):
            assert report["public_spots"][split][source] > 0
    assert set(report["eval_labels_by_month"]) == set(_ACC_EVAL)
    assert all(n > 0 for n in report["eval_labels_by_month"].values())
    assert report["eval_cohort_sha256"] == eval_cohort_sha256(
        pl.concat([build_acceptance_labels(spot_frames[ym]) for ym in _ACC_EVAL])
    )
    assert report["storm"]["kp"] == 6.7
    # public GBT (perfect) beats both constant baselines on both metrics
    assert report["scores"]["gbt_public"]["brier"] < report["scores"]["climatology"]["brier"]
    assert report["public_gate"] == "pass"


def test_acceptance_rejects_mislabeled_input(tmp_path):
    psk_dir = tmp_path / "psk"
    for ym in (*_ACC_TRAIN, *_ACC_EVAL):
        _write_psk_hours(psk_dir, ym)
    # a cqdx backfill file renamed into the accumulator's naming, and a
    # pskreporter-named file containing cqdx-source rows
    _private_month_spots(_ACC_TRAIN[0]).write_parquet(psk_dir / "pskreporter-2026-01-02T00.parquet")
    spot_frames = _spot_frames((*_ACC_TRAIN, *_ACC_EVAL))
    wspr, rbn, _ = _public_loaders(spot_frames)
    code = _run_acc(
        _acc_args(tmp_path), wspr=wspr, rbn=rbn,
        psk=lambda ym, band: load_pskreporter_month(psk_dir, ym, band),
    )
    assert code == 2
    report = _json.loads((tmp_path / "data" / "reports" / "m3" / "acceptance" / "20m" / "public.json").read_text())
    assert report["status"] == "unverified"
    assert "refusing mislabeled input" in report["reason"]

    # the cqdx loader rejects public rows just as symmetrically
    mixed = pl.concat(
        [_private_month_spots("2026-01"), _acc_month_spots("2026-01").head(1)], how="vertical_relaxed"
    )
    d = tmp_path / "cqdx"
    d.mkdir()
    mixed.write_parquet(d / "cqdx-2026-01-02.parquet")
    with pytest.raises(ValueError, match="refusing mislabeled input"):
        load_cqdx_month(d, "2026-01", "20m")


def test_public_gate_requires_both_baselines_and_metrics(tmp_path):
    spot_frames = _spot_frames((*_ACC_TRAIN, *_ACC_EVAL))
    wspr, rbn, psk = _public_loaders(spot_frames)
    report_dir = tmp_path / "data" / "reports" / "m3" / "acceptance" / "20m"

    def run(clim_p, gbt_fn, p533_p):
        return _run_acc(
            _acc_args(tmp_path), wspr=wspr, rbn=rbn, psk=psk,
            clim=lambda: FakeModel(clim_p), gbt=lambda: FakeModel(gbt_fn), p533=lambda: FakeModel(p533_p),
        )

    perfect = lambda row: float(row["open"])  # noqa: E731
    inverted = lambda row: 1.0 - float(row["open"])  # noqa: E731

    # baseline: strict win on both metrics -> pass
    assert run(0.5, perfect, 0.6) == 0
    # tie with climatology on both metrics -> fail (strict inequality required)
    assert run(0.5, lambda row: 0.5, 0.6) == 1
    # loss to climatology on both metrics -> fail
    assert run(0.5, inverted, 0.6) == 1
    # beats climatology, loses to P.533 on both metrics -> fail
    assert run(0.3, lambda row: 0.5, 0.9) == 1

    # loss on log-loss alone: near-perfect brier (two confidently wrong
    # open=0 rows) while log-loss blows past both constants
    class TwoConfidentMistakes(FakeModel):
        def predict(self, cohort):
            ps, wrong_seen = [], 0
            for row in cohort.iter_rows(named=True):
                if row["open"] == 0 and wrong_seen < 2:
                    ps.append(1.0 - 1e-12)  # confidently wrong on a closed path
                    wrong_seen += 1
                elif row["open"] == 0:
                    ps.append(0.2)
                else:
                    ps.append(0.999999)
            return cohort.with_columns(pl.Series("p_open", ps, dtype=pl.Float64))

    code = _run_acc(
        _acc_args(tmp_path), wspr=wspr, rbn=rbn, psk=psk,
        clim=lambda: FakeModel(0.9), gbt=lambda: TwoConfidentMistakes(None), p533=lambda: FakeModel(0.8),
    )
    assert code == 1
    report = _json.loads((report_dir / "public.json").read_text())
    assert report["public_gate"] == "fail" and report["status"] == "fail"
    assert report["reason"] and "both Brier and log-loss" in report["reason"]
    assert report["scores"]["gbt_public"]["brier"] < report["scores"]["climatology"]["brier"]
    assert report["scores"]["gbt_public"]["brier"] < report["scores"]["p533"]["brier"]
    assert report["scores"]["gbt_public"]["log_loss"] > report["scores"]["climatology"]["log_loss"]


def test_acceptance_rejects_invalid_holdout(tmp_path):
    spot_frames = _spot_frames((*_ACC_TRAIN, *_ACC_EVAL))
    wspr, rbn, psk = _public_loaders(spot_frames)

    def expect_usage(args, frames=None):
        w, r, p = _public_loaders(frames or spot_frames)
        with pytest.raises(AcceptanceUsageError):
            _run_acc(args, wspr=w, rbn=r, psk=p)

    # wrong band / multiple bands / nonzero horizon
    expect_usage(_acc_args(tmp_path, bands=("40m",)))
    expect_usage(_acc_args(tmp_path, bands=("20m", "10m")))
    expect_usage(_acc_args(tmp_path, horizons=(0.0, 3.0)))
    # fewer than three eval months / repeated months / overlapping splits
    expect_usage(_acc_args(tmp_path, eval_months=("2026-03", "2026-04")))
    expect_usage(_acc_args(tmp_path, eval_months=("2026-03", "2026-03", "2026-04")))
    expect_usage(_acc_args(tmp_path, train=("2026-03",), eval_months=_ACC_EVAL))

    # short gap: train ends late on 2026-03-31, eval starts early on
    # 2026-04-01 -- under the required 48h blocked-CV clearance
    tight_frames = {
        "2026-03": _acc_month_spots("2026-03", days=(31,)),
        "2026-04": _acc_month_spots("2026-04", days=(1,)),
        "2026-05": _acc_month_spots("2026-05"),
        "2026-06": _acc_month_spots("2026-06"),
    }
    train_end = build_acceptance_labels(tight_frames["2026-03"])["window_start"].max()
    eval_start = build_acceptance_labels(tight_frames["2026-04"])["window_start"].min()
    assert (eval_start - train_end).total_seconds() / 3600 < 48
    expect_usage(
        _acc_args(tmp_path, train=("2026-03",), eval_months=("2026-04", "2026-05", "2026-06")),
        tight_frames,
    )

    # no storm: kp fixture without any Kp>=5 block -> invalid holdout, exit 2
    quiet_kp = _kp_fixture().with_columns(pl.lit(1.0).alias("kp"))
    with pytest.raises(AcceptanceUsageError, match="storm"):
        _run_acc(_acc_args(tmp_path), wspr=wspr, rbn=rbn, psk=psk, kp=lambda cd: quiet_kp)

    # empty holdout month: an eval month whose spots produce no labels
    empty_frames = dict(spot_frames)
    empty_frames["2026-04"] = pl.DataFrame(schema=SPOT_SCHEMA)
    w, r, p = _public_loaders(empty_frames)
    code = _run_acc(_acc_args(tmp_path), wspr=w, rbn=r, psk=p)
    assert code == 2
    report = _json.loads((tmp_path / "data" / "reports" / "m3" / "acceptance" / "20m" / "public.json").read_text())
    assert report["status"] == "unverified" and "2026-04" in report["reason"]


def test_cqdx_changes_training_only_and_preserves_public_holdout(tmp_path):
    spot_frames = _spot_frames((*_ACC_TRAIN, *_ACC_EVAL))
    wspr, rbn, psk = _public_loaders(spot_frames)
    cqdx_dir = tmp_path / "cqdx"
    cqdx_dir.mkdir()
    _private_month_spots(_ACC_TRAIN[0]).write_parquet(cqdx_dir / "cqdx-2026-01-02.parquet")

    builder_inputs = []

    def spy_labels(spots):
        builder_inputs.append(spots)
        return build_acceptance_labels(spots)

    class RecordingGBT(FakeModel):
        pass

    public_fit_inputs = []

    def gbt_factory():
        model = RecordingGBT(lambda row: float(row["open"]))
        orig_fit = model.fit

        def fit(matrix):
            public_fit_inputs.append(matrix)
            return orig_fit(matrix)

        model.fit = fit
        return model

    code = _run_acc(
        _acc_args(tmp_path), wspr=wspr, rbn=rbn, psk=psk,
        cqdx_loader=lambda ym, band: load_cqdx_month(cqdx_dir, ym, band),
        labels_builder=spy_labels, gbt=gbt_factory,
    )
    assert code == 0

    # augmented month spots reached the label builder with ONLY unique rows:
    # the public duplicate survived, the cqdx copy dropped, the holdout-month
    # private spot never loaded
    aug_inputs = [f for f in builder_inputs if (f["source"] == "cqdx").any()]
    assert len(aug_inputs) == len(_ACC_TRAIN)
    for frame in aug_inputs:
        dupes = frame.with_columns(pl.col("ts").dt.truncate("15m").alias("_w")).group_by(
            ["dx_call", "de_call", "band", "mode", "_w"]
        ).len().filter(pl.col("len") > 1)
        assert dupes.height == 0
        assert (frame["source"] == "cqdx").sum() == 1

    report = _json.loads((tmp_path / "data" / "reports" / "m3" / "acceptance" / "20m" / "augmented.json").read_text())
    assert report["status"] == "pass"
    # only K8JJJ survives: the K1BBB duplicate loses to the public copy
    # (source priority) and K9KKK lives in a holdout month, never loaded
    assert report["cqdx_comparison"]["training_spots"] == 1
    public = _json.loads((tmp_path / "data" / "reports" / "m3" / "acceptance" / "20m" / "public.json").read_text())
    assert report["eval_cohort_sha256"] == public["eval_cohort_sha256"]
    assert report["public_spots"]["eval"] == public["public_spots"]["eval"]
    assert report["public_gate"] == "pass"
    assert report["cqdx_comparison"]["brier_delta"] <= 0


def test_augmented_gate_uses_paired_unrounded_brier(tmp_path):
    spot_frames = _spot_frames((*_ACC_TRAIN, *_ACC_EVAL))
    wspr, rbn, psk = _public_loaders(spot_frames)
    cqdx_dir = tmp_path / "cqdx"
    cqdx_dir.mkdir()
    _private_month_spots(_ACC_TRAIN[0]).write_parquet(cqdx_dir / "cqdx-2026-01-02.parquet")
    cqdx = lambda ym, band: load_cqdx_month(cqdx_dir, ym, band)  # noqa: E731
    report_dir = tmp_path / "data" / "reports" / "m3" / "acceptance" / "20m"

    # exact tie on the paired cohort -> pass at zero
    same = lambda row: float(row["open"])  # noqa: E731
    code = _run_acc(_acc_args(tmp_path), wspr=wspr, rbn=rbn, psk=psk, cqdx_loader=cqdx, gbt=lambda: FakeModel(same))
    assert code == 0
    report = _json.loads((report_dir / "augmented.json").read_text())
    assert report["cqdx_comparison"]["status"] == "pass"
    assert report["cqdx_comparison"]["brier_delta"] == 0.0

    # positive delta hidden by six-decimal rounding: nudge the augmented arm
    # by +1e-9 per row -- full-precision delta is positive, rounded report
    # shows 0.0, and the gate must still fail
    class TinyWorse(FakeModel):
        def predict(self, cohort):
            # one tick off perfect, inside [0,1]: positive full-precision
            # brier delta that six-decimal rounding displays as 0.0
            ps = [
                (1.0 - 1e-9) if row["open"] == 1 else 1e-9
                for row in cohort.iter_rows(named=True)
            ]
            return cohort.with_columns(pl.Series("p_open", ps, dtype=pl.Float64))

    models = iter([FakeModel(same), TinyWorse(None)])
    code = _run_acc(
        _acc_args(tmp_path), wspr=wspr, rbn=rbn, psk=psk, cqdx_loader=cqdx,
        gbt=lambda: next(models),
    )
    assert code == 1
    report = _json.loads((report_dir / "augmented.json").read_text())
    assert report["cqdx_comparison"]["brier_delta"] == 0.0  # rounding displays 0.0
    assert report["cqdx_comparison"]["status"] == "fail"
    assert report["status"] == "fail"

    # duplicate-only backfill: every private row duplicates a public
    # transmission, so nothing survives dedup -> unverified
    dup_dir = tmp_path / "cqdx-dup"
    dup_dir.mkdir()
    dup_rows = _acc_month_spots(_ACC_TRAIN[0]).with_columns(pl.lit("cqdx").alias("source"))
    dup_rows.write_parquet(dup_dir / "cqdx-2026-01-02.parquet")
    code = _run_acc(
        _acc_args(tmp_path), wspr=wspr, rbn=rbn, psk=psk,
        cqdx_loader=lambda ym, band: load_cqdx_month(dup_dir, ym, band),
    )
    assert code == 2
    report = _json.loads((report_dir / "augmented.json").read_text())
    assert report["cqdx_comparison"]["status"] == "unverified"
    assert report["cqdx_comparison"]["training_spots"] == 0


def test_acceptance_marks_missing_sources_or_predictions_unverified(tmp_path):
    spot_frames = _spot_frames((*_ACC_TRAIN, *_ACC_EVAL))
    wspr, rbn, psk = _public_loaders(spot_frames)
    report_dir = tmp_path / "data" / "reports" / "m3" / "acceptance" / "20m"

    # missing public source: RBN contributes nothing anywhere -> unverified
    no_rbn = lambda ym, band: pl.DataFrame(schema=SPOT_SCHEMA)  # noqa: E731
    code = _run_acc(_acc_args(tmp_path), wspr=wspr, rbn=no_rbn, psk=psk)
    assert code == 2
    report = _json.loads((report_dir / "public.json").read_text())
    assert report["status"] == "unverified"
    assert "RBN" in report["reason"]

    # missing predictions: a baseline that abstains on one row -> unverified
    class Abstainer(FakeModel):
        def predict(self, cohort):
            ps = [None] + [0.6] * (cohort.height - 1)
            return cohort.with_columns(pl.Series("p_open", ps, dtype=pl.Float64))

    code = _run_acc(_acc_args(tmp_path), wspr=wspr, rbn=rbn, psk=psk, p533=lambda: Abstainer(None))
    assert code == 2
    report = _json.loads((report_dir / "public.json").read_text())
    assert report["status"] == "unverified" and "p533" in report["reason"]

    # a GBT dropping one evaluation row entirely -> unverified
    class Dropper(FakeModel):
        def predict(self, cohort):
            return cohort.head(cohort.height - 1).with_columns(
                pl.lit(0.5).cast(pl.Float64).alias("p_open")
            )

    code = _run_acc(_acc_args(tmp_path), wspr=wspr, rbn=rbn, psk=psk, gbt=lambda: Dropper(None))
    assert code == 2
    report = _json.loads((report_dir / "public.json").read_text())
    assert report["status"] == "unverified" and "cover the evaluation cohort" in report["reason"]

    # and the augmented arm abstaining while the public arm passes
    cqdx_dir = tmp_path / "cqdx"
    cqdx_dir.mkdir()
    _private_month_spots(_ACC_TRAIN[0]).write_parquet(cqdx_dir / "cqdx-2026-01-02.parquet")
    perfect = lambda row: float(row["open"])  # noqa: E731
    models = iter([FakeModel(perfect), Abstainer(None)])
    code = _run_acc(
        _acc_args(tmp_path), wspr=wspr, rbn=rbn, psk=psk,
        cqdx_loader=lambda ym, band: load_cqdx_month(cqdx_dir, ym, band),
        gbt=lambda: next(models),
    )
    assert code == 2
    report = _json.loads((report_dir / "augmented.json").read_text())
    assert report["status"] == "unverified" and "gbt_augmented" in report["reason"]


def _setup_default_eval(tmp_path, monkeypatch, horizons=("0",)):
    """Default-mode (sweep) setup shared by the default-eval tests: tiny
    WSPRnet archives, faked models/inputs, optional inputs that must not be
    discovered. Returns (m3 module, data_dir)."""
    import eval_m3 as m3

    data_dir = tmp_path / "data"
    raw = data_dir / "raw"
    raw.mkdir(parents=True)
    # optional inputs sitting under data/ must never be picked up by default
    psk_dir = data_dir / "raw" / "pskreporter"
    _write_psk_hours(psk_dir, "2026-01")
    (data_dir / "cqdx").mkdir()
    _private_month_spots("2026-01").write_parquet(data_dir / "cqdx" / "cqdx-2026-01-02.parquet")

    def _archive(rows, y, mo):
        text = "".join(
            f"1,{int(ts.timestamp())},{de},{deg},{snr},14.097100,{dx},{dxg},30,0,3000,100,14,0.7_r752,0\n"
            for ts, dx, dxg, de, deg, snr in rows
        )
        path = raw / f"wsprspots-{y:04d}-{mo:02d}.csv.gz"
        path.write_bytes(_gzip.compress(text.encode()))
        return path

    jan = datetime(2026, 1, 15, 0, tzinfo=timezone.utc)
    mar = datetime(2026, 3, 15, 0, tzinfo=timezone.utc)
    _archive([(jan, "K1BBB", "DM79", "W1AAA", "FN31", -10)], 2026, 1)
    _archive([(mar, "K1BBB", "DM79", "W1AAA", "FN31", -12)], 2026, 3)

    for forbidden in ("run_acceptance", "load_pskreporter_month", "load_cqdx_month"):
        monkeypatch.setattr(
            m3, forbidden,
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError(f"{forbidden} must not run in default mode")),
        )

    class FakeP533:
        model_id = "p533"

        def predict(self, cohort):
            return cohort.with_columns(pl.lit(0.6).cast(pl.Float64).alias("p_open"))

    class FakeGBT:
        model_id = "gbt"

        def fit(self, matrix):
            return self

        def predict(self, cohort):
            return cohort.with_columns(pl.lit(0.5).cast(pl.Float64).alias("p_open"))

    monkeypatch.setattr(m3, "P533Model", lambda **kw: FakeP533())
    monkeypatch.setattr(m3, "GBTModel", FakeGBT)
    monkeypatch.setattr(m3, "fetch_omni2_range", lambda y0, y1, cache_dir: _omni_fixture())
    monkeypatch.setattr(m3, "ssn_by_month", lambda months, cache_dir: {})

    argv = [
        "eval_m3.py", "--bands", "20m", "--horizons", *horizons,
        "--train-months", "2026-01", "--eval-months", "2026-03",
        "--data-dir", str(data_dir),
    ]
    monkeypatch.setattr("sys.argv", argv)
    return m3, data_dir


def test_default_eval_preserves_existing_reports_and_does_not_discover_optional_inputs(tmp_path, monkeypatch):
    import contextlib

    m3, data_dir = _setup_default_eval(tmp_path, monkeypatch)
    out = _io.StringIO()
    with contextlib.redirect_stdout(out):
        m3.main()

    table = data_dir / "reports" / "m3" / "mid" / "h0" / "headline_table.csv"
    assert table.exists()
    assert not (data_dir / "reports" / "m3" / "acceptance").exists()
    assert "wrote" in out.getvalue()


def test_default_eval_writes_one_comparison_across_bands_and_horizons(tmp_path, monkeypatch):
    import contextlib

    m3, data_dir = _setup_default_eval(tmp_path, monkeypatch, horizons=("0", "3"))
    out = _io.StringIO()
    with pytest.warns(UserWarning, match="fewer than 14"), contextlib.redirect_stdout(out):
        m3.main()

    report_dir = data_dir / "reports" / "m3"
    assert (report_dir / "comparison_table.csv").exists()
    payload = _json.loads((report_dir / "comparison.json").read_text())
    assert payload["label"] == "m3"
    slice_horizons = {r["horizon_hours"] for r in payload["rows"] if r["scope"] == "slice"}
    assert slice_horizons == {0.0, 3.0}
    assert payload["adoption"] is not None
    assert "Adoption rule" in out.getvalue()
    for h in ("h0", "h3"):
        assert (report_dir / "mid" / h / "headline_table.csv").read_text().count("\n") == 4


def test_write_band_group_reports_collects_one_summary_per_group(tmp_path):
    ts = datetime(2026, 6, 15, 6, 0, tzinfo=timezone.utc)
    labels = pl.DataFrame({
        "window_start": [ts, ts, ts],
        "tx_field": ["EM", "EM", "EM"], "rx_field": ["PM", "PM", "PM"],
        "band": ["20m", "160m", "6m"], "open": [1, 0, 1],
    }, schema_overrides={"window_start": pl.Datetime("us", "UTC")})
    models = {"climatology": ConstantModel(0.7), "p533": ConstantModel(0.6), "gbt": ConstantModel(0.5)}
    summaries = []
    write_band_group_reports(models, labels, horizon_hours=0.0, out_dir=tmp_path, summaries=summaries)
    assert len(summaries) == 3
    assert sorted(b for s in summaries for b in s.slices["band"].to_list()) == ["160m", "20m", "6m"]
    assert all(s.slices["horizon_hours"].to_list() == [0.0] for s in summaries)
    for group in ("low", "mid", "high"):
        table = (tmp_path / group / "h0" / "headline_table.csv").read_text()
        assert table.count("\n") == 4


def test_acceptance_loader_normalizes_legacy_pskreporter_dtypes(tmp_path):
    # older accumulator output: ms-precision timestamps, Int32 freq/snr --
    # compatible legacy dtypes the acceptance loader must normalize
    psk_dir = tmp_path / "legacy"
    psk_dir.mkdir()
    frame = _acc_month_spots("2026-01").filter(pl.col("source") == "pskreporter")
    legacy = frame.with_columns(
        pl.col("ts").dt.epoch("ms").cast(pl.Datetime("ms", "UTC")).alias("ts"),
        pl.col("freq_hz").cast(pl.Int32), pl.col("snr_db").cast(pl.Int32),
        pl.col("band").str.to_uppercase(), pl.col("mode").str.to_lowercase(),
    )
    legacy.write_parquet(psk_dir / "pskreporter-2026-01-02T00.parquet")
    loaded = load_pskreporter_month(psk_dir, "2026-01", "20m")
    assert loaded.height == frame.height
    assert loaded.schema == pl.DataFrame(schema=SPOT_SCHEMA).schema
    assert set(loaded["band"].unique().to_list()) == {"20m"}
    assert set(loaded["mode"].unique().to_list()) == {"FT8"}

    # a file MISSING shared-schema columns is not a compatible legacy shape
    broken_dir = tmp_path / "broken"
    broken_dir.mkdir()
    frame.drop("dx_field", "de_field").write_parquet(broken_dir / "pskreporter-2026-01-02T00.parquet")
    with pytest.raises(ValueError, match="missing shared-schema columns"):
        load_pskreporter_month(broken_dir, "2026-01", "20m")


# ---------------------------------------------------------------------------
# PRO-45: the acceptance report lists skipped RBN days; an RBN download error
# is unverified
# ---------------------------------------------------------------------------


def test_acceptance_report_lists_skipped_rbn_days(tmp_path):
    spot_frames = _spot_frames((*_ACC_TRAIN, *_ACC_EVAL))
    wspr, rbn_base, psk = _public_loaders(spot_frames)
    cqdx_dir = tmp_path / "cqdx"
    cqdx_dir.mkdir()
    _private_month_spots(_ACC_TRAIN[0]).write_parquet(cqdx_dir / "cqdx-2026-01-02.parquet")
    skipped: list[date] = []

    def rbn(ym, band):
        if ym == "2026-03":
            skipped.append(date(2026, 3, 12))
        return rbn_base(ym, band)

    code = _run_acc(
        _acc_args(tmp_path), wspr=wspr, rbn=rbn, psk=psk,
        cqdx_loader=lambda ym, band: load_cqdx_month(cqdx_dir, ym, band),
        rbn_skipped_days=skipped,
    )
    assert code == 0
    report_dir = tmp_path / "data" / "reports" / "m3" / "acceptance" / "20m"
    public = _json.loads((report_dir / "public.json").read_text())
    augmented = _json.loads((report_dir / "augmented.json").read_text())
    assert public["rbn_skipped_days"] == ["2026-03-12"]
    assert augmented["rbn_skipped_days"] == ["2026-03-12"]


def test_acceptance_rbn_download_failure_is_unverified_and_names_the_day(tmp_path):
    spot_frames = _spot_frames((*_ACC_TRAIN, *_ACC_EVAL))
    wspr, rbn_base, psk = _public_loaders(spot_frames)
    skipped: list[date] = []

    def rbn(ym, band):
        if ym == "2026-01":
            skipped.append(date(2026, 1, 5))
        if ym == "2026-03":
            raise RbnArchiveError(
                "RBN archive for 2026-03-11 answered HTTP 503 Service Unavailable "
                "(https://data.reversebeacon.net/rbn_history/20260311.zip)"
            )
        return rbn_base(ym, band)

    code = _run_acc(_acc_args(tmp_path), wspr=wspr, rbn=rbn, psk=psk, rbn_skipped_days=skipped)
    assert code == 2
    report = _json.loads((tmp_path / "data" / "reports" / "m3" / "acceptance" / "20m" / "public.json").read_text())
    assert report["status"] == "unverified"
    assert report["reason"].startswith("Public input download failed: ")
    assert "2026-03-11" in report["reason"]
    assert report["rbn_skipped_days"] == ["2026-01-05"]


def test_acceptance_main_passes_the_rbn_loaders_skipped_days_to_the_report(tmp_path, monkeypatch):
    import eval_m3

    monkeypatch.setattr(eval_m3, "download_rbn_archive", _not_found)
    seen = {}

    def fake_run_acceptance(args, **kw):
        kw["rbn_loader"]("2024-05", "20m")
        seen["skipped"] = list(kw["rbn_skipped_days"])
        return 0

    monkeypatch.setattr(eval_m3, "run_acceptance", fake_run_acceptance)
    monkeypatch.setattr("sys.argv", [
        "eval_m3.py", "--bands", "20m", "--horizons", "0",
        "--train-months", "2024-04", "--eval-months", "2024-05",
        "--data-dir", str(tmp_path), "--acceptance-pskreporter-dir", str(tmp_path / "psk"),
    ])
    with pytest.raises(SystemExit) as excinfo:
        eval_m3.main()
    assert excinfo.value.code == 0
    assert seen["skipped"] == [date(2024, 5, d) for d in range(1, 32)]


def test_default_eval_with_rbn_fails_naming_the_day_on_a_server_error(tmp_path, monkeypatch):
    m3, _data_dir = _setup_default_eval(tmp_path, monkeypatch)
    monkeypatch.setattr("sys.argv", [*sys.argv, "--include-rbn"])

    def fake_download(day, path):
        status = 503 if day == date(2026, 3, 11) else 404
        req = httpx.Request("GET", "https://example.invalid")
        resp = httpx.Response(status, request=req)
        raise httpx.HTTPStatusError("server answered", request=req, response=resp)

    monkeypatch.setattr(m3, "download_rbn_archive", fake_download)
    with pytest.raises(RbnArchiveError, match="2026-03-11"):
        m3.main()


# ---------------------------------------------------------------------------
# PRO-42: OMNI2 lead-in year and space-weather null shares (ADR 0014)
# ---------------------------------------------------------------------------

from propagation.features.matrix import SPACEWEATHER_COLUMNS  # noqa: E402


def _omni_recorder():
    calls = []

    def _fetch(y0, y1, cache_dir):
        calls.append((y0, y1, cache_dir))
        return _omni_fixture()

    return calls, _fetch


def test_default_eval_fetches_the_lead_in_year_and_writes_coverage(tmp_path, monkeypatch):
    import contextlib

    m3, data_dir = _setup_default_eval(tmp_path, monkeypatch, horizons=("0", "3"))
    calls, fetch = _omni_recorder()
    monkeypatch.setattr(m3, "fetch_omni2_range", fetch)
    out = _io.StringIO()
    with pytest.warns(UserWarning, match="fewer than 14"), contextlib.redirect_stdout(out):
        m3.main()

    assert calls == [(2025, 2026, data_dir / "cache")]
    text = out.getvalue()
    for name in ("train", "eval"):
        for h in ("0", "3"):
            assert f"space weather null share, {name} h={h}h, " in text
    path = data_dir / "reports" / "m3" / "spaceweather_coverage.json"
    block = _json.loads(path.read_text())
    assert block["omni2_years"] == [2025, 2026]
    assert [(m["matrix"], m["horizon_hours"]) for m in block["matrices"]] == [
        ("train", 0.0), ("eval", 0.0), ("train", 3.0), ("eval", 3.0),
    ]
    assert f"wrote {path}" in text


def _sw_matrix(labels, full_history, omni, horizon_hours):
    """labels plus the 11 space-weather columns: all 1.0, kp_now null on row 0."""
    n = labels.height
    cols = [
        pl.Series(c, ([None] + [1.0] * (n - 1)) if c == "kp_now" and n else [1.0] * n, dtype=pl.Float64)
        for c in SPACEWEATHER_COLUMNS
    ]
    return labels.with_columns(cols)


def test_acceptance_fetches_the_lead_in_year_and_reports_coverage(tmp_path):
    spot_frames = _spot_frames((*_ACC_TRAIN, *_ACC_EVAL))
    wspr, rbn, psk = _public_loaders(spot_frames)
    cqdx_dir = tmp_path / "cqdx"
    cqdx_dir.mkdir()
    _private_month_spots(_ACC_TRAIN[0]).write_parquet(cqdx_dir / "cqdx-2026-01-02.parquet")
    calls, fetch = _omni_recorder()
    stream = _io.StringIO()

    code = _run_acc(
        _acc_args(tmp_path), wspr=wspr, rbn=rbn, psk=psk, omni=fetch,
        cqdx_loader=lambda ym, band: load_cqdx_month(cqdx_dir, ym, band),
        matrix_builder=_sw_matrix, stderr=stream,
    )
    assert code == 0

    assert calls == [(2025, 2026, tmp_path / "data" / "cache")]
    report_dir = tmp_path / "data" / "reports" / "m3" / "acceptance" / "20m"
    public = _json.loads((report_dir / "public.json").read_text())
    sw = public["space_weather"]
    assert sw["omni2_years"] == [2025, 2026]
    assert [(m["matrix"], m["horizon_hours"]) for m in sw["matrices"]] == [("train", 0.0), ("eval", 0.0)]
    train = sw["matrices"][0]
    assert train["null_share"]["kp_now"] == float(f"{1 / train['rows']:.6g}")
    assert list(train["null_share"]) == SPACEWEATHER_COLUMNS
    augmented = _json.loads((report_dir / "augmented.json").read_text())
    assert [m["matrix"] for m in augmented["space_weather"]["matrices"]] == [
        "train", "eval", "train_augmented",
    ]
    text = stream.getvalue()
    assert "space weather null share, train h=0h, " in text
    assert "space weather null share, eval h=0h, " in text
    assert "space weather null share, train_augmented h=0h, " in text
