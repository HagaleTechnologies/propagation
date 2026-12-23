"""PRO-32: GBTModel.fit(parquet_paths=...) trains through a lightgbm.Sequence
over time-ordered Parquet files (AC3, AC4, AC6, AC7)."""
import datetime as dt

import numpy as np
import polars as pl
import pytest
from sklearn.metrics import log_loss

import propagation.models.gbt as gbt
from propagation.features.matrix import FEATURE_COLUMNS
from propagation.models.gbt import GBTModel

START = dt.datetime(2024, 3, 1, tzinfo=dt.UTC)


def _with_time(frame: pl.DataFrame, offset_minutes: int = 0) -> pl.DataFrame:
    """Minute-spaced, strictly increasing window_start starting `offset_minutes` in."""
    times = pl.datetime_range(
        START + dt.timedelta(minutes=offset_minutes),
        START + dt.timedelta(minutes=offset_minutes + frame.height - 1),
        interval="1m", time_zone="UTC", eager=True,
    )
    return frame.with_columns(times.alias("window_start"))


def _write_parts(frame: pl.DataFrame, sizes: list[int], tmp_path) -> list:
    assert sum(sizes) == frame.height
    paths, lo = [], 0
    for i, size in enumerate(sizes):
        path = tmp_path / f"part-{i}.parquet"
        frame.slice(lo, size).write_parquet(path)
        paths.append(path)
        lo += size
    return paths


def _canary(n: int = 6000, seed: int = 21) -> pl.DataFrame:
    """Pure-noise features; `open` is 0 in the first 85% by time and 1 in the
    last 15%. Calibration fit on the time tail maps every score to ~1; a
    positional or shuffled tail would map head-like rows to ~0.15."""
    rng = np.random.default_rng(seed)
    data = {c: rng.normal(size=n) for c in FEATURE_COLUMNS}
    n_tail = max(1, int(n * 0.15))
    data["open"] = np.r_[np.zeros(n - n_tail, dtype=int), np.ones(n_tail, dtype=int)]
    data["sample_weight"] = np.ones(n)
    return _with_time(pl.DataFrame(data))


def _probes(n: int = 500, seed: int = 22) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    return pl.DataFrame({c: rng.normal(size=n) for c in FEATURE_COLUMNS})


def test_fit_argument_validation(synthetic_features, tmp_path):
    frame = _with_time(synthetic_features(n=200, seed=1))
    path = tmp_path / "m.parquet"
    frame.write_parquet(path)
    with pytest.raises(ValueError, match="exactly one"):
        GBTModel().fit()
    with pytest.raises(ValueError, match="exactly one"):
        GBTModel().fit(frame, parquet_paths=[path])
    with pytest.raises(ValueError, match="empty"):
        GBTModel().fit(parquet_paths=[])


def test_sequence_fit_rejects_missing_columns(synthetic_features, tmp_path):
    path = tmp_path / "m.parquet"
    _with_time(synthetic_features(n=200, seed=2)).drop("sample_weight").write_parquet(path)
    with pytest.raises(ValueError, match="sample_weight"):
        GBTModel().fit(parquet_paths=[path])


def test_sequence_fit_rejects_unsorted_files(synthetic_features, tmp_path):
    early = _with_time(synthetic_features(n=300, seed=3), offset_minutes=0)
    late = _with_time(synthetic_features(n=300, seed=4), offset_minutes=10_000)
    late_path, early_path = tmp_path / "late.parquet", tmp_path / "early.parquet"
    late.write_parquet(late_path)
    early.write_parquet(early_path)
    with pytest.raises(ValueError, match="window_start") as exc:
        GBTModel().fit(parquet_paths=[late_path, early_path])
    assert "fit(train_features)" in str(exc.value)


def test_sequence_fit_matches_in_memory_200k(synthetic_features, tmp_path):
    train = _with_time(synthetic_features(n=200_000, seed=31))
    heldout = synthetic_features(n=50_000, seed=32)  # later in time by construction
    paths = _write_parts(train, [70_000, 70_000, 60_000], tmp_path)

    mem = GBTModel().fit(train)
    seq = GBTModel().fit(parquet_paths=paths)

    y = heldout["open"].to_numpy()
    ll_mem = log_loss(y, mem.predict(heldout)["p_open"].to_numpy(), labels=[0, 1])
    ll_seq = log_loss(y, seq.predict(heldout)["p_open"].to_numpy(), labels=[0, 1])
    delta = ll_seq - ll_mem
    print(f"held-out log loss: in-memory {ll_mem:.6f}, parquet {ll_seq:.6f}, delta {delta:+.6f}")
    assert abs(delta) < 0.001, (ll_mem, ll_seq)


def test_time_tail_split_by_time_multi_file(tmp_path):
    frame = _canary()
    n_tail = max(1, int(frame.height * 0.15))
    sizes = [2_500, 2_800, 700]  # the 900-row tail spans the 5,300-row file boundary
    assert sum(sizes[:2]) > frame.height - n_tail
    paths = _write_parts(frame, sizes, tmp_path)
    model = GBTModel().fit(parquet_paths=paths)
    mean_p = model.predict(_probes())["p_open"].mean()
    assert mean_p >= 0.9, mean_p


def test_train_dataset_covers_only_fit_rows(tmp_path, monkeypatch):
    frame = _canary()
    n = frame.height
    n_tail = max(1, int(0.15 * n))
    paths = _write_parts(frame, [2_500, 2_800, 700], tmp_path)
    instances = []

    class RecordingSequence(gbt._ParquetSequence):
        def __init__(self, paths, row_range):
            super().__init__(paths, row_range)
            self.row_range = row_range
            self.slice_rows = 0
            self.max_index = -1
            instances.append(self)

        def __getitem__(self, idx):
            out = super().__getitem__(idx)
            if isinstance(idx, slice):
                self.slice_rows += out.shape[0]
                self.max_index = max(self.max_index, idx.indices(len(self))[1] - 1)
            else:
                self.max_index = max(self.max_index, int(idx))
            return out

    monkeypatch.setattr(gbt, "_ParquetSequence", RecordingSequence)
    GBTModel().fit(parquet_paths=paths)

    assert n_tail == 900
    assert len(instances) == 2
    train_seq, tail_seq = instances
    assert train_seq.row_range == (0, n - n_tail) and len(train_seq) == n - n_tail
    assert tail_seq.row_range == (n - n_tail, n) and len(tail_seq) == n_tail
    assert train_seq.slice_rows >= n - n_tail
    assert train_seq.max_index < len(train_seq)
    assert tail_seq.max_index < len(tail_seq)
    # the train Sequence's rows are exactly the head: its first and last rows
    # match the frame's rows 0 and n - n_tail - 1
    X = frame.select(FEATURE_COLUMNS).to_numpy()
    probe = gbt._ParquetSequence.__getitem__
    assert np.array_equal(probe(train_seq, slice(0, 1))[0], X[0])
    assert np.array_equal(probe(train_seq, slice(n - n_tail - 1, n - n_tail))[0], X[n - n_tail - 1])
    assert np.array_equal(probe(tail_seq, slice(0, 1))[0], X[n - n_tail])


def test_parquet_fit_sets_binning_sampler_seed(tmp_path, monkeypatch):
    """LightGBM's Sequence sampler takes its seed from Dataset.get_params(),
    which drops `seed`; the Parquet path must set data_random_seed itself."""
    datasets = []

    class RecordingDataset(gbt.lgb.Dataset):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            datasets.append(self)

    monkeypatch.setattr(gbt.lgb, "Dataset", RecordingDataset)
    GBTModel().fit(parquet_paths=_write_parts(_canary(), [3_000, 3_000], tmp_path))

    assert len(datasets) == 2
    for ds in datasets:
        assert ds.get_params().get("data_random_seed") == gbt._LGB_PARAMS["seed"]


def test_dense_fit_still_sorts_unsorted_frames():
    frame = _canary().sample(fraction=1.0, shuffle=True, seed=23)
    assert not frame["window_start"].is_sorted()
    model = GBTModel().fit(frame)
    mean_p = model.predict(_probes())["p_open"].mean()
    assert mean_p >= 0.9, mean_p


def test_parquet_sequence_reads_across_file_boundaries(synthetic_features, tmp_path):
    frame = _with_time(synthetic_features(n=1_000, seed=41))
    paths = _write_parts(frame, [300, 300, 400], tmp_path)
    X = frame.select(FEATURE_COLUMNS).to_numpy()
    seq = gbt._ParquetSequence(paths, (250, 900))
    assert len(seq) == 650
    block = seq[0:650]
    assert block.dtype == np.float64 and block.flags["C_CONTIGUOUS"]
    assert np.array_equal(block, X[250:900])
    assert np.array_equal(seq[np.int32(100)], X[350])
    assert np.array_equal(seq[-1], X[899])
    with pytest.raises(IndexError):
        seq[650]


def test_sequence_fit_accepts_files_with_mixed_column_types(synthetic_features, tmp_path):
    """Per-file differences in time unit or label dtype do not break the concat."""
    frame = _with_time(synthetic_features(n=2_000, seed=51))
    first = frame.slice(0, 1_000).with_columns(pl.col("open").cast(pl.Int8))
    second = frame.slice(1_000, 1_000).with_columns(
        pl.col("window_start").dt.cast_time_unit("ns"), pl.col("open").cast(pl.Int64)
    )
    paths = [tmp_path / "a.parquet", tmp_path / "b.parquet"]
    first.write_parquet(paths[0])
    second.write_parquet(paths[1])
    expected = GBTModel().fit(frame)
    got = GBTModel().fit(parquet_paths=paths)
    probes = _probes()
    assert np.array_equal(
        got.predict(probes)["p_open"].to_numpy(), expected.predict(probes)["p_open"].to_numpy()
    )
