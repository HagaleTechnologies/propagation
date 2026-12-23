"""PRO-27: versioned, pickle-free, SHA-256-verified model bundles."""
import ast
import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from propagation.features.matrix import FEATURE_COLUMNS
from propagation.models import calibration
from propagation.models.bundle import BUNDLE_SCHEMA, BundleIntegrityError, ModelBundle
from propagation.models.confidence import ConfidenceTiers
from propagation.models.gbt import GBTModel

MODELS_DIR = Path(__file__).resolve().parents[2] / "src" / "propagation" / "models"
BUNDLE_NAME = "gbt-2026.01.21"


def _small_labels() -> pl.DataFrame:
    n_a, n_b = 150, 5
    return pl.DataFrame(
        {
            "tx_field": ["FN"] * n_a + ["JO"] * n_b,
            "rx_field": ["DM"] * n_a + ["FN"] * n_b,
            "band": ["20m"] * (n_a + n_b),
        }
    )


@pytest.fixture(scope="module")
def fitted_models(synthetic_features):
    return {
        0: GBTModel().fit(synthetic_features(n=2000, seed=11)),
        10800: GBTModel().fit(synthetic_features(n=2000, seed=12)),
    }


@pytest.fixture(scope="module")
def test_features(synthetic_features):
    return synthetic_features(n=400, seed=13)


def _bundle(models, **overrides):
    kwargs = dict(
        model_id="gbt",
        version="2026.01.21",
        trained_through=dt.date(2026, 1, 20),
        models=models,
        bands=["20m"],
        sources=["synthetic"],
        confidence=ConfidenceTiers.from_labels(_small_labels()),
        training={"note": "synthetic"},
    )
    kwargs.update(overrides)
    return ModelBundle(**kwargs)


@pytest.fixture
def saved_bundle(tmp_path, fitted_models):
    return _bundle(fitted_models).save(tmp_path / "bundles" / BUNDLE_NAME)


def _manifest(bundle_dir: Path) -> dict:
    return json.loads((bundle_dir / "manifest.json").read_text())


def _write_manifest(bundle_dir: Path, manifest: dict) -> None:
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))


def _all_files(bundle_dir: Path) -> list[Path]:
    return sorted(p for p in bundle_dir.rglob("*") if p.is_file())


CHILD = """
import sys
import numpy as np
import polars as pl
from propagation.models.bundle import ModelBundle

bundle_dir, features_path, out_path = sys.argv[1:4]
bundle = ModelBundle.load(bundle_dir)
features = pl.read_parquet(features_path)
np.savez(out_path, **{f"h{h}": bundle.predict(features, horizon_s=h)["p_open"].to_numpy() for h in bundle.horizons_s})
"""


def test_bundle_round_trips_in_new_process(tmp_path, saved_bundle, fitted_models, test_features):
    features_path = tmp_path / "features.parquet"
    out_path = tmp_path / "pred.npz"
    test_features.write_parquet(features_path)
    subprocess.run(
        [sys.executable, "-I", "-c", CHILD, str(saved_bundle), str(features_path), str(out_path)],
        check=True, timeout=300, cwd=tmp_path,
    )
    loaded = np.load(out_path)
    assert sorted(loaded.files) == ["h0", "h10800"]
    for h, model in fitted_models.items():
        expected = model.predict(test_features)["p_open"].to_numpy()
        assert np.array_equal(loaded[f"h{h}"], expected)
    assert not np.array_equal(loaded["h0"], loaded["h10800"])


def test_bundle_contains_no_pickle(saved_bundle):
    files = _all_files(saved_bundle)
    assert files
    for path in files:
        assert path.suffix not in {".pkl", ".pickle", ".joblib"}, path
        data = path.read_bytes()
        assert data[:1] != b"\x80", f"{path} starts like a pickle"
        text = data.decode("utf-8")
        if path.suffix == ".json":
            json.loads(text)
        else:
            assert path.name == "booster.txt" and text.startswith("tree\n"), path


def test_models_package_never_imports_pickle():
    banned = {"pickle", "joblib", "dill", "cloudpickle"}
    for path in sorted(MODELS_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                assert name.split(".")[0] not in banned, f"{path.name} imports {name}"


def test_manifest_describes_bundle(saved_bundle):
    m = _manifest(saved_bundle)
    assert m["schema"] == BUNDLE_SCHEMA == "propagation.model-bundle.v1"
    assert m["model"] == {"id": "gbt", "version": "2026.01.21", "trained_through": "2026-01-20"}
    assert dt.date.fromisoformat(m["model"]["trained_through"]) == dt.date(2026, 1, 20)
    assert m["horizons_s"] == [0, 10800]
    assert all(isinstance(h, int) for h in m["horizons_s"])
    assert m["horizons_s"] == sorted(m["horizons_s"])
    assert m["bands"] == ["20m"]
    assert m["feature_columns"] == FEATURE_COLUMNS
    assert m["sources"] == ["synthetic"]
    on_disk = {p.relative_to(saved_bundle).as_posix() for p in _all_files(saved_bundle)} - {"manifest.json"}
    assert set(m["files"]) == on_disk
    assert on_disk == {
        "confidence.json", "h0/booster.txt", "h0/calibrator.json", "h10800/booster.txt", "h10800/calibrator.json",
    }
    for rel, digest in m["files"].items():
        assert digest == hashlib.sha256((saved_bundle / rel).read_bytes()).hexdigest()
    assert list(m) == [
        "schema", "model", "created_at", "horizons_s", "bands", "feature_columns", "sources",
        "horizons", "confidence", "training", "library_versions", "files",
    ]
    assert m["confidence"] == {"table_file": "confidence.json", "cut_points": [100, 1000], "unseen_tier": 0}


@pytest.mark.parametrize("rel", ["h0/booster.txt", "h10800/booster.txt"])
def test_damaged_booster_names_file(saved_bundle, rel):
    path = saved_bundle / rel
    text = path.read_text()
    i = text.index("leaf_value=") + len("leaf_value=")
    while not text[i].isdigit():
        i += 1
    text = text[:i] + ("1" if text[i] != "1" else "2") + text[i + 1:]
    path.write_text(text)
    with pytest.raises(BundleIntegrityError, match=rf"^{rel.replace('.', chr(92) + '.')}: sha256 mismatch"):
        ModelBundle.load(saved_bundle)


def test_missing_listed_file_is_named(saved_bundle):
    (saved_bundle / "h10800" / "calibrator.json").unlink()
    with pytest.raises(BundleIntegrityError, match=r"^h10800/calibrator\.json: listed in manifest but missing"):
        ModelBundle.load(saved_bundle)


def test_unlisted_file_is_rejected(saved_bundle):
    (saved_bundle / "h0" / "calibrator.pkl").write_bytes(b"\x80\x04N.")
    with pytest.raises(BundleIntegrityError, match=r"^h0/calibrator\.pkl: not listed in manifest"):
        ModelBundle.load(saved_bundle)


@pytest.mark.parametrize("bad", ["/etc/passwd", "../outside.txt", "h0/../../outside.txt"])
def test_manifest_path_outside_bundle_is_rejected(saved_bundle, bad):
    m = _manifest(saved_bundle)
    m["files"][bad] = "0" * 64
    _write_manifest(saved_bundle, m)
    with pytest.raises(BundleIntegrityError, match=rf"^{bad.replace('.', chr(92) + '.')}: path escapes bundle"):
        ModelBundle.load(saved_bundle)


def test_manifest_records_early_stopping_round(saved_bundle, fitted_models):
    entries = {e["horizon_s"]: e for e in _manifest(saved_bundle)["horizons"]}
    loaded = ModelBundle.load(saved_bundle)
    for h, model in fitted_models.items():
        assert entries[h]["best_iteration"] == model.best_iteration
        assert entries[h]["num_trees"] == model.num_trees
        assert loaded.models[h].booster.num_trees() == entries[h]["num_trees"]
        assert loaded.models[h].best_iteration == model.best_iteration


def test_truncated_round_survives_round_trip(tmp_path, fitted_models, test_features):
    full = fitted_models[0]
    k = max(1, full.num_trees // 2)
    assert k < full.num_trees
    truncated = GBTModel.from_parts(full.booster, full.calibrator, best_iteration=k)
    dest = _bundle({0: truncated}).save(tmp_path / BUNDLE_NAME)
    entry = _manifest(dest)["horizons"][0]
    assert entry["num_trees"] == full.num_trees
    assert entry["best_iteration"] == k
    loaded = ModelBundle.load(dest)
    expected = truncated.predict(test_features)["p_open"].to_numpy()
    assert np.array_equal(loaded.predict(test_features, horizon_s=0)["p_open"].to_numpy(), expected)
    assert not np.array_equal(expected, full.predict(test_features)["p_open"].to_numpy())


def test_tree_count_mismatch_is_rejected(saved_bundle):
    m = _manifest(saved_bundle)
    m["horizons"][0]["num_trees"] += 1
    _write_manifest(saved_bundle, m)
    with pytest.raises(BundleIntegrityError, match=r"^h0/booster\.txt: booster has \d+ trees, manifest says \d+"):
        ModelBundle.load(saved_bundle)


def test_load_rejects_feature_column_drift(saved_bundle):
    m = _manifest(saved_bundle)
    m["feature_columns"] = m["feature_columns"][:-1]  # simulate drift
    _write_manifest(saved_bundle, m)
    with pytest.raises(ValueError, match="feature column drift"):
        ModelBundle.load(saved_bundle)


def test_confidence_survives_round_trip(saved_bundle):
    original = ConfidenceTiers.from_labels(_small_labels())
    loaded = ModelBundle.load(saved_bundle)
    assert loaded.confidence.cut_points == (100, 1000)
    assert loaded.confidence.table.equals(original.table)
    cells = pl.DataFrame({"tx_field": ["FN", "JO", "PM"], "rx_field": ["DM", "FN", "RF"], "band": ["20m"] * 3})
    assert loaded.assign_confidence(cells)["confidence"].to_list() == [1, 0, 0]
    assert loaded.model_ref == {"id": "gbt", "version": "2026.01.21", "trained_through": "2026-01-20"}


def test_failed_save_leaves_nothing(tmp_path, fitted_models, monkeypatch):
    real = calibration.IsotonicCalibrator.to_dict
    calls = {"n": 0}

    def flaky(self):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("disk full")
        return real(self)

    monkeypatch.setattr(calibration.IsotonicCalibrator, "to_dict", flaky)
    dest = tmp_path / "bundles" / BUNDLE_NAME
    with pytest.raises(OSError, match="disk full"):
        _bundle(fitted_models).save(dest)
    assert calls["n"] == 2
    assert not dest.exists()
    assert not [p for p in dest.parent.iterdir() if p.name.startswith(f".{BUNDLE_NAME}.staging-")]


def test_save_refuses_existing_destination(tmp_path, fitted_models):
    dest = tmp_path / BUNDLE_NAME
    dest.mkdir()
    (dest / "keep.txt").write_text("keep")
    with pytest.raises(FileExistsError):
        _bundle(fitted_models).save(dest)
    assert [p.name for p in dest.iterdir()] == ["keep.txt"]
    assert (dest / "keep.txt").read_text() == "keep"
    assert not [p for p in tmp_path.iterdir() if ".staging-" in p.name]


def test_predict_rejects_unknown_horizon(saved_bundle, test_features):
    loaded = ModelBundle.load(saved_bundle)
    with pytest.raises(ValueError, match=r"horizon_s=3600.*\[0, 10800\]"):
        loaded.predict(test_features, horizon_s=3600)


def test_rejects_unknown_schema(saved_bundle):
    m = _manifest(saved_bundle)
    m["schema"] = "propagation.model-bundle.v0"
    _write_manifest(saved_bundle, m)
    with pytest.raises(ValueError, match="unsupported bundle schema"):
        ModelBundle.load(saved_bundle)
