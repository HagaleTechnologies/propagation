"""Versioned, pickle-free model bundle (PRO-27).

A bundle is a directory written by `ModelBundle.save` (and by
`scripts/train_bundle.py`):

    manifest.json            identity, horizons, bands, features, sources, hashes
    confidence.json          per-cell training label counts (confidence tiers)
    h<seconds>/booster.txt   LightGBM model text, one per horizon
    h<seconds>/calibrator.json  isotonic thresholds, one per horizon

Every file is text or JSON; nothing is pickled, so loading a bundle never
runs code from it. `manifest.json["model"]` has exactly the keys of the v1
prediction surface's `model` object (`id`, `version`, `trained_through`), so
a publisher copies it unchanged.

Integrity rule: the manifest's `files` map holds a SHA-256 for every file
except `manifest.json` itself (a file cannot hash itself). `load` refuses a
missing, unlisted, symlinked or changed file before it parses anything, and
names the file. The hash catches corruption and accidental edits; it does
not stop someone who rewrites the manifest and the files together (signing
is out of scope).

Writes are atomic: everything goes into a staging directory beside the
destination, which is renamed onto the destination at the end. An existing
destination is never overwritten, so one version always means one training
run.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import shutil
import uuid
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path, PurePosixPath
from typing import Any

import lightgbm as lgb
import polars as pl

from propagation.data.schema import SUPPORTED_BANDS
from propagation.features.history import BAND_ORDER
from propagation.features.matrix import FEATURE_COLUMNS
from propagation.models.calibration import IsotonicCalibrator
from propagation.models.confidence import ConfidenceTiers
from propagation.models.gbt import GBTModel

BUNDLE_SCHEMA = "propagation.model-bundle.v1"
MANIFEST_FILE = "manifest.json"
CONFIDENCE_FILE = "confidence.json"
MAX_HORIZON_S = 86400
_NAME_RE = re.compile(r"^[0-9A-Za-z][0-9A-Za-z._-]{0,63}$")
_LIBRARIES = ("propagation", "lightgbm", "scikit-learn", "numpy", "polars")
_DRIFT_MSG = (
    "feature column drift: saved model was trained on a different "
    "FEATURE_COLUMNS than the current code defines -- retrain, "
    "don't load a stale artifact against changed features."
)


class BundleIntegrityError(ValueError):
    """A bundle file is missing, unlisted, changed, or inconsistent with the
    manifest. The message starts with the file's path relative to the bundle."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, allow_nan=False, indent=2) + "\n").encode("utf-8")


def _library_versions() -> dict[str, str]:
    out = {}
    for name in _LIBRARIES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "unknown"
    return out


def _horizon_dir(horizon_s: int) -> str:
    return f"h{horizon_s}"


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


@dataclass(eq=False)
class ModelBundle:
    model_id: str
    version: str
    trained_through: dt.date
    models: dict[int, GBTModel]
    bands: list[str]
    sources: list[str]
    confidence: ConfidenceTiers
    training: dict = field(default_factory=dict)
    created_at: dt.datetime | None = None

    def __post_init__(self) -> None:
        for label, value in (("model_id", self.model_id), ("version", self.version)):
            if not isinstance(value, str) or not _NAME_RE.match(value):
                raise ValueError(
                    f"{label} must be 1 to 64 characters from letters, digits, '.', '_', '-' "
                    f"starting with a letter or digit, got {value!r}"
                )
        if isinstance(self.trained_through, dt.datetime) or not isinstance(self.trained_through, dt.date):
            raise ValueError(f"trained_through must be a datetime.date, got {self.trained_through!r}")
        if not self.models:
            raise ValueError("a bundle needs at least one horizon")
        for h, model in self.models.items():
            if not _is_int(h) or not 0 <= h <= MAX_HORIZON_S:
                raise ValueError(f"horizon {h!r} must be an integer number of seconds from 0 to {MAX_HORIZON_S}")
            if not isinstance(model, GBTModel) or not model.is_fitted:
                raise ValueError(f"horizon {h}: model must be a fitted GBTModel")
        if not self.bands:
            raise ValueError("a bundle needs at least one band")
        unknown = [b for b in self.bands if b not in SUPPORTED_BANDS]
        if unknown:
            raise ValueError(f"unsupported bands {unknown}")
        if len(set(self.bands)) != len(self.bands) or list(self.bands) != sorted(self.bands, key=BAND_ORDER.index):
            raise ValueError(f"bands must be unique and in BAND_ORDER order, got {self.bands}")
        if not self.sources or not all(isinstance(s, str) and s for s in self.sources):
            raise ValueError(f"sources must be a non-empty list of non-empty strings, got {self.sources!r}")
        extra_bands = set(self.confidence.table["band"].unique().to_list()) - set(self.bands)
        if extra_bands:
            raise ValueError(f"confidence table has bands {sorted(extra_bands)} not in the bundle's bands")

    @property
    def horizons_s(self) -> list[int]:
        return sorted(self.models)

    @property
    def model_ref(self) -> dict[str, str]:
        return {"id": self.model_id, "version": self.version, "trained_through": self.trained_through.isoformat()}

    def predict(self, features: pl.DataFrame, horizon_s: int) -> pl.DataFrame:
        """Adds `p_open` (Float64) from the model trained for `horizon_s`."""
        model = self.models.get(horizon_s)
        if model is None:
            raise ValueError(f"no model for horizon_s={horizon_s!r}; bundle has horizons_s {self.horizons_s}")
        return model.predict(features)

    def assign_confidence(self, cells: pl.DataFrame) -> pl.DataFrame:
        """Adds `confidence` (Int8: 0, 1 or 2) per (tx_field, rx_field, band)."""
        return self.confidence.assign(cells)

    def save(self, dest: Path | str) -> Path:
        dest = Path(dest)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(f"{dest} already exists")
        dest.parent.mkdir(parents=True, exist_ok=True)
        staging = dest.parent / f".{dest.name}.staging-{uuid.uuid4().hex}"
        staging.mkdir()
        try:
            hashes: dict[str, str] = {}

            def _write(rel: str, data: bytes) -> None:
                path = staging / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                hashes[rel] = _sha256(data)

            _write(CONFIDENCE_FILE, _json_bytes(self.confidence.to_dict()))
            horizons = []
            for h in self.horizons_s:
                model = self.models[h]
                booster_rel = f"{_horizon_dir(h)}/booster.txt"
                calibrator_rel = f"{_horizon_dir(h)}/calibrator.json"
                _write(booster_rel, model.booster.model_to_string(num_iteration=-1).encode("utf-8"))
                _write(calibrator_rel, _json_bytes(model.calibrator.to_dict()))
                horizons.append({
                    "horizon_s": h,
                    "booster_file": booster_rel,
                    "calibrator_file": calibrator_rel,
                    "best_iteration": model.best_iteration,
                    "num_trees": model.num_trees,
                })
            created_at = self.created_at or dt.datetime.now(dt.UTC)
            manifest = {
                "schema": BUNDLE_SCHEMA,
                "model": self.model_ref,
                "created_at": created_at.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "horizons_s": self.horizons_s,
                "bands": list(self.bands),
                "feature_columns": list(FEATURE_COLUMNS),
                "sources": list(self.sources),
                "horizons": horizons,
                "confidence": {
                    "table_file": CONFIDENCE_FILE,
                    "cut_points": list(self.confidence.cut_points),
                    "unseen_tier": 0,
                },
                "training": self.training,
                "library_versions": _library_versions(),
                "files": dict(sorted(hashes.items())),
            }
            (staging / MANIFEST_FILE).write_bytes(_json_bytes(manifest))
            if dest.exists() or dest.is_symlink():
                raise FileExistsError(f"{dest} already exists")
            os.rename(staging, dest)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return dest

    @classmethod
    def load(cls, path: Path | str) -> "ModelBundle":
        root = Path(path)
        manifest_path = root / MANIFEST_FILE
        if manifest_path.is_symlink():
            raise BundleIntegrityError(f"{MANIFEST_FILE}: symlinks are not allowed")
        if not manifest_path.is_file():
            raise BundleIntegrityError(f"{MANIFEST_FILE}: missing")
        try:
            manifest = json.loads(manifest_path.read_bytes().decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BundleIntegrityError(f"{MANIFEST_FILE}: not valid JSON ({exc})") from exc
        if not isinstance(manifest, dict):
            raise BundleIntegrityError(f"{MANIFEST_FILE}: not valid JSON (expected an object)")
        schema = manifest.get("schema")
        if schema != BUNDLE_SCHEMA:
            raise ValueError(f"{MANIFEST_FILE}: unsupported bundle schema {schema!r}; expected {BUNDLE_SCHEMA!r}")

        files = manifest.get("files")
        if not isinstance(files, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in files.items()
        ):
            raise BundleIntegrityError(f"{MANIFEST_FILE}: 'files' must map relative paths to sha256 hex digests")
        for rel in files:
            pure = PurePosixPath(rel)
            if (
                not rel
                or pure.is_absolute()
                or "\\" in rel
                or any(part in ("", ".", "..") for part in rel.split("/"))
                or rel == MANIFEST_FILE
            ):
                raise BundleIntegrityError(f"{rel}: path escapes bundle")

        on_disk: set[str] = set()
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            base = Path(dirpath)
            for name in list(dirnames):
                if (base / name).is_symlink():
                    raise BundleIntegrityError(f"{(base / name).relative_to(root).as_posix()}: symlinks are not allowed")
            for name in filenames:
                full = base / name
                rel = full.relative_to(root).as_posix()
                if full.is_symlink():
                    raise BundleIntegrityError(f"{rel}: symlinks are not allowed")
                if rel != MANIFEST_FILE:
                    on_disk.add(rel)
        for rel in sorted(set(files) - on_disk):
            raise BundleIntegrityError(f"{rel}: listed in manifest but missing")
        for rel in sorted(on_disk - set(files)):
            raise BundleIntegrityError(f"{rel}: not listed in manifest")

        verified: dict[str, bytes] = {}
        for rel in sorted(files):
            data = (root / rel).read_bytes()
            actual = _sha256(data)
            expected = files[rel]
            if actual != expected.lower():
                raise BundleIntegrityError(
                    f"{rel}: sha256 mismatch (manifest {expected[:12]}…, file {actual[:12]}…)"
                )
            verified[rel] = data

        if manifest.get("feature_columns") != FEATURE_COLUMNS:
            raise ValueError(_DRIFT_MSG)

        def _need(key: str) -> Any:
            if key not in manifest:
                raise BundleIntegrityError(f"{MANIFEST_FILE}: missing key {key!r}")
            return manifest[key]

        def _verified(rel: Any) -> bytes:
            if not isinstance(rel, str) or rel not in verified:
                raise BundleIntegrityError(f"{rel}: referenced by manifest but not listed in 'files'")
            return verified[rel]

        model_ref = _need("model")
        if not isinstance(model_ref, dict) or set(model_ref) != {"id", "version", "trained_through"}:
            raise BundleIntegrityError(f"{MANIFEST_FILE}: 'model' must hold exactly id, version, trained_through")
        try:
            trained_through = dt.date.fromisoformat(model_ref["trained_through"])
        except (TypeError, ValueError) as exc:
            raise BundleIntegrityError(f"{MANIFEST_FILE}: model.trained_through is not an ISO date") from exc

        horizon_entries = _need("horizons")
        if not isinstance(horizon_entries, list) or not horizon_entries:
            raise BundleIntegrityError(f"{MANIFEST_FILE}: 'horizons' must be a non-empty list")
        models: dict[int, GBTModel] = {}
        for entry in horizon_entries:
            if not isinstance(entry, dict):
                raise BundleIntegrityError(f"{MANIFEST_FILE}: each 'horizons' entry must be an object")
            h = entry.get("horizon_s")
            booster_rel = entry.get("booster_file")
            calibrator_rel = entry.get("calibrator_file")
            best_iteration = entry.get("best_iteration")
            num_trees = entry.get("num_trees")
            if not _is_int(h) or h in models:
                raise BundleIntegrityError(f"{MANIFEST_FILE}: horizon_s {h!r} is not a unique integer")
            booster_bytes = _verified(booster_rel)
            calibrator_bytes = _verified(calibrator_rel)
            try:
                booster = lgb.Booster(model_str=booster_bytes.decode("utf-8"))
            except (UnicodeDecodeError, lgb.basic.LightGBMError) as exc:
                raise BundleIntegrityError(f"{booster_rel}: not a LightGBM model ({exc})") from exc
            if not _is_int(num_trees) or booster.num_trees() != num_trees:
                raise BundleIntegrityError(
                    f"{booster_rel}: booster has {booster.num_trees()} trees, manifest says {num_trees}"
                )
            if booster.feature_name() != FEATURE_COLUMNS:
                raise ValueError(f"{booster_rel}: {_DRIFT_MSG}")
            try:
                calibrator = IsotonicCalibrator.from_dict(json.loads(calibrator_bytes.decode("utf-8")))
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                raise BundleIntegrityError(f"{calibrator_rel}: {exc}") from exc
            try:
                models[h] = GBTModel.from_parts(booster, calibrator, best_iteration=best_iteration)
            except ValueError as exc:
                raise BundleIntegrityError(f"{booster_rel}: {exc}") from exc
        if sorted(models) != _need("horizons_s"):
            raise BundleIntegrityError(f"{MANIFEST_FILE}: horizons_s does not match the 'horizons' entries")

        conf = _need("confidence")
        if not isinstance(conf, dict):
            raise BundleIntegrityError(f"{MANIFEST_FILE}: 'confidence' must be an object")
        table_rel = conf.get("table_file")
        try:
            confidence = ConfidenceTiers.from_dict(
                json.loads(_verified(table_rel).decode("utf-8")), conf.get("cut_points")
            )
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            if isinstance(exc, BundleIntegrityError):
                raise
            raise BundleIntegrityError(f"{table_rel}: {exc}") from exc

        created_at = None
        if isinstance(manifest.get("created_at"), str):
            try:
                created_at = dt.datetime.strptime(manifest["created_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.UTC)
            except ValueError:
                created_at = None
        try:
            return cls(
                model_id=model_ref["id"],
                version=model_ref["version"],
                trained_through=trained_through,
                models=models,
                bands=_need("bands"),
                sources=_need("sources"),
                confidence=confidence,
                training=manifest.get("training") or {},
                created_at=created_at,
            )
        except (TypeError, ValueError) as exc:
            raise BundleIntegrityError(f"{MANIFEST_FILE}: {exc}") from exc
