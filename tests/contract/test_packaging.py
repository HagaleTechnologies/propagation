"""Dependencies, the wheel's schema copy and import weight (PRO-28, AC9, AC10, AC15)."""
from __future__ import annotations

import shutil
import subprocess
import sys
import textwrap
import tomllib
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCHEMA = REPO / "contracts" / "prediction-surface.v1.schema.json"
VALID = REPO / "contracts" / "examples" / "valid.json"


def test_validator_dependencies_are_base_dependencies():
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    deps = project["dependencies"]
    assert any(d.startswith("jsonschema>=") for d in deps)
    assert any(d.startswith("rfc3339-validator>=") for d in deps)


def test_wheel_ships_schema_and_validates_outside_checkout(tmp_path):
    # uv is a declared toolchain (CI and .catalyst/catalyst.toml), so its absence fails here
    # instead of silently dropping the wheel-packaging proof.
    uv = shutil.which("uv")
    assert uv is not None, "uv must be on PATH to build the wheel this test inspects"
    dist = tmp_path / "dist"
    subprocess.run([uv, "build", "--wheel", "--out-dir", str(dist)], cwd=REPO, check=True,
                   capture_output=True)
    (wheel,) = dist.glob("propagation-*.whl")
    unpacked = tmp_path / "unpacked"
    with zipfile.ZipFile(wheel) as zf:
        assert zf.read("propagation/contract/prediction-surface.v1.schema.json") == SCHEMA.read_bytes()
        zf.extractall(unpacked)
    script = textwrap.dedent(f"""
        import sys
        from pathlib import Path
        sys.path.insert(0, {str(unpacked)!r})
        import propagation.contract as c
        from propagation.contract.cli import main
        root = Path({str(unpacked)!r}).resolve()
        assert Path(c.__file__).resolve().is_relative_to(root), c.__file__
        assert Path(str(c.schema_path())).resolve().is_relative_to(root), c.schema_path()
        sys.exit(main(["validate", {str(VALID)!r}]))
    """)
    run = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, capture_output=True,
                         text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stdout.startswith("valid: ")


def test_contract_imports_stay_light():
    script = textwrap.dedent("""
        import sys
        import propagation.contract
        import propagation.contract.cli
        heavy = {"numpy", "polars", "duckdb", "lightgbm", "sklearn", "boto3"}
        loaded = {name.split(".")[0] for name in sys.modules}
        print(sorted((loaded & heavy) | {n for n in loaded if n.startswith("cqdx")}))
    """)
    run = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         check=True)
    assert run.stdout.strip() == "[]"
