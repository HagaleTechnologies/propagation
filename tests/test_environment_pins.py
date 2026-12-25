"""Guard for PRO-46: CI and the Catalyst environment test the committed environment.

The `test` job and `.catalyst/catalyst.toml` take the interpreter from
`.python-version` and install exactly `uv.lock`. setup-uv's `python-version`
input is exported as UV_PYTHON, which outranks `.python-version` in uv, so the
input must stay absent rather than sit beside the file.
"""

import platform
import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
PIN = (ROOT / ".python-version").read_text().strip()


def _workflow() -> dict:
    return yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())


def _catalyst_environment() -> dict:
    return tomllib.loads((ROOT / ".catalyst" / "catalyst.toml").read_text())["environment"]


def test_suite_runs_on_the_pinned_python():
    assert platform.python_version() == PIN, (
        f"pytest runs on Python {platform.python_version()} but .python-version pins {PIN}; "
        "unset UV_PYTHON and run `uv sync --locked`"
    )


def test_ci_test_job_keeps_its_required_check_identity():
    job = _workflow()["jobs"]["test"]
    assert job["name"] == "test"
    assert job["runs-on"] == "ubuntu-latest"


def test_ci_takes_python_from_the_pin_file():
    workflow = _workflow()
    job = workflow["jobs"]["test"]
    steps = job["steps"]
    (setup_uv,) = [s for s in steps if s.get("uses", "").startswith("astral-sh/setup-uv@")]
    assert "python-version" not in (setup_uv.get("with") or {})
    for scope in (workflow, job, setup_uv):
        assert "UV_PYTHON" not in (scope.get("env") or {})


def test_ci_installs_exactly_the_lock():
    steps = _workflow()["jobs"]["test"]["steps"]
    (install,) = [s for s in steps if s.get("name") == "Install dependencies"]
    assert install["run"] == "uv sync --locked"


def test_catalyst_environment_installs_exactly_the_lock():
    (step,) = [s for s in _catalyst_environment()["setup"] if s["name"] == "install-dependencies"]
    assert step["run"] == ["uv", "sync", "--locked"]


def test_catalyst_toolchain_is_the_pins_minor_release():
    (python,) = [t for t in _catalyst_environment()["toolchains"] if t["name"] == "python"]
    assert python["version"] == PIN.rsplit(".", 1)[0]


def test_contributing_shows_the_locked_install():
    lines = (ROOT / "CONTRIBUTING.md").read_text().splitlines()
    assert "uv sync --locked" in lines
    assert "uv sync" not in lines
