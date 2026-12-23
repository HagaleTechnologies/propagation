import shutil
import subprocess
from pathlib import Path

import propagation

REPO = Path(__file__).resolve().parent.parent


def test_package_importable():
    assert propagation is not None


def test_bundles_are_gitignored():
    """PRO-27 AC14: model bundles are build output, never committed."""
    assert shutil.which("git") is not None, "git must be on PATH to check ignore rules"
    assert (REPO / ".git").exists(), f"{REPO} is not a git checkout"
    for rel in ("bundles/gbt-x/manifest.json", "data/bundles/gbt-x/manifest.json"):
        result = subprocess.run(["git", "check-ignore", "-q", rel], cwd=REPO, check=False)
        assert result.returncode == 0, f"{rel} is not ignored by git"
