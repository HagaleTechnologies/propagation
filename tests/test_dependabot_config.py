"""Guard for .github/dependabot.yml (PRO-20): the Python lockfile gets update PRs."""

from pathlib import Path
import tomllib

import yaml

DEPENDABOT = Path(__file__).resolve().parent.parent / ".github" / "dependabot.yml"


def _entry(ecosystem: str) -> dict:
    updates = yaml.safe_load(DEPENDABOT.read_text())["updates"]
    (entry,) = [u for u in updates if u["package-ecosystem"] == ecosystem]
    return entry


def test_uv_entry_covers_the_root_lockfile_weekly_with_a_four_day_cooldown():
    entry = _entry("uv")
    assert entry["directory"] == "/"
    assert entry["schedule"] == {"interval": "weekly", "day": "monday"}
    assert entry["cooldown"] == {"default-days": 4}
    assert entry["groups"]["minor-and-patch"]["update-types"] == ["minor", "patch"]
    assert entry["open-pull-requests-limit"] == 5


def test_uv_group_excludes_pre_1_direct_dependencies():
    root = DEPENDABOT.parent.parent
    lock = tomllib.loads((root / "uv.lock").read_text())
    project = next(package for package in lock["package"] if package["name"] == "propagation")
    direct = project["dependencies"][:]
    for group in project.get("optional-dependencies", {}).values():
        direct.extend(group)
    for group in project.get("dev-dependencies", {}).values():
        direct.extend(group)
    locked = {package["name"]: package["version"] for package in lock["package"]}
    pre_1 = {
        dependency["name"] for dependency in direct if locked[dependency["name"]].startswith("0.")
    }
    assert set(_entry("uv")["groups"]["minor-and-patch"]["exclude-patterns"]) == pre_1


def test_github_actions_entry_is_unchanged():
    assert _entry("github-actions") == {
        "package-ecosystem": "github-actions",
        "directory": "/",
        "schedule": {"interval": "weekly", "day": "monday"},
        "groups": {"actions": {"patterns": ["*"]}},
    }
