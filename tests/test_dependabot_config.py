"""Guard for .github/dependabot.yml (PRO-20): the Python lockfile gets update PRs."""

from pathlib import Path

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
    assert entry["groups"] == {"minor-and-patch": {"update-types": ["minor", "patch"]}}
    assert entry["open-pull-requests-limit"] == 5


def test_github_actions_entry_is_unchanged():
    assert _entry("github-actions") == {
        "package-ecosystem": "github-actions",
        "directory": "/",
        "schedule": {"interval": "weekly", "day": "monday"},
        "groups": {"actions": {"patterns": ["*"]}},
        "ignore": [{"dependency-name": "HagaleTechnologies/sunto"}],
    }
