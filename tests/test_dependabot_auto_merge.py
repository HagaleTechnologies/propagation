"""Exercise the Dependabot policy with the workflow's real Bash steps."""

import json
import os
import subprocess
from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parent.parent / ".github/workflows/dependabot-auto-merge.yml"
STEPS = yaml.safe_load(WORKFLOW.read_text())["jobs"]["auto-merge"]["steps"]


def step(name):
    return next(item for item in STEPS if item["name"] == name)


def dependency(name="boto3", previous="1.45.2", new="1.45.8"):
    return {
        "name": name,
        "packageEcosystem": "uv",
        "updateType": "version-update:semver-patch",
        "prevVersion": previous,
        "newVersion": new,
    }


STUB = """#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
with open(os.environ['GH_LOG'], 'a') as log:
    log.write(json.dumps(args) + '\\n')
state_path = Path(os.environ['GH_STATE'])
state = json.loads(state_path.read_text())
if args[:2] == ['api', 'graphql']:
    if 'dequeuePullRequest' in ' '.join(args):
        state['queued'] = False
    result = {'data': {'repository': {'pullRequest': {
        'id': 'PR_1', 'isInMergeQueue': state['queued'],
        'autoMergeRequest': {'enabledAt': 'today'} if state['armed'] else None}}}}
    print(json.dumps(result))
elif args[:2] == ['pr', 'merge']:
    if '--disable-auto' in args and not os.environ.get('GH_STUCK'):
        state['armed'] = False
elif args[:2] == ['api', '--paginate']:
    if '--jq' in args:
        print('\\n'.join(state['labels']))
elif args[:2] == ['api', 'repos/owner/repo/rules/branches/main']:
    print('true')
elif args[:2] == ['pr', 'view']:
    print('main')
elif args[:2] == ['pr', 'edit']:
    if '--add-label' in args and 'needs-review' in args and os.environ.get('GH_LABEL_FAIL'):
        sys.exit(1)
    if '--remove-label' in args:
        state['labels'].remove(args[args.index('--remove-label') + 1])
    if '--add-label' in args:
        state['labels'].append(args[args.index('--add-label') + 1])
if args[:2] == ['pr', 'merge'] and '--auto' in args:
    state['armed'] = True
state_path.write_text(json.dumps(state))
"""


def run(
    tmp_path,
    name,
    *,
    ecosystem="uv",
    update_type="version-update:semver-patch",
    deps=None,
    state=None,
    extra=None,
):
    tmp_path.mkdir(exist_ok=True)
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    gh = bindir / "gh"
    gh.write_text(STUB)
    gh.chmod(0o755)
    log = tmp_path / "gh.log"
    log.touch()
    state_file = tmp_path / "state.json"
    state_file.write_text(json.dumps(state or {"labels": [], "armed": False, "queued": False}))
    output = tmp_path / "output"
    output.touch()
    env = (
        os.environ
        | {
            "PATH": f"{bindir}:{os.environ['PATH']}",
            "GH_LOG": str(log),
            "GH_STATE": str(state_file),
            "GITHUB_OUTPUT": str(output),
            "GITHUB_REPOSITORY": "owner/repo",
            "REPO": "owner/repo",
            "PR": "119",
            "PR_NUMBER": "119",
            "PR_URL": "https://github.com/owner/repo/pull/119",
            "ECOSYSTEM": ecosystem,
            "UPDATE_TYPE": update_type,
            "DEPENDENCIES_JSON": json.dumps(deps) if deps is not None else "",
            "HOLD_REASON": "manual review",
            "DEP_NAMES": "ruff",
            "PREV_VER": "0.17.7",
            "NEW_VER": "0.17.8",
            "HEAD_SHA": "a" * 40,
        }
        | (extra or {})
    )
    result = subprocess.run(
        ["bash", "-e", "-c", step(name)["run"]], env=env, capture_output=True, text=True
    )
    outputs = dict(line.split("=", 1) for line in output.read_text().splitlines())
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    return result, outputs, calls, json.loads(state_file.read_text())


def test_vetted_updates_take_existing_admission_path(tmp_path):
    policy = step("Classify update for automatic admission")
    assert policy["if"] == "always()"
    assert (
        step("Mark minor/patch update as vetted")["if"]
        == "steps.policy.outputs.decision == 'allow'"
    )
    admission = step("Admit the vetted PR to the native merge queue")
    assert admission["if"] == "steps.policy.outputs.decision == 'allow'"
    assert '--match-head-commit "$HEAD_SHA"' in admission["run"]
    for ecosystem, deps in (("uv", [dependency()]), ("github_actions", None)):
        result, outputs, _, _ = run(
            tmp_path / ecosystem, policy["name"], ecosystem=ecosystem, deps=deps
        )
        assert result.returncode == 0, result.stderr
        assert outputs["decision"] == "allow"
        result, _, calls, state = run(
            tmp_path / f"{ecosystem}_vet", "Mark minor/patch update as vetted"
        )
        assert result.returncode == 0 and "dependabot-vetted" in state["labels"]
        result, _, calls, state = run(
            tmp_path / f"{ecosystem}_admit", admission["name"], state=state
        )
        assert result.returncode == 0, result.stderr
        assert state["armed"]
        assert any("--match-head-commit" in call and "--auto" in call for call in calls)


def test_review_updates_revoke_automatic_admission(tmp_path):
    policy = step("Classify update for automatic admission")
    assert (
        step("Label held updates for review")["if"]
        == "always() && steps.policy.outputs.decision != 'allow'"
    )
    assert (
        step("Disarm/dequeue the held PR")["if"]
        == "always() && steps.policy.outputs.decision != 'allow'"
    )
    cases = [
        ([dependency("ruff", "0.17.7", "0.17.8")], "version-update:semver-patch"),
        ([dependency(), dependency("ruff", "0.17.7", "0.17.8")], "version-update:semver-patch"),
        ([dependency("boto3", "1.45.2", "2.0.0")], "version-update:semver-major"),
        ([dependency("ruff", "0.17.8", "1.0.0")], "version-update:semver-major"),
        ([dependency("boto3", "1.45.2", "1.45.8rc1")], "version-update:semver-patch"),
        ([], "version-update:semver-patch"),
        (None, "version-update:semver-patch"),
    ]
    for index, (deps, update_type) in enumerate(cases):
        folder = tmp_path / str(index)
        result, outputs, _, _ = run(folder, policy["name"], deps=deps, update_type=update_type)
        assert result.returncode == 0, result.stderr
        assert outputs["decision"] == "review"
        armed = {"labels": ["dependabot-vetted"], "armed": True, "queued": True}
        result, _, calls, state = run(
            folder, "Label held updates for review", state=armed, update_type=update_type
        )
        assert result.returncode == 0, result.stderr
        assert "needs-review" in state["labels"] and "dependabot-vetted" not in state["labels"]
        assert ("major-update" in state["labels"]) == (update_type == "version-update:semver-major")
        result, _, calls, state = run(folder, "Disarm/dequeue the held PR", state=state)
        assert result.returncode == 0, result.stderr
        assert not state["armed"] and not state["queued"]
        assert any("--disable-auto" in call for call in calls)
    result, outputs, _, _ = run(
        tmp_path / "malformed", policy["name"], extra={"DEPENDENCIES_JSON": "{"}
    )
    assert result.returncode == 0 and outputs["decision"] == "review"
    result, outputs, _, _ = run(
        tmp_path / "unknown", policy["name"], ecosystem="unknown", deps=[dependency()]
    )
    assert result.returncode == 0 and outputs["decision"] == "review"
    result, _, _, _ = run(
        tmp_path / "label_failure",
        "Label held updates for review",
        state={"labels": ["dependabot-vetted"], "armed": True, "queued": True},
        extra={"GH_LABEL_FAIL": "1"},
    )
    assert result.returncode != 0
    result, _, _, state = run(
        tmp_path / "label_failure",
        "Disarm/dequeue the held PR",
        state={"labels": [], "armed": True, "queued": True},
    )
    assert result.returncode == 0 and not state["armed"] and not state["queued"]
    result, _, _, _ = run(
        tmp_path / "stuck",
        "Disarm/dequeue the held PR",
        state={"labels": [], "armed": True, "queued": True},
        extra={"GH_STUCK": "1"},
    )
    assert result.returncode != 0
