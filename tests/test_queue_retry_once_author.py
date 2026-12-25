"""Guard for queue-retry-once.sh's trusted-author re-check (PRO-48).

The Queue Retry Handler re-arms auto-merge once after a merge-group CI failure, but
only for an author that auto-merge-trigger.yml would admit. This test runs
`.github/scripts/queue-retry-once.sh` itself with a stub `gh` on PATH and checks
who gets the retry.

The stub answers each call with the login spelling the real API returns:
`gh pr view --json author` gives `app/<slug>` for a GitHub App bot, while REST
`.user.login` gives `<slug>[bot]`. Serving the CLI spelling on purpose means a
regression back to `--json author` makes the bot cases fail here.
"""

import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / ".github" / "scripts" / "queue-retry-once.sh"
ADMISSION = ROOT / ".github" / "workflows" / "auto-merge-trigger.yml"

REPO = "HagaleTechnologies/propagation"
PR = "104"
HEAD_SHA = "76cb40eac1a38773a255ed2904c87e59774b0a51"
HEAD_SHA12 = HEAD_SHA[:12]
LABEL = f"queue-retry-used:{HEAD_SHA12}"

# Logs each call as one JSON array, then answers it from the files under $STATE.
# `armed` exists while auto-merge is armed and holds the --match-head-commit sha.
# __PY__ is replaced with sys.executable (str.format would need every brace doubled).
STUB_GH = r"""#!/usr/bin/env bash
"__PY__" -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "$@" >> "$GH_LOG"
case "$*" in
  "pr view $PR --repo $REPO --json author --jq .author.login") echo "$CLI_AUTHOR" ;;
  "api repos/$REPO/pulls/$PR --jq .user.login") echo "$REST_AUTHOR" ;;
  "api --paginate repos/$REPO/issues/$PR/labels --jq .[].name") cat "$STATE/labels" ;;
  "api repos/$REPO/rules/branches/main --jq "*) echo true ;;
  "pr view $PR --repo $REPO --json baseRefName --jq .baseRefName") echo main ;;
  "pr view $PR --repo $REPO --json autoMergeRequest --jq .autoMergeRequest != null")
    if [ -f "$STATE/armed" ]; then echo true; else echo false; fi ;;
  "api graphql -f query="*)
    echo '{"data":{"repository":{"pullRequest":{"id":"PR_x","isInMergeQueue":false}}}}' ;;
  "pr merge $PR --repo $REPO --disable-auto") rm -f "$STATE/armed" ;;
  "pr merge $PR --repo $REPO --auto --squash --match-head-commit "*)
    echo "${@: -1}" > "$STATE/armed" ;;
  "label create "*) ;;
  "api --method POST repos/$REPO/issues/$PR/labels -f labels[]="*)
    last="${@: -1}"
    echo "${last#labels[]=}" >> "$STATE/labels" ;;
  "pr comment "*) ;;
  *) echo "stub gh: unexpected call: $*" >&2; exit 99 ;;
esac
"""

DISARM = ["pr", "merge", PR, "--repo", REPO, "--disable-auto"]
REARM = ["pr", "merge", PR, "--repo", REPO, "--auto", "--squash", "--match-head-commit", HEAD_SHA]


def _run_retry(
    tmp_path: Path, cli_author: str, rest_author: str, labels: list[str]
) -> tuple[subprocess.CompletedProcess, list[list[str]], Path]:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    gh = bindir / "gh"
    gh.write_text(STUB_GH.replace("__PY__", sys.executable))
    gh.chmod(gh.stat().st_mode | stat.S_IEXEC)
    state = tmp_path / "state"
    state.mkdir()
    (state / "labels").write_text("".join(f"{name}\n" for name in labels))
    log = tmp_path / "gh.log"
    log.touch()
    env = {
        "PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}",
        "GH_LOG": str(log),
        "STATE": str(state),
        "CLI_AUTHOR": cli_author,
        "REST_AUTHOR": rest_author,
        "GH_TOKEN": "codex-review-pat",
        "READ_TOKEN": "github-token",
        "REPO": REPO,
        "PR": PR,
        "LABEL": LABEL,
        "HEAD_SHA12": HEAD_SHA12,
        "HEAD_SHA": HEAD_SHA,
    }
    proc = subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True)
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    return proc, calls, state


def _armed_sha(state: Path) -> str | None:
    armed = state / "armed"
    return armed.read_text().strip() if armed.exists() else None


def _labels(state: Path) -> list[str]:
    return (state / "labels").read_text().splitlines()


def _assert_rearmed(proc, state: Path) -> None:
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _armed_sha(state) == HEAD_SHA, proc.stdout + proc.stderr
    assert LABEL in _labels(state)


def _assert_refused(proc, calls: list[list[str]], state: Path) -> None:
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _armed_sha(state) is None
    assert LABEL not in _labels(state)
    assert DISARM in calls
    assert not any("--auto" in call for call in calls)


def test_catalyst_pr_is_rearmed_and_labelled(tmp_path):
    proc, calls, state = _run_retry(
        tmp_path, "app/catalyst-cloud-connector", "catalyst-cloud-connector[bot]", []
    )
    _assert_rearmed(proc, state)
    assert REARM in calls


def test_vetted_dependabot_pr_is_rearmed(tmp_path):
    proc, _, state = _run_retry(
        tmp_path, "app/dependabot", "dependabot[bot]", ["dependabot-vetted"]
    )
    _assert_rearmed(proc, state)


def test_unvetted_dependabot_pr_is_not_rearmed(tmp_path):
    proc, calls, state = _run_retry(tmp_path, "app/dependabot", "dependabot[bot]", [])
    _assert_refused(proc, calls, state)


def test_maintainer_pr_is_rearmed(tmp_path):
    proc, _, state = _run_retry(tmp_path, "thagale", "thagale", [])
    _assert_rearmed(proc, state)


def test_unknown_author_is_not_rearmed(tmp_path):
    proc, calls, state = _run_retry(tmp_path, "someone", "someone", [])
    _assert_refused(proc, calls, state)


def test_author_is_read_from_rest(tmp_path):
    proc, calls, _ = _run_retry(
        tmp_path, "app/catalyst-cloud-connector", "catalyst-cloud-connector[bot]", []
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert ["api", f"repos/{REPO}/pulls/{PR}", "--jq", ".user.login"] in calls
    for call in calls:
        for i, arg in enumerate(call[:-1]):
            if arg == "--json":
                assert "author" not in call[i + 1].split(","), call


def _trust_check_body(path: Path) -> list[str]:
    match = re.search(r"is_trusted_author\(\) \{\n(.*?)\n\s*\}\n", path.read_text(), re.S)
    assert match, f"no is_trusted_author() in {path}"
    return [line.strip() for line in match.group(1).splitlines()]


def test_trust_check_matches_admission():
    body = _trust_check_body(SCRIPT)
    assert body == _trust_check_body(ADMISSION)
    assert not any("app/" in line for line in body)
