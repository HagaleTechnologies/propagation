"""Guard for wait-for-codex.yml's severity gate (PRO-49).

An unresolved Codex thread badged P0 or P1, or with no readable "P<n> Badge", must fail
the verdict and must never be auto-resolved, even after a later push touches its file.
P2 and P3 threads keep the old behaviour. pull_request_target and issue_comment run
main's copy of the workflow, so a PR cannot exercise its own change; this test is the
pre-merge check. It runs compute-verdict's real script with a stateful stub `gh` on PATH.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
# WAIT_FOR_CODEX_WORKFLOW points the suite at another copy (e.g. main's) for a red check.
WORKFLOW = Path(
    os.environ.get("WAIT_FOR_CODEX_WORKFLOW")
    or ROOT / ".github" / "workflows" / "wait-for-codex.yml"
)
HEAD = "b" * 40
FINDING = "a" * 40
RUN_STARTED = "2026-12-20T12:00:00Z"
BEFORE = "2026-12-20T11:00:00Z"
CODEX = "chatgpt-codex-connector"
FIRST_COMMENT = "firstComment: comments(first: 1) { nodes { body } }"
SEVERITY_LINE = "::error::Open P0/P1 (or unreadable-severity) Codex finding in "

# Answers every call compute-verdict makes from a JSON state file, mutates it the way
# GitHub would (a reply appends a comment, a resolve flips isResolved), and records the
# calls. firstComment is served only when the query asks for it, so dropping the field
# from the workflow fails the P2 cases. Any other call is recorded and exits 1.
STUB_GH = r"""#!{python}
import json, os, re, sys
args = sys.argv[1:]
path = os.environ["GH_STATE"]
state = json.load(open(path))

def field(name):
    for i, a in enumerate(args[:-1]):
        if a in ("-f", "-F") and args[i + 1].startswith(name + "="):
            return args[i + 1][len(name) + 1:]
    return None

def node(t, first):
    comments = [{{"author": {{"login": c["author"]}}, "createdAt": c["at"],
                 "originalCommit": {{"oid": "{finding}"}}}} for c in t["comments"]]
    n = {{"id": t["id"], "isResolved": t["resolved"], "path": t["path"],
         "comments": {{"nodes": comments}}}}
    if first:
        n["firstComment"] = {{"nodes": [{{"body": t["comments"][0]["body"]}}]}}
    return n

def thread(tid):
    return next(t for t in state["threads"] if t["id"] == tid)

def done(out=None):
    if out is not None:
        print(json.dumps(out))
    json.dump(state, open(path, "w"))
    sys.exit(0)

joined = " ".join(args)
query = field("query") or ""
if args[:1] == ["label"]:
    done()
if args[:2] == ["api", "graphql"] and "reviewThreads" in query:
    start = 0 if field("after") in (None, "null") else int(field("after"))
    page = state["threads"][start:start + 100]
    more = start + 100 < len(state["threads"])
    done({{"data": {{"repository": {{"pullRequest": {{"reviewThreads": {{
        "pageInfo": {{"hasNextPage": more, "endCursor": str(start + 100) if more else None}},
        "nodes": [node(t, "{first}" in query) for t in page]}}}}}}}}}})
if args[:2] == ["api", "graphql"] and "addPullRequestReviewThreadReply" in query:
    thread(field("id"))["comments"].append(
        {{"author": "github-actions", "at": "2099-01-01T00:00:00Z", "body": field("body")}})
    state["replies"].append(field("id"))
    done({{"data": {{}}}})
if args[:2] == ["api", "graphql"] and "resolveReviewThread" in query:
    thread(field("id"))["resolved"] = True
    state["resolved"].append([field("id"), os.environ.get("GH_TOKEN")])
    done({{"data": {{}}}})
if args[:2] == ["api", "graphql"] and "node(id:" in query:
    n = node(thread(field("id")), False)
    done({{"data": {{"node": {{"isResolved": n["isResolved"], "comments": n["comments"]}}}}}})
if "--paginate" in args and "/issues/" in joined and "/comments" in joined:
    done(state["issue_comments"])
if args[:3] == ["api", "-X", "POST"] and "/labels" in joined:
    state["labels"].append(joined)
    done([])
if "/pulls/" in joined and "--jq" in args:
    print(state["head"])
    done()
m = re.search(r"/compare/([0-9a-f]+)\.\.\.([0-9a-f]+)", joined)
if m:
    done({{"merge_base_commit": {{"sha": m.group(1)}},
           "files": [{{"filename": f}} for f in state["touched"]]}})
state["unexpected"].append(args)
json.dump(state, open(path, "w"))
sys.exit(1)
"""


def badge(n: int) -> str:
    return (
        f"**<sub><sub>![P{n} Badge](https://img.shields.io/badge/P{n}-orange?style=flat)"
        "</sub></sub>  Guard the join**\n\nThe join reads a value before it is published."
    )


def thread(tid, path, body, *, resolved=False, author=CODEX, replies=()):
    comments = [{"author": author, "at": BEFORE, "body": body}]
    comments += [{"author": who, "at": BEFORE, "body": "reply"} for who in replies]
    return {"id": tid, "path": path, "resolved": resolved, "comments": comments}


def _script() -> str:
    # PyYAML reads the bare `on:` key as True; only jobs matter here.
    job = yaml.safe_load(WORKFLOW.read_text())["jobs"]["codex-review-response"]
    return next(s for s in job["steps"] if s.get("id") == "compute-verdict")["run"]


def _run(
    tmp_path, threads, touched, *, baseline=None, markers=1, is_marked="true", allow_success="true"
):
    assert shutil.which("jq") is not None, (
        "compute-verdict needs jq on PATH (ubuntu-latest ships it)"
    )
    open_ids = [t["id"] for t in threads if not t["resolved"]]
    codex_ids = [
        t["id"] for t in threads if not t["resolved"] and t["comments"][0]["author"] == CODEX
    ]
    pure = open_ids if baseline is None else baseline
    initiated = codex_ids if baseline is None else [i for i in baseline if i in codex_ids]
    script = _script()
    for name, ids in (("baseline_pure", pure), ("baseline_initiated", initiated)):
        expr = f"'${{{{ steps.baseline.outputs.{name} }}}}'"
        script = script.replace(expr, f"'{json.dumps(ids)}'")
    # A new ${{ }} expression in this step must be handled here, not silently left in.
    assert "${{" not in script
    bindir = tmp_path / "bin"
    bindir.mkdir()
    gh = bindir / "gh"
    gh.write_text(STUB_GH.format(python=sys.executable, finding=FINDING, first=FIRST_COMMENT))
    gh.chmod(0o755)
    state_file, out = tmp_path / "state.json", tmp_path / "github_output"
    marker = {
        "body": f"<!-- codex-review-request head_sha={HEAD} -->",
        "user": {"login": "hagale-agent"},
    }
    state_file.write_text(
        json.dumps(
            {
                "threads": threads,
                "touched": touched,
                "head": HEAD,
                "issue_comments": [marker] * markers,
                "labels": [],
                "replies": [],
                "resolved": [],
                "unexpected": [],
            }
        )
    )
    out.touch()
    env = {
        "PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}",
        "GH_STATE": str(state_file),
        "GITHUB_OUTPUT": str(out),
        "GH_TOKEN": "github-token",
        "RESOLVE_TOKEN": "resolve-token",
        "REPO": "HagaleTechnologies/propagation",
        "PR": "7",
        "HEAD_SHA": HEAD,
        "RUN_STARTED": RUN_STARTED,
        "IS_MARKED": is_marked,
        "TRUSTED_LOGIN": "hagale-agent",
        "ALLOW_SUCCESS": allow_success,
    }
    # GitHub Actions runs `run:` blocks with `bash -e {0}`.
    proc = subprocess.run(
        ["bash", "-e", "-c", script], env=env, capture_output=True, text=True, errors="replace"
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    state = json.loads(state_file.read_text())
    assert state["unexpected"] == []
    outputs = dict(line.split("=", 1) for line in out.read_text().splitlines())
    state["outcome"] = outputs.get("outcome")
    state["log"] = proc.stdout
    state["severity_lines"] = [
        ln for ln in proc.stdout.splitlines() if ln.startswith(SEVERITY_LINE)
    ]
    return state


def _blocked(r, *paths):
    assert r["outcome"] == "failure"
    assert r["labels"] == [] and r["replies"] == [] and r["resolved"] == []
    assert len(r["severity_lines"]) == len(paths)
    for line, path in zip(r["severity_lines"], paths):
        assert f"{SEVERITY_LINE}{path} (thread " in line


def _auto_resolved(r, *ids):
    assert r["outcome"] == "success"
    assert len(r["labels"]) == 1 and f"labels[]=codex-clean:{HEAD[:12]}" in r["labels"][0]
    assert r["replies"] == list(ids)
    assert r["resolved"] == [[i, "resolve-token"] for i in ids]
    assert r["severity_lines"] == []


def test_p1_on_a_touched_file_fails_and_stays_open(tmp_path):
    r = _run(
        tmp_path,
        [thread("T1", "src/propagation/features/build.py", badge(1))],
        ["src/propagation/features/build.py"],
    )
    _blocked(r, "src/propagation/features/build.py")


def test_p0_fails_and_stays_open(tmp_path):
    _blocked(_run(tmp_path, [thread("T1", "src/a.py", badge(0))], ["src/a.py"]), "src/a.py")


@pytest.mark.parametrize(
    "body",
    [
        "Plain text finding with no badge",
        None,
        "**<sub><sub>![p1 badge](x)</sub></sub> lowercase**",
        "**<sub><sub>![PX Badge](x)</sub></sub> garbled**",
    ],
)
def test_unreadable_badge_fails_like_p1(tmp_path, body):
    _blocked(_run(tmp_path, [thread("T1", "src/a.py", body)], ["src/a.py"]), "src/a.py")


@pytest.mark.parametrize("n", [2, 3, 10])
def test_p2_and_lower_on_a_touched_file_auto_resolve(tmp_path, n):
    _auto_resolved(_run(tmp_path, [thread("T1", "src/a.py", badge(n))], ["src/a.py"]), "T1")


def test_first_badge_wins(tmp_path):
    r = _run(tmp_path, [thread("T1", "src/a.py", badge(2) + "\n" + badge(1))], ["src/a.py"])
    _auto_resolved(r, "T1")


def test_p1_on_an_untouched_file_fails(tmp_path):
    _blocked(_run(tmp_path, [thread("T1", "src/a.py", badge(1))], ["src/b.py"]), "src/a.py")


def test_p1_with_a_maintainer_reply_fails(tmp_path):
    r = _run(tmp_path, [thread("T1", "src/a.py", badge(1), replies=["maintainer"])], ["src/a.py"])
    _blocked(r, "src/a.py")


def test_p1_beside_p2_fails_and_resolves_neither(tmp_path):
    r = _run(
        tmp_path,
        [thread("T1", "src/a.py", badge(1)), thread("T2", "src/b.py", badge(2))],
        ["src/a.py", "src/b.py"],
    )
    _blocked(r, "src/a.py")
    assert "src/b.py" not in r["log"]


def test_p1_on_a_rerun_prints_the_severity_line(tmp_path):
    r = _run(tmp_path, [thread("T1", "src/a.py", badge(1))], ["src/a.py"], markers=2)
    _blocked(r, "src/a.py")
    assert "This is a rerun" not in r["log"]


def test_p1_without_head_proof_fails_instead_of_inconclusive(tmp_path):
    r = _run(tmp_path, [thread("T1", "src/a.py", badge(1))], ["src/a.py"], allow_success="false")
    _blocked(r, "src/a.py")


def test_p1_on_the_second_page_of_threads_fails(tmp_path):
    done = [thread(f"R{i}", f"src/r{i}.py", badge(2), resolved=True) for i in range(120)]
    r = _run(tmp_path, done + [thread("T1", "src/late.py", badge(1))], ["src/late.py"])
    _blocked(r, "src/late.py")


def test_p1_resolved_by_a_person_passes(tmp_path):
    r = _run(
        tmp_path,
        [thread("T1", "src/a.py", badge(1), resolved=True), thread("T2", "src/b.py", badge(2))],
        ["src/a.py", "src/b.py"],
    )
    _auto_resolved(r, "T2")


def test_p1_resolved_by_a_person_passes_a_bare_rerequest(tmp_path):
    r = _run(
        tmp_path,
        [thread("T1", "src/a.py", badge(1), resolved=True)],
        ["src/a.py"],
        is_marked="false",
    )
    assert r["outcome"] == "success" and r["severity_lines"] == [] and r["resolved"] == []


def test_human_thread_without_a_badge_is_ignored(tmp_path):
    r = _run(
        tmp_path,
        [
            thread("T1", "src/a.py", "please rename", author="maintainer"),
            thread("T2", "src/b.py", badge(2)),
        ],
        ["src/a.py", "src/b.py"],
        baseline=["T2"],
    )
    _auto_resolved(r, "T2")


def test_p1_new_this_round_keeps_the_new_concern_message(tmp_path):
    r = _run(tmp_path, [thread("T1", "src/a.py", badge(1))], ["src/a.py"], baseline=[])
    assert r["outcome"] == "failure"
    assert "::error::Codex raised 1 new concern(s)" in r["log"]
    assert r["severity_lines"] == []


def test_newline_in_path_stays_on_one_error_line(tmp_path):
    r = _run(tmp_path, [thread("T1", "a\n::add-mask::secret.py", badge(1))], ["x"])
    assert r["outcome"] == "failure"
    assert [ln for ln in r["log"].splitlines() if ln.startswith("::")] == r["severity_lines"]
    assert len(r["severity_lines"]) == 1


def _long_threads(n, comments):
    body = badge(2) + "x" * 1000
    return [
        thread(
            f"PRRT_kwDOOabcdefgh{i:05d}",
            f"src/propagation/features/module_{i:04d}_spaceweather.py",
            body,
            resolved=True,
            replies=[CODEX] * (comments - 1),
        )
        for i in range(n)
    ]


@pytest.mark.parametrize(("n", "comments"), [(300, 1), (1000, 3), (20, 50)])
def test_large_thread_lists_reach_a_verdict(tmp_path, n, comments):
    # PRO-52: jq reads thread pages from a file. Before this fix, main failed at 249
    # one-comment threads and at 20 threads with 50 comments each.
    assert _run(tmp_path, _long_threads(n, comments), [])["outcome"] == "success"


def test_p1_after_300_resolved_threads_fails(tmp_path):
    threads = _long_threads(300, 1) + [thread("T1", "src/late.py", badge(1))]
    _blocked(_run(tmp_path, threads, ["src/late.py"]), "src/late.py")


def _run_baseline(tmp_path, threads):
    job = yaml.safe_load(WORKFLOW.read_text())["jobs"]["codex-review-response"]
    script = next(s for s in job["steps"] if s.get("id") == "baseline")["run"]
    assert "${{" not in script
    bindir = tmp_path / "bin"
    bindir.mkdir()
    gh = bindir / "gh"
    gh.write_text(STUB_GH.format(python=sys.executable, finding=FINDING, first=FIRST_COMMENT))
    gh.chmod(0o755)
    state_file, out = tmp_path / "state.json", tmp_path / "github_output"
    state_file.write_text(
        json.dumps(
            {
                "threads": threads,
                "touched": [],
                "head": HEAD,
                "issue_comments": [],
                "labels": [],
                "replies": [],
                "resolved": [],
                "unexpected": [],
            }
        )
    )
    out.touch()
    env = {
        "PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}",
        "GH_STATE": str(state_file),
        "GITHUB_OUTPUT": str(out),
        "GH_TOKEN": "github-token",
        "REPO": "HagaleTechnologies/propagation",
        "PR": "7",
        "SINCE": RUN_STARTED,
    }
    proc = subprocess.run(
        ["bash", "-e", "-c", script], env=env, capture_output=True, text=True, errors="replace"
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert json.loads(state_file.read_text())["unexpected"] == []
    output = out.read_text()
    return tuple(
        json.loads(output.split(f"{name}<<{marker}\n", 1)[1].split(f"\n{marker}", 1)[0])
        for name, marker in (
            ("baseline_pure", "BASELINE_EOF"),
            ("baseline_initiated", "BASELINE_EOF2"),
        )
    )


def test_baseline_splits_pure_and_initiated(tmp_path):
    threads = [
        thread("T1", "src/a.py", badge(2)),
        thread("T2", "src/b.py", badge(2), resolved=True),
        thread("T3", "src/c.py", badge(2), author="maintainer"),
        thread("T4", "src/d.py", badge(2), replies=["maintainer"]),
    ]
    assert _run_baseline(tmp_path, threads) == (["T1"], ["T1", "T4"])


def test_baseline_reads_300_threads(tmp_path):
    threads = [thread(f"T{i}", f"src/{i}.py", badge(2), replies=[CODEX, CODEX]) for i in range(300)]
    pure, initiated = _run_baseline(tmp_path, threads)
    assert len(pure) == len(initiated) == 300


def test_unbadged_thread_started_by_github_actions_is_never_auto_resolved(tmp_path):
    # Only Codex-started threads block, as for new_count, but resolvable also admits
    # threads github-actions started; the severity filter keeps an unbadged one open.
    r = _run(
        tmp_path, [thread("T1", "src/a.py", "status note", author="github-actions")], ["src/a.py"]
    )
    assert r["outcome"] == "success" and r["replies"] == [] and r["resolved"] == []


CHECK = "Codex review clean (gate before expensive downstream jobs)"
CHECK_STUB = """#!/usr/bin/env bash
"{python}" -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "$@" >> "$GH_LOG"
case "$*" in
  *"--paginate"*"check-runs"*) echo '{{"check_runs": [{{"id": 99, "name": "{check}", \
"external_id": "123", "started_at": "{at}"}}]}}' ;;
esac
"""


def test_failure_outcome_completes_the_named_check_as_failure(tmp_path):
    job = yaml.safe_load(WORKFLOW.read_text())["jobs"]["codex-review-response"]
    step = next(s for s in job["steps"] if s["name"] == "Update the check-run")
    assert "steps.compute-verdict.outputs.outcome != 'inconclusive'" in step["if"]
    bindir = tmp_path / "bin"
    bindir.mkdir()
    gh = bindir / "gh"
    gh.write_text(CHECK_STUB.format(python=sys.executable, check=CHECK, at=BEFORE))
    gh.chmod(0o755)
    log = tmp_path / "gh.log"
    log.touch()
    env = {
        "PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}",
        "GH_LOG": str(log),
        "GH_TOKEN": "app-token",
        "REPO": "HagaleTechnologies/propagation",
        "PR": "7",
        "HEAD_SHA": HEAD,
        "RUN_ID": "1",
        "OUTCOME": "failure",
    }
    subprocess.run(["bash", "-e", "-c", step["run"]], env=env, check=True)
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    [patch] = [c for c in calls if c[:3] == ["api", "-X", "PATCH"]]
    assert patch[3] == "repos/HagaleTechnologies/propagation/check-runs/99"
    assert "status=completed" in patch and "conclusion=failure" in patch
    label = f"repos/HagaleTechnologies/propagation/issues/7/labels/codex-clean:{HEAD[:12]}"
    assert ["api", "-X", "DELETE", label] in calls
