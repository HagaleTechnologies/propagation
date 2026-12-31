---
id: decision-dependabot-uv-review
title: Which uv Dependabot updates require manual review?
kind: decision-digest
status: current
maintainer: agent
sources:
  - .github/dependabot.yml
  - .github/workflows/dependabot-auto-merge.yml
  - tests/test_dependabot_config.py
  - tests/test_dependabot_auto_merge.py
verified:
  commit: 7ee2644
  date: 2026-12-31
links:
  - gotcha-codex-gate-and-dependabot
---
PRO-22 records Tony's decision: direct Python dependencies below version 1.0
get individual Dependabot PRs and wait for manual review. Other supported
minor and patch uv updates remain eligible for the existing auto-merge path.

Dependabot groups exclude dependencies by name, not by version. The four
current direct 0.x pins are `dxentity`, `httpx`, `rfc3339-validator`, and
`ruff`. The config test compares this list to direct dependencies in
`uv.lock`, including optional and development dependencies.

The auto-merge workflow checks every dependency in the metadata array, since
the scalar version outputs describe only the first member of a grouped PR.
It admits a uv PR only when all previous and target versions are plain dotted
numeric releases at 1.0 or above. Missing or malformed metadata, unknown
ecosystems, and major updates go to review. A held PR loses
`dependabot-vetted`, receives `needs-review`, and is disarmed and dequeued.
The workflow keeps GitHub Actions minor and patch updates on their existing
admission path.
