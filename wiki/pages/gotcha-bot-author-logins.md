---
id: gotcha-bot-author-logins
title: Why does a bot's login not match `dependabot[bot]` in a gh script?
kind: gotcha
status: current
maintainer: agent
sources:
  - .github/scripts/queue-retry-once.sh
  - .github/workflows/auto-merge-trigger.yml
  - .github/workflows/wait-for-codex.yml
  - tests/test_queue_retry_once_author.py
verified:
  commit: 2fe5ea6
  date: 2026-12-25
links:
  - gotcha-codex-gate-and-dependabot
  - overview
---
GitHub spells a GitHub App bot's login three different ways, depending on
which API you ask. The trusted-author checks in this repo compare against the
`[bot]` form, so reading the author from the wrong API silently refuses every
bot.

## Symptom

- A Catalyst or vetted Dependabot PR fails a merge-group CI run and the Queue
  Retry Handler disarms and dequeues it instead of retrying. The run log shows
  a notice like `PR #104's author (app/catalyst-cloud-connector) is no longer
  trusted`. No retry, no `queue-retry-used` label, no comment.
- Before PRO-48, `.github/scripts/queue-retry-once.sh` did this to every bot
  PR. It was latent: no handler run had reached that step yet.

## Cause and workaround

- **Three spellings.** For the same author:
  - `gh pr view --json author` and `gh pr list --json author` give
    `app/<slug>`, for example `app/catalyst-cloud-connector` or
    `app/dependabot`.
  - GraphQL `author.login` gives the bare `<slug>`.
  - REST `.user.login` and the webhook's `pull_request.user.login` give
    `<slug>[bot]`, for example `catalyst-cloud-connector[bot]`.
  - A human login such as `thagale` is the same in all three.
- **Compare only against the `[bot]` form, and read it from REST or the
  webhook.** `queue-retry-once.sh` reads
  `gh api repos/$REPO/pulls/$PR --jq .user.login`. Admission in
  `auto-merge-trigger.yml` reads the webhook's `pull_request.user.login`. Both
  feed the same `is_trusted_author` body, and
  `tests/test_queue_retry_once_author.py` asserts the two bodies stay
  identical. Do not add `app/...` spellings to the predicate.
- **A test stub must serve each call the spelling the real call returns.** A
  stub that answers `--json author` with `catalyst-cloud-connector[bot]` hides
  this bug. `tests/test_queue_retry_once_author.py` serves `app/<slug>` for the
  CLI call and `<slug>[bot]` for REST, so a regression to the CLI read fails.
- `wait-for-codex.yml:629-632` documents the same mismatch: its
  `codex-review-response` job compares the webhook's
  `chatgpt-codex-connector[bot]` login rather than GraphQL's.
