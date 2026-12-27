---
id: gotcha-publishing
title: What will bite you when publishing prediction surfaces to the stable latest.json.gz path?
kind: gotcha
status: current
maintainer: agent
sources:
  - src/propagation/serving/publish.py
  - src/propagation/serving/cycle.py
  - docs/publishing.md
verified:
  commit: 10dfddc
  date: 2026-12-27
links:
  - interface-prediction-surface
  - gotcha-live-scoring
---
Traps behind the publisher `python -m propagation.serving.cycle` (PRO-30).
The operator rules, file layout, `status.json` format and failure table live
in docs/publishing.md; this page only records why the code is shaped the way
it is.

## Trap 1: `gzip.compress(mtime=0)` is not byte-stable across platforms

`gzip.compress` writes zlib's platform code as the gzip OS byte (03 on
Linux), so the same surface gives different bytes on different hosts.
`gzip.GzipFile(filename="", mtime=0)` writes ff. The publisher uses
`GzipFile` with sorted, compact JSON, so every file starts
`1f8b08000000000002ff` and its bytes depend only on content. The "same
content" check still compares parsed JSON, not bytes. See docs/publishing.md
"Design decisions".

## Trap 2: a live rerun in the same slot is always `slot_taken`

The permanent file is named by `valid_from` and never rewritten. A live
rerun inside one 15-minute slot always differs from the first run, because
`generated_at` is the run's own clock, so it is refused with exit 1. Wait for
the next slot; do not delete the permanent copy to force it. See
docs/publishing.md "Failure modes".

## Trap 3: replaying with `live` space weather silently nulls 11 features

The live SWPC feeds hold only recent values. A month back, every
space-weather input is `missing`, which does not abstain by design, so the
surface comes out with 11 null features and real-looking probabilities.
`--replay` therefore refuses `--space-weather live` (exit 64) and needs a
Parquet frame. See docs/publishing.md "Replays".

## Trap 4: a host clock that ran ahead pins the pointer

`latest.json.gz` never moves back in time. If the host clock jumps ahead and
a cycle publishes a future slot, every real cycle after it is
`older_than_latest` until that time comes. Retention takes the earlier of the
pointer's time and the clock, so it does not delete a week of real files, but
the pointer stays stuck. Fix the clock, delete `latest.json.gz` and the
future `surface-*` files by hand, and the next cycle republishes. This is
also why a live cycle refuses `--now`. See docs/publishing.md "Failure
modes".

## Trap 5: an argument used after the pointer moves must be checked before it

`publish()` writes the permanent copy, moves `latest.json.gz`, then prunes and
writes `status.json`. Anything that can raise in those last two steps leaves a
moved pointer and a stale `status.json`, and it repeats every cycle. PRO-40
found one: `now - timedelta(days=keep_days)` overflows above about 739,000
days, so `--keep-days 999999` crashed after the pointer moved. The bound
(`MAX_KEEP_DAYS`, see docs/publishing.md "The command") is now checked by the
argument parser, at the top of `publish()` and in `prune()`, before any read
or write. A new retention or status argument needs the same up-front check.

A failed read and a failed write share the `write_error` reason, so the
`failed:` line names the operation (`reading` or `writing`) and the file that
failed. Set both before each `read` or `put` in `publish()`, never after it.
See docs/publishing.md "Failure modes".
