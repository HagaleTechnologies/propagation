---
id: gotcha-live-scoring
title: What will bite you when scoring a live prediction surface from recent spots?
kind: gotcha
status: current
maintainer: agent
sources:
  - src/propagation/serving/score.py
  - docs/serving.md
  - docs/SPEC-contract-notes.md
verified:
  commit: 889762f
  date: 2026-12-24
links:
  - interface-prediction-surface
  - subsystem-data-pipeline
  - gotcha-model-bundles
---
Traps behind the live scorer `python -m propagation.serving.score` (PRO-29).
The operator rules live in docs/serving.md and the consumer-facing `inputs`
block and live population in docs/SPEC-contract-notes.md "Live surfaces";
this page only records why the code is shaped the way it is.

## Trap 1: one future spot adds cells

A spot after the scoring time can make its receiver a monitor for an earlier
window, which creates negative labels and so new cells. Dense data hides
this: a scorer without the `ts <= now` filter still matched on dense
synthetic files. The filter runs inside `score()`, not only in the reader,
and the test crafts one future monitor spot to prove it. See docs/serving.md
"What it reads".

## Trap 2: 24 hours of history is not enough

Receiver uptime pads spots 30 minutes before their window, and
`same_hour_yesterday_open` reads the label at `valid_from` − 24h. Reading
only 24 hours turns that feature from 0 into null. The scorer reads 24h30m.

## Trap 3: the live space-weather frame ends 1 to 2 hours behind `now`

`fetch_swpc_live` uses finished periods only. Since PRO-23 the feature code
reads the newest finished period directly (ADR 0012, see
[[gotcha-spaceweather-availability]]), so those rows feed the "now" features.
The scorer still bridges each fresh input's newest value up to the anchor
hour, never into interior gaps, and records `filled_hours`; with current
feeds that changes no feature. The bridge stays until PRO-34 removes it. See
docs/serving.md "The space-weather bridge".

## Trap 4: bundle bands only, and never an empty feature matrix

Spots on bands the bundle has no model for are dropped before labeling.
`build_feature_matrix` raises a `SchemaError` on an empty target frame, so
the zero-cell and abstaining paths never call it.

## Trap 5: threads and the collector flush

LightGBM starts one thread per host core unless `OMP_NUM_THREADS` matches the
CPU quota. And until PRO-26's timer flush ships, the PSK Reporter collector
flushes on the hour, so a run in the second half of an hour sees spots older
than the 30-minute limit and abstains. See docs/serving.md "Running it".
