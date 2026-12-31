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
  - src/propagation/features/matrix.py
  - docs/DECISIONS/0017-live-space-weather-fill-limits.md
verified:
  commit: 9dfcfe4
  date: 2026-12-26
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
When a feed is late, its unpublished hours are null rows that hide older
values from the feature code. The scorer fills them with the newest value for
at most 3 h (solar wind, Dst), 4 h (Kp) or 48 h (F10.7), then leaves the
features null (PRO-34). `filled_hours` is 0 with current feeds. See
docs/serving.md "The space-weather fill" and
docs/DECISIONS/0017-live-space-weather-fill-limits.md.

## Trap 4: bundle bands only, and never an empty feature matrix

Spots on bands the bundle has no model for are dropped before labeling.
`build_feature_matrix` raises a `SchemaError` on an empty target frame, so
the zero-cell and abstaining paths never call it.

## Trap 5: threads and the collector flush

LightGBM starts one thread per host core unless `OMP_NUM_THREADS` matches the
CPU quota. And until PRO-26's timer flush ships, the PSK Reporter collector
flushes on the hour, so a run in the second half of an hour sees spots older
than the 30-minute limit and abstains. See docs/serving.md "Running it".

## Trap 6: horizons share every column except time and solar

Every horizon of a live run reads history and space weather as of
`valid_from`, so `live_feature_matrices` builds the first horizon in full and
gives each later horizon new `window_start`, time and solar columns only
(`retarget_feature_matrix`, PRO-44). Two things keep that equal to
`build_feature_matrix`. First, the builders shift by `h / 3600` hours, which
lands 1 µs after `valid_from` for 3,381 whole-second horizons up to 24 h
(115 s, 3,900 s); every multiple of 900 s is exact, so a horizon off that grid
is built in full. Second, polars computes `sin` on a broadcast literal column
and on a materialized column of two or more rows 1 ulp apart;
`live_feature_matrix` sets `window_start` with `pl.lit`, so the retarget does
too, and a test that compares the two must build its rows the same way.
