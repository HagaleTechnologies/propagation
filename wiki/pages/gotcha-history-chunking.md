---
id: gotcha-history-chunking
title: What will bite you about chunking the history-feature build by time?
kind: gotcha
status: current
maintainer: agent
sources:
  - src/propagation/features/history.py
  - src/propagation/features/matrix.py
  - scripts/measure_step_memory.py
  - docs/DECISIONS/0016-bounded-feature-matrix-builds.md
verified:
  commit: 7869937
  date: 2026-12-27
links:
  - gotcha-gbt-batch-loading
---
Traps found while bounding `build_feature_matrix` memory with 24-hour
target-time chunks (PRO-36). The decision and the measured table live in
docs/DECISIONS/0016-bounded-feature-matrix-builds.md.

## Trap 1: group_by float means are not stable under slicing

Re-aggregating `band_wide_src` per chunk changed `band_wide_snr_*` by up to
1.4e-14. Build any aggregate over shared history once and pass it to every
chunk. Do not re-aggregate it per slice.

## Trap 2: band-wide SNR is not reproducible even unchunked

On SNR values off the 0.5 dB grid, `rolling_sum_by(...).over()` gives
results that differ in the last bits between
two runs on the same frame. Real
`snr_ft8eq_p50` is integer dB plus integer offsets, then a median, so it sits
on the 0.5 grid and the per-cell relations are exact. The per-band means
behind `band_wide_snr_*` are not on that grid. Compare those three columns
with a tolerance. Build test fixtures with 0.5 dB SNR and 15-minute
`window_start` values, or even the unchunked build will not equal itself.

## Trap 3: chunked output keeps input order only for sorted targets

Filtering targets per chunk and concatenating the chunks in order rebuilds
the input order only when targets are sorted by `window_start`.
`add_history_features` falls back to the unchunked body for unsorted
targets. `build_feature_matrix` is safe because `add_spaceweather_features`
sorts its output.

## Trap 4: the spots-to-labels curve is superlinear

16,000 synthetic spots give about 220,000 labels and 60,000 give about
2.37 million. Exact-size fixtures must slice the sorted labels
(`--max-label-rows`), not tune `--spots`.

## Trap 5: a child's ru_maxrss starts at its parent's high-water mark

On Linux a spawned child reports `ru_maxrss` no lower than the spawning
process's peak RSS. A test that builds big frames inside the pytest process
inflates every later child-process memory test in the same session: the
PRO-32 fit test's batch leg read 1,765.4 MiB instead of about 660 MiB after
an in-process 200k matrix build. Build large fixtures in a child too.

## Trap 6: polars 2 renamed Series.argmax

It is `Series.arg_max` in polars 2.x.

## Trap 7: timedelta arithmetic on a zone-aware datetime is wall-clock

`Series.min()` on a zone-aware `window_start` column returns a Python
datetime with its zone. Adding or subtracting a `timedelta` there moves the
wall clock, so across a DST change "24 hours back" is 23 or 25 elapsed
hours. The rolling windows and the yesterday lookup reach back 24 elapsed
hours, so wall-clock chunk edges dropped valid history. Chunk edges are
integer microseconds from `dt.epoch("us")` instead.
