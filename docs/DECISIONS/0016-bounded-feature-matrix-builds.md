# 0016: The feature-matrix history stage runs in 24-hour target-time chunks

## Status

Accepted (PRO-36). Builds on [[0009]] (docs/DECISIONS/0009-gbt-training-within-a-memory-budget.md),
which bounded `GBTModel.fit` and `predict` and measured the matrix build as
the pipeline's largest remaining peak.

## Context

PRO-32 measured every retrain step in its own child process. At 2,622,643
label rows `build_feature_matrix` peaked at 8,940 MiB (3.4 KB a row), above
the 6,512 MiB fit. The history stage dominated: at 1,071,670 rows the stage
high-water marks were same_cell + reverse_path 1,451 MiB, adjacent_band
2,342 MiB and adjacent_cell 4,642 MiB. adjacent_cell expands every target
into up to 8 neighbour anchors (`_relation_via_expanded_anchors` in
`src/propagation/features/history.py`), so its intermediates scale with the
whole month of targets.

## Decision

- **Chunk the whole history body by target time.** `add_history_features`
  (and `build_feature_matrix`, which forwards it) takes a keyword-only
  `bounded: bool = True`. The bounded path splits the shifted, time-sorted
  targets into 24-hour chunks starting at the earliest target. Each chunk
  runs the unchanged six-relation body (`_history_body`) against history in
  `[chunk_start - 24h, chunk_end)`. Every trailing window and the
  same-hour-yesterday lookup reach at most 24h back
  (`_MAX_LOOKBACK`, guarded by a test against `_LOOKBACKS`), so each chunk
  sees exactly the history rows the full computation would use. The chunk
  outputs are concatenated in ascending order. All rows sharing a
  `window_start` land in one chunk, so that order is the input order.
- **Hoist `band_wide_src`.** The per-(band, window_start) aggregate is built
  once over the whole history and shared by every chunk. Re-aggregating it
  per chunk changed `band_wide_snr_3h`/`_24h` on 23,389 of 1,000,000 rows by
  up to 1.4e-14 in the plan's prototype, because polars' `group_by().mean()`
  float sums are not stable under slicing.
- **Unsorted targets fall back.** When the targets are not sorted by
  `window_start`, or `bounded=False`, the body runs once over the whole frame,
  which is the pre-PRO-36 code. `build_feature_matrix` always passes sorted
  targets: `add_spaceweather_features` sorts by `window_start`.
- **`bounded=False` stays as the comparison baseline.** The equality and
  memory-ratio tests compare against it.
- **Measure with the PRO-32 harness.** `scripts/measure_step_memory.py`
  gained `--matrix-impl current,bounded` (one child per implementation) and
  `--max-label-rows N`. The parent now builds `labels.parquet` in its own
  child before any step that needs it. The matrix child refuses to run
  without it, so label generation no longer inflates the matrix peak.

## Measurements

`OMP_NUM_THREADS=2 uv run python scripts/measure_step_memory.py --spots 60000 --max-label-rows 1000000 --steps labels,matrix --matrix-impl current,bounded`,
run for PRO-36 on 2026-12-27 in a container with a 9,214 MiB cgroup limit:

| step | rows | peak_mib | mib_per_1k_rows | wall_s |
|---|---:|---:|---:|---:|
| labels | 1,000,000 | 983.0 | 0.98 | 1.11 |
| matrix current | 1,000,000 | 5,174.3 | 5.17 | 134.53 |
| matrix bounded | 1,000,000 | 1,582.3 | 1.58 | 139.52 |

The bounded build peaks at 0.306 of the current one. At 200,000 labels
(`--spots 16000 --max-label-rows 200000`, from
`tests/features/test_matrix_bounded.py::test_matrix_memory_ratio_200k`) the
figures were 1,367.4 MiB current and 426.7 MiB bounded, ratio 0.312. A
second 1M run, through the slow test
`tests/features/test_matrix_bounded.py::test_matrix_memory_ratio_1m`,
measured 4,728.0 MiB current and 1,619.1 MiB bounded, ratio 0.342: the
current leg's peak varies by about 10% between runs. The
plan's prototype measured 4,208.1 vs 1,397.8 MiB at 1M rows (0.332) with the
same chunking.

Wall time: 1.04x at 1M rows here (134.5 s to 139.5 s), and about 1.5x at
200k rows. The ticket bounds memory, not time.

The 2.6M-row full-month figure was not re-measured: the current leg would
pass the container's 9.2 GiB limit. Chunk intermediates scale with chunk
width and history density, not total rows, so the ratio should hold or
improve at month scale. That is extrapolation, not measurement.

## Equality

The bounded matrix equals the current matrix in schema, column order, row
count and row order, and bit for bit in every column except the three
`band_wide_snr_*` columns, where they agree within 1e-9. Those three columns
roll over per-band SNR means that are not on the 0.5 dB grid real
`snr_ft8eq_p50` values have. On them polars' `rolling_sum_by(...).over()`
is not reproducible run to run: two runs of the current build on the same
60,000-label frame gave unequal values in these columns, and the bounded vs
current difference there was at most 2.8e-14. No build can be bit-equal to
another run there. The small edge-case tests in `tests/features/test_history_bounded.py`
are bit-exact on every column.

## Alternatives dropped

- **Chunk only the two adjacent relations.** The prototype computed
  adjacent_band and adjacent_cell in chunks up front and held their full
  outputs while the other relations ran. It peaked at 4,427.9 MiB at 1M rows,
  worse than the unchunked 4,208.1 MiB.
- **Per-chunk `band_wide_src`.** Broke equality by up to 1.4e-14 on 23,389
  of 1M rows (see above). Hoisting costs nothing: the aggregate has one row
  per band and window.
- **Parquet spilling and the polars streaming engine.** Not needed: chunking
  alone reaches a 0.31 ratio, and both would change float summation order.
- **Pinning `POLARS_MAX_THREADS`.** The prototype ratio was 0.332 at the
  default thread count and 0.328 at 2 threads.

## Consequences

- Every caller gets the bounded path by default: training, evaluation
  scripts and the live scorer (`src/propagation/serving/score.py`). No caller
  changes its call.
- A new lookback longer than 24h must raise `_MAX_LOOKBACK`;
  `test_max_lookback_constant_covers_lookbacks` fails until it does.
- `scripts/measure_step_memory.py` matrix figures are now lower than
  PRO-32's for the same inputs, because labels are no longer built inside
  the measured child.
