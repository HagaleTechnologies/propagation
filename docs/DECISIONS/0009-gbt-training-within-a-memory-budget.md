# 0009: GBT training within a memory budget (PRO-32)

## Status

Accepted.

## Context

ADR 0007 records five attempts to retrain with RBN data. Three failed on
memory: one was killed by the system, and two were stopped at 17.7 and
20.3 GB. The record blamed the feature matrix and the training data together
and never separated the steps. `GBTModel.fit` copied the whole matrix to
numpy, after a full `sort("window_start")` copy, and `predict` built one
array for the whole evaluation frame.

## Measured attribution

`scripts/measure_step_memory.py` runs each step on fixed-seed synthetic data
in its own fresh child process and reports peak RSS. Run at its defaults
(50,000 synthetic spots, about 1.73M label rows, 500,000 P.533 rows over 480
unique path/month/hour keys) on 2026-12-23, in a container with a 12 GiB
cgroup cap and 6 CPUs, `OMP_NUM_THREADS=2`:

| step | rows | peak_mib | mib_per_1k_rows | wall_s |
|---|---:|---:|---:|---:|
| labels | 1,730,055 | 839.4 | 0.49 | 0.94 |
| matrix | 1,730,055 | 8,043.0 | 4.65 | 305.00 |
| fit-legacy | 1,730,055 | 4,359.7 | 2.52 | 29.11 |
| fit-batch | 1,730,055 | 715.7 | 0.41 | 21.11 |
| p533 | 500,000 | 247.6 | 0.50 | 56.12 |

- `labels` includes generating the synthetic spots; its wall time covers only
  `build_receiver_uptime` + `build_universe` + `build_labels`.
- `matrix` is `build_feature_matrix` plus reading the labels. It is the
  largest step, about 1.8x the old fit.
- `fit-legacy` is the pre-PRO-32 algorithm, frozen as `fit_legacy` in the
  script so the comparison does not drift. `fit-batch` is
  `GBTModel().fit(parquet_paths=[...])` on the same file: 0.16x the legacy
  peak.
- `p533` cannot explain a multi-GB spike. Its Python-side cost grows with
  uncached keys (the planning research measured about 2 KB per key and 62 MiB
  per `iturhfprop` subprocess), and a bounded-key run cannot show that growth.

The test suite repeats the fit comparison at 1M rows on two Parquet files
(`tests/models/test_gbt_memory.py::test_fit_memory_ratio_1m`, which prints
both figures). In the same container it printed: legacy in-memory fit peak
2,461.0 MiB, batch Parquet fit peak 729.6 MiB, ratio 0.296. The 5M-row version is marked `slow` and skips below a 16 GiB
memory limit, because the legacy leg extrapolates to about 12 GB. Run alone
at 5M rows in the 12 GiB container, the batch leg peaked at 2,147.1 MiB,
about 0.18x the legacy leg's extrapolated peak.

## Decision

1. `GBTModel.fit(parquet_paths=[...])` trains through a `lightgbm.Sequence`
   (`_ParquetSequence` in `src/propagation/models/gbt.py`) over time-ordered
   Parquet files. It reads 100,000-row float64 batches, reads `open` and
   `sample_weight` once as narrow columns, and serves the binning sampler's
   single rows from a block cache. The full matrix is never in memory.
2. The time tail is unchanged. The last 15% of rows by time is the
   early-stopping set and the isotonic calibration set and never fits trees.
   The Parquet path checks that `window_start` is non-decreasing across the
   files in the given order and refuses otherwise, pointing at the in-memory
   path, which sorts.
3. The in-memory `fit(frame)` path stays for small frames. It now skips the
   sort when `window_start` is already sorted, as `build_feature_matrix`
   output always is.
4. `predict(features, batch_size=100_000)` scores in row batches. The result
   equals a single-batch call in value and order.
5. `scripts/eval_m3.py` logs `peak_rss_mib=` after each GBT fit and at the
   end of the run (`propagation.memory.peak_rss_mib`).

Training parameters are unchanged. The Parquet path's Datasets set
`data_random_seed` to `_LGB_PARAMS["seed"]` (42), which fixes the rows the
binning sampler picks. LightGBM's Sequence sampler reads only dataset
parameters and `seed` is not one, so without this setting it would sample
at LightGBM's default `data_random_seed` of 1 whatever `seed` says. Below
LightGBM's 200,000-row binning sample the two paths give identical models
(the 200k-row test shows a held-out log-loss delta of 0.000000); above it
they sample different rows, so tests compare quality, not bytes.

## Ticket steps not taken

- **32-bit floats.** Planning measured float32 input moving 200k-row
  held-out log loss by up to +0.0027, above the ticket's own 0.001
  equivalence bound. The float64 batch path already meets the memory target
  with margin, and lightgbm 4.7 rejects float32 sampled rows from a Sequence.
- **Freeing the frame once the Dataset exists.** Every in-process caller
  (`eval_m3.py`, `train_bundle.py`, `eval_storm_case_studies.py`) holds the
  matrix frame across `fit`, so freeing inside `fit` releases nothing. Only
  the Parquet path can avoid holding the data, and it never loads it.

## Consequences

- Bounded training alone does not make a full RBN month fit end to end: the
  matrix build is now the largest peak. A follow-up ticket covers it (team
  PRO, id `8591df1a-3749-4d7e-8b9e-e84bea42069e`, "Model developers should be
  able to build a full-RBN-month feature matrix within a set memory limit,
  so that bounded training works end to end").
- `eval_m3.py` and `train_bundle.py` still fit in memory. Rewiring them to
  persist the matrix and call `fit(parquet_paths=...)` waits on that
  follow-up, since it buys no end-to-end win before then.
- The full RBN retrain ADR 0007 deferred remains a human step on a local
  machine: persist the matrix with `write_parquet`, then
  `GBTModel().fit(parquet_paths=[...])`.
