---
id: gotcha-gbt-batch-loading
title: What will bite you about training LightGBM from Parquet batches within a memory limit?
kind: gotcha
status: current
maintainer: agent
sources:
  - src/propagation/models/gbt.py
  - src/propagation/memory.py
  - scripts/measure_step_memory.py
  - docs/DECISIONS/0009-gbt-training-within-a-memory-budget.md
verified:
  commit: 889762f
  date: 2026-12-23
links:
  - gotcha-model-bundles
  - gotcha-eval-rules
---
Traps found while adding `GBTModel.fit(parquet_paths=[...])` (PRO-32). The
decision and the measured per-step table live in
docs/DECISIONS/0009-gbt-training-within-a-memory-budget.md; this page only
records what a future session would trip on.

## Trap 1: LightGBM ignores a cgroup CPU quota

LightGBM starts one OpenMP thread per visible core. In a container with a
2-CPU quota and 32 visible cores, a 3,000-row fit took 861.9 s instead of
0.27 s. Set `OMP_NUM_THREADS` in any child process that trains:
tests/conftest.py, tests/models/_mem_driver.py and
scripts/measure_step_memory.py all do.

## Trap 2: `lgb.Sequence` reads have a fixed shape

- Single-row reads must return float64. lightgbm 4.7 rejects float32 rows
  with `sample_data[0] type float32 is not double`.
- Sampled indices arrive as `np.int32`, not Python `int`.
- The Sequence's `batch_size` attribute sets the size of LightGBM's push
  batches, so it is also the read size.
- Return copies for single rows. The sampler keeps up to 200,000 rows, and
  views into a cached batch keep every batch they came from alive.

## Trap 3: equivalence holds only below the binning-sample cap

LightGBM samples at most 200,000 rows (`bin_construct_sample_cnt`) to pick
bin edges. Below that cap the Parquet path and the in-memory path bin every
row and give identical models (the 200k-row test shows a log-loss delta of
0.000000). Above it the two paths sample different rows, so compare quality,
never bytes. A valid Dataset built with `reference=` does no sampling.

## Trap 4: peak RSS only goes up

`ru_maxrss` is a high-water mark (KiB on Linux, bytes on macOS). Measure each
step in a fresh child process, or an earlier, larger step hides a later one.

## Trap 5: the fit is not the largest step

At 1.73M label rows `build_feature_matrix` peaks near 8 GB, about twice the
old in-memory fit. Bounded fitting alone does not make a full RBN month fit
in memory end to end; the matrix build has its own follow-up ticket.
