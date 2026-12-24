# 0011: Model-vs-P.533 comparisons use shared cells, a day-level 95% interval and cqdx's adoption rule

## Status

Accepted.

## Context

The M2 and M3 reports (`headline_table.csv`) give Brier score, log loss and a
row count per model, each scored on that model's own non-null rows. Three
gaps followed from that, all raised in PRO-33:

- Spots on the same UTC day are strongly correlated. Millions of rows can
  hold only a few independent days, and nothing measured that. A row-level
  standard error shrinks tenfold when every row is copied 100 times; the
  evidence has not changed.
- P.533 abstains on some cells, so the headline compared models on
  different row sets and never said how many rows P.533 left out.
- `ARCHITECTURE.md` section 6 asks for PR-AUC. `metrics.pr_auc_score`
  existed, took no weights, and was called only from tests.

cqdx's rule for adopting this model needs a 95% interval over whole days.
Its thresholds existed only in the ticket. This ADR is their normative
record.

## Decision

`src/propagation/eval/compare.py` builds the comparison.
`scripts/eval_m2.py` and `scripts/eval_m3.py` print it and write it to two
new files. `headline_table.csv` and every published number stay as they are.

**Definitions.**

| Measure | Definition |
|---|---|
| Shared cells | Rows where every compared model (gbt, p533, climatology) has a non-null, non-NaN `p_open`. `left out` = total rows minus shared rows. The per-model count is the number of rows where that model is null. |
| Brier | Weighted mean of `(p - open)^2` over shared rows. |
| Log loss* | Weighted mean of `-(open*ln p + (1-open)*ln(1-p))` with `p` clipped to **[0.005, 0.995]**. Used only here. The headline keeps `metrics.log_loss_score` with its 1e-12 clip. |
| Relative change | `sum(candidate loss) / sum(baseline loss) - 1` over the rows in scope. Negative means the candidate (gbt) is better. |
| 95% interval | Percentile bootstrap (2.5th and 97.5th, numpy's default linear method) over UTC days. 10,000 draws, `numpy.random.default_rng(seed)`, default seed **20240510**. Both models' rows for a day always move together. Every draw counts: a draw whose days give the baseline zero loss is +inf when the candidate lost anything and 0 when neither did. A bound that falls among the +inf draws is undefined (empty cell, `null`), so it fails adoption condition 3. |
| Day | The UTC day of `window_start`, the forecast target window. The same for every horizon. |
| PR-AUC | `metrics.pr_auc_score` (average precision) with the same row weights. Point estimate per band and horizon, no interval. Empty when the slice has no open or no closed shared row. |
| Eligible | At least **5,000** shared pairs, **250** with `open = 1` and **250** with `open = 0` (raw row counts, not weighted sums). |

**Readings chosen.**

1. The statistic is a ratio of sums, so each day reduces to weighted sums
   first. Copying every row of a day multiplies both sums by the same
   factor, which leaves the interval unchanged (to float tolerance; summation
   order differs, measured 1.1e-16).
2. Draws are a multinomial count matrix (how often each day is drawn), and
   resampled sums are one matrix product. Brier, log loss and the reference
   comparison in one scope share the draw matrix, so they are paired.
3. Each scope (overall and each band and horizon slice) draws its own days
   with a fresh `default_rng(seed)`. A scope's interval depends only on its
   own day table and the seed.
4. Identical numbers for the same seed hold for one NumPy version. NumPy does
   not promise identical random streams across versions.
5. Pairing is by position and checked by key: each model's prediction frame
   must have the evaluation frame's height and the same
   `window_start, tx_field, rx_field, band` in the same order, or the run
   raises `ValueError` naming the model.
6. Weights are opt-in (`weight_col`). The drivers pass none, so every
   evaluation row weighs 1. A `sample_weight` column is never picked up on
   its own; it belongs to training.
7. The overall scope in M3 pools every band and horizon in the run. In M2 it
   is the `overall` slice; `storm` and `quiet` get intervals and no verdict.
8. A scope with **fewer than 14** UTC days adds a warning
   (`UserWarning` and a `Warning:` line in the printed block). The verdict is
   still computed: the ticket says warn, not refuse.

**Adoption rule (gbt vs p533).** The verdict is `met` only when all hold:

1. The overall scope is eligible.
2. The overall relative change is **at least 5% better** (`rel_change <= -0.05`)
   in Brier and in log loss*.
3. Each of those two 95% intervals **excludes zero** (`ci_high < 0`).
4. **No eligible band and horizon slice has gbt Brier more than 0.02 above
   p533 Brier** (absolute Brier points, from the slice's point estimates).
   Exactly 0.02 passes.
5. At least one band and horizon slice is eligible.

Otherwise the verdict is `not met`, with one line per failed condition that
names the failing band and horizon. Ineligible slices are listed as skipped
and do not fail condition 4. A missing value fails its condition. The
thresholds are inclusive in the direction "at least" implies, with a 1e-12
float allowance. The stricter reading of condition 3 (the interval's upper
end at or below -5%) was not chosen; `check_adoption_rule` holds the rule in
one function, so changing the reading touches one place.

**Files.** Each run overwrites (does not append to):

- `comparison_table.csv`: one row per scope, model pair and measure, with
  columns `scope,band,horizon_hours,candidate,baseline,measure,candidate_value,baseline_value,abs_diff,rel_change,ci_low,ci_high,n_pairs,n_open,n_closed,n_days,n_left_out,eligible`.
  Floats have 6 decimals; an empty cell means "not defined".
- `comparison.json`: full-precision values (NaN written as `null`), the run
  settings (seed, draws, interval, clip, weight column), the shared-cell
  counts, the verdict with its failures and skipped slices, and the warnings.

M2 writes both next to each `data/reports/m2/<slice>/headline_table.csv`.
M3 writes them once at `data/reports/m3/`. Both are written with a temporary
file and `os.replace`.

## Consequences

- `headline_table.csv`, `src/propagation/eval/report.py`, ADR 0005 and
  ADR 0006 are unchanged. P.533 is still scored on its own rows in the
  headline; only the new files use the shared set.
- The comparison's log loss differs from the headline log loss by design.
  ADR 0005's P.533 log loss of 4.589 uses the 1e-12 clip; the 0.005 clip
  caps a confident miss at `-ln(0.005) = 5.30` per row.
- M3 acceptance mode (PRO-10) and `scripts/eval_m1.py` are not changed.
- Running the comparison on the real M3 predictions is a human step. No
  published number changes until someone runs it.
