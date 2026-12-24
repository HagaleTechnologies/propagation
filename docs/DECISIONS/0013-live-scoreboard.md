# 0013: A daily scoreboard scores stored surfaces against spot-derived labels

## Status

Accepted.

## Context

Evaluation numbers come from a few chosen months (ADR 0005, 0006, 0011).
Once the publisher (PRO-30) writes a surface every 15 minutes, nothing tells
anyone whether live quality matches those months. Weather services publish
their forecast scores openly; PRO-31 asks for the same: per band and horizon,
Brier score, log loss, pair count and open rate for the model and for simple
baselines on the same pairs, a "not enough data" rule for thin rows, coverage
for abstentions, and re-scoring when late spots arrive.

The operator runbook is docs/scoreboard.md. This record gives the decisions
behind it.

## Decision

`src/propagation/eval/scoreboard.py` (`python -m propagation.eval.scoreboard`)
scores one UTC day per run.

1. **D1. Day is the UTC day of the target window.** A slot belongs to day D
   when `valid_from + horizon` falls in D, as ADR 0011 defines Day. Surfaces
   with `valid_from` from D - 24 h to D 23:45 are read, and each row records
   `n_windows` and `n_surfaces` so a short row is visible.
2. **D2. Labels come from a padded spot read.** `label_day` reads spots from
   D - 30 min to D + 1 day + 30 min, calls `serving.score.live_labels` (the
   evaluation label code), and keeps windows inside D. Receiver uptime pads
   evidence 30 minutes before and 45 minutes after a window start, so 30
   minutes past midnight covers the 23:45 window.
3. **D3. Coverage counts every slot with a target in the day.** Coverage is
   `1 - n_null_slots / n_slots`, labeled or not. An abstaining surface counts
   all its slots as null; a missing surface lowers `n_windows`, not coverage.
4. **D4. Pairing is an inner join** of slots and labels on window, transmit
   field, receive field and band. A slot with no label is unscored, never
   closed. Probabilities are `p_open_pct / 100`.
5. **D5. Open rate** is `n_open / n_pairs`, shown next to Brier because Brier
   depends on it.
6. **D6. Every pair weighs 1**, as in `scripts/eval_m3.py`, which passes no
   weight column to `summarize_pairs`. The output says so in `WEIGHTS`.
7. **D7. Baselines are paired one at a time.** One `summarize_pairs` call over
   model and climatology, one over model and P.533. Pooling all three would
   drop every pair where P.533 abstains and erase 6m.
8. **D8. Climatology learns from the scoreboard's own label counts.** Each run
   writes `label_counts/D.parquet`. Climatology for D uses the counts of the
   `--climatology-days` days before D (default 28) through
   `ClimatologyModel.from_counts`. For horizon h the window ends
   ceil(h / 24 h) days earlier, so no baseline learns from labels after the
   earliest `valid_from` it is compared at (D 00:00 minus h). Missing days are
   backfilled from the spot
   directory. Labels are built for every band in the spot files, not only
   the bands of the day's surfaces, so a count file is complete for a later
   day that scores more bands. A backfilled day with no labels is not cached,
   so a later run labels it again. With no counts its columns are empty with
   a reason.
9. **D9. P.533 runs when its binary is built.** The SSN is that of the day's
   month or the newest earlier month SWPC has published
   (`p533.ssn_on_or_before`), which refetches a cache file older than 24 hours.
   Empty columns carry `skipped (--no-p533)`, `binary not built` or
   `no SSN table`.
10. **D10. The mark is by Brier with the day-level interval.** `better` when
    the 95% interval of the relative change (ADR 0011's day bootstrap) is below
    zero, `worse` when above, `no clear difference` otherwise, and
    `one day only` for a one-day window, whose bootstrap has no width. Log loss
    is shown but does not set the mark.
11. **D11. The thin rule is `compare.DEFAULT_RULE`.** A block with fewer than
    5,000 pairs, 250 open or 250 closed in its pooled counts says
    "not enough data" and gets no mark. Each baseline block checks its own
    counts.
12. **D12. Model versions never share a row.** The row key is (`day`,
    `model_id`, `model_version`, `trained_through`, `band`, `horizon_s`), and
    the summaries print one section per version.
13. **D13. Output files and writes.** `scoreboard.parquet`, `summary.json`,
    `summary.md`, `label_counts/` and `cache/` in `--out-dir`, each written
    atomically under an exclusive `flock` on `.scoreboard.lock` (exit 75 when
    held). Re-scoring replaces the day's rows. A re-score with fewer surfaces
    or spot files than stored is refused unless `--allow-less-data`.
14. **D14. The history keeps sums as well as means**, plus coverage counts,
    per-baseline reasons, the SSN used and day-level input counts, under
    `schema_version` 1. Sums let the summaries pool and bootstrap days exactly
    without reading spots again. Another `schema_version` fails the run.
15. **D15. The scored set and the weights are stated** in the constants
    `POPULATION` and `WEIGHTS`, which both summaries print, because the scored
    set is chosen by activity and is not every path.
16. **D16. Surfaces are read by name and compacted at once.** Only top-level
    `publish.SURFACE_RE` names in the time range are opened, each document is
    validated without `now`, its `valid_from` must match its name, and it is
    turned into one compact frame. Scoring builds slots one horizon at a time.
    A horizon that is not a multiple of 900 s gets no row and a warning.

## Consequences

- The live scored set differs from evaluation's: it holds only cells the
  surfaces listed and only windows where activity was observable. Live and
  evaluation scores are comparable in method, not in population.
- Climatology needs days of history. The first scored day has empty
  climatology columns, and the baseline improves as label counts accumulate.
- P.533's first run of each month computes every key again, which can take
  hours at full size on a small host. `--no-p533` and `--p533-workers` are the
  controls.
- The history keeps sums, so a summary over any window is exact and needs no
  spot files. Changing a measure means bumping `schema_version`.
