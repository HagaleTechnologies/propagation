---
id: gotcha-spaceweather-availability
title: What will bite you about OMNI2 start stamps and space-weather availability?
kind: gotcha
status: current
maintainer: agent
sources:
  - src/propagation/features/spaceweather.py
  - src/propagation/data/spaceweather.py
  - tests/test_leakage.py
  - docs/DECISIONS/0012-spaceweather-features-join-on-availability-time.md
  - scripts/train_bundle.py
  - docs/DECISIONS/0014-omni2-lead-in-year-and-cache-finality.md
verified:
  commit: 0fbfdc5
  date: 2026-12-25
links:
  - gotcha-label-leakage-via-nulls
  - gotcha-live-scoring
  - subsystem-data-pipeline
---
OMNI2 and the live SWPC frame stamp each hourly row at the **start** of the
period it describes. A start stamp is not the time the value became known.
Until PRO-23, `add_spaceweather_features` joined on the start stamp, so every
space-weather feature read its period's value from the first minute: the Kp
of a 3-hour block that had not ended, the hourly mean of the hour still in
progress, and a whole day's F10.7 before its ~20:00 UTC reading. The M2/M3
GBT scores were measured that way and are marked as pre-fix.

## Traps

- **Start stamp is not availability.** Join on period end plus the 5 minute
  delay, never on `time`. The per-quantity periods, delay and tolerances are
  in docs/DECISIONS/0012-spaceweather-features-join-on-availability-time.md
  and the module's constants; this page does not restate them.
- **Kp repeats over its block.** Its three hourly rows share one value, so
  its period end is the end of the 3-hour block, not of the row's hour.
- **Lags follow the same rule.** `kp_lagNh` is the value that was available
  N hours before the prediction time.
- **Year files are full length.** NASA fills the unmeasured tail of an
  OMNI2 year with fill values, so a stale cached copy nulls the newest rows
  silently instead of shortening the frame. The lead-in year and the
  1 April finality rule are in
  docs/DECISIONS/0014-omni2-lead-in-year-and-cache-finality.md; a plain
  `cp` of the cache resets mtimes and can make a stale copy look final.
- **A 0% share for `f107_smoothed_27d` proves little.** The 27-day mean
  stays non-null over a short window. Read its null share with
  `f107_daily`'s (ADR 0014).

## Why nothing caught it

Space weather is exempt from the 48 h CV gap (SPEC section 6 rule 1), and the
null-pattern leakage test ([[gotcha-label-leakage-via-nulls]]) only sees
nulls. A look-ahead value is an ordinary number. The guard is
`tests/test_leakage.py::test_future_spaceweather_values_never_change_a_feature`:
change every value whose period ends after the prediction time, rebuild the
matrix, and every feature must be identical. Any new exogenous series needs
the same property test.

Live serving: see [[gotcha-live-scoring]] Trap 3 and
[[subsystem-data-pipeline]].
