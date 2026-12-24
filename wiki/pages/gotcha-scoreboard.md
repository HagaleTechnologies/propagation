---
id: gotcha-scoreboard
title: What will bite you when scoring stored surfaces on the live scoreboard?
kind: gotcha
status: current
maintainer: agent
sources:
  - src/propagation/eval/scoreboard.py
  - docs/scoreboard.md
verified:
  commit: e495062
  date: 2026-12-24
links:
  - gotcha-eval-rules
  - gotcha-live-scoring
  - gotcha-publishing
  - decision-p533-baseline
---
Traps behind `python -m propagation.eval.scoreboard` (PRO-31). The command,
files, measures and marks live in docs/scoreboard.md, and the decisions in
docs/DECISIONS/0013-live-scoreboard.md; this page only records why the code
is shaped the way it is.

## Trap 1: a slot belongs to its target day, not its issue day

A +3h slot issued at 22:00 targets the next day. Reading only the day's own
surfaces leaves the first windows of every long horizon empty (horizon 3600
gets 92 of 96 windows). The reader takes surfaces from 24 hours before the
day. See ADR 0013 D1.

## Trap 2: labels at the day's edges need spots outside the day

Receiver uptime pads evidence onto windows from 30 minutes before to 45
minutes after their start. An exact-day spot read loses labels in the first
and last windows. The scoreboard reads from 23:30 the day before to 00:30 the
day after and keeps windows inside the day. See ADR 0013 D2.

## Trap 3: `ClimatologyModel.fit` on an empty frame raises `TypeError`

The global fallback rate is `float(mean)` of nothing. The scoreboard never
fits on labels: it builds climatology with `ClimatologyModel.from_counts`,
which raises `ValueError` on empty counts, and checks for counts first so an
empty history gives a reason instead of a crash.

## Trap 3b: a positive horizon was issued the day before

A +3h forecast for D 00:00 has `valid_from` D - 1 21:00. One climatology fitted
on all of D - 1 would learn from labels the forecast could not see. The
scoreboard fits one climatology per issue-day lag (`climatology_lag_days`),
so h = 0 and h > 0 rows can have different `clim_fit_days`. See
docs/scoreboard.md "Baselines".

## Trap 4: SWPC lags a month, and the SSN cache used to never refetch

`ssn_by_month` raises `KeyError` for the current month, which SWPC has not
published yet, and `_fetch_solar_cycle` wrote its cache once and never looked
again. Without `p533.ssn_on_or_before` the P.533 column would be empty on
almost every live day, or pinned to the month the cache was first written.
See decision-p533-baseline for the baseline itself.

## Trap 5: a three-way shared-cell rule erases 6m

P.533 abstains above 30 MHz. Pairing model, climatology and P.533 in one
`summarize_pairs` call drops every 6m pair. The scoreboard pairs each baseline
with the model separately. See ADR 0013 D7 and gotcha-eval-rules.

## Trap 6: a one-day bootstrap has no width

`relative_change_interval` over one day returns the point three times, so a
one-day window would always look decisive. Such a window is marked
`one day only`. See ADR 0013 D10.

## Trap 7: publisher retention bounds re-scoring

The publisher keeps 7 days of surfaces by default (gotcha-publishing). A day
can be scored again with all its horizons only while its issuers are still on
disk, 6 days back for +24 h. A re-score that finds fewer surfaces than the
stored row is refused unless `--allow-less-data`, so a late re-score cannot
quietly shrink a day.
