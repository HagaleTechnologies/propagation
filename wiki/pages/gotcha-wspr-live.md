---
id: gotcha-wspr-live
title: What will bite you when fetching live WSPR spots from wspr.live?
kind: gotcha
status: current
maintainer: agent
sources:
  - docs/wspr-live.md
  - docs/DECISIONS/0011-wspr-live-fetcher.md
  - src/propagation/data/wspr_live.py
verified:
  commit: 825cdcd
  date: 2026-12-24
links:
  - subsystem-data-pipeline
  - gotcha-live-scoring
  - gotcha-open-closed-boundary
---
Traps behind the live WSPR fetcher `python -m propagation.data.wspr_live`
(PRO-25). The operator rules live in docs/wspr-live.md and the decisions in
docs/DECISIONS/0011-wspr-live-fetcher.md; this page only records what is
easy to get wrong.

## Trap 1: the WSPRnet archive is months behind

The monthly archive is the training source, but it is no live source. On
2026-12-24 its newest file was `wsprspots-2026-05.csv.gz`. Live serving
reads wspr.live instead. Do not wait for the archive to catch up.

## Trap 2: about 18% callsign rejects is normal

About 18% of 20m rows fail `invalid_callsign`. That is not a parser bug. The
archive route rejects the same rows by the same rule, and a real-data check
found the two routes give identical parse results. See docs/wspr-live.md
"Data caveats".

## Trap 3: per-page dedup counts overstate what is stored

Pages overlap, so summing each page's `n_qualifying` counts overlap rows
twice. The prototype did that and printed 123,997 rows when 115,386 were on
disk. The command's `stored` line instead sums the touched hourly files'
rows before and after the merge.

## Trap 4: the stored end is the window end, and the overlap is 10 minutes

Each run starts 10 minutes before the previous run's stored end, which is
the end of the window asked for, not the newest spot time. Slot stamps lag
the clock, so a stored end taken from file contents would drift back, and a
quiet band would fall behind. The overlap catches late spots, and dedup
stores each one once. Spots more than 10 minutes late (about 0.04%) are
missed. See docs/wspr-live.md "The 10-minute overlap and late spots".

## Trap 5: the terms forbid commercial use

wspr.live allows use only when results are free of charge for everyone, and
forbids commercial or profit-oriented use. This repo is public, but the cqdx
adapter is closed. No published surface may depend on wspr.live data until a
person confirms the terms fit. Nothing in code enforces this. See
docs/wspr-live.md "Terms of use" and [[gotcha-open-closed-boundary]].
