---
id: gotcha-archive-downloads
title: What will bite you when downloading the WSPRnet and RBN archives?
kind: gotcha
status: current
maintainer: agent
sources:
  - src/propagation/data/download.py
  - scripts/eval_m3.py
  - docs/cqdx-backfill.md
verified:
  commit: 4b7bcba
  date: 2026-12-25
links:
  - subsystem-data-pipeline
---
Traps behind the monthly WSPRnet and daily RBN archive downloads in
`data/raw` (PRO-45). The acceptance-report rules live in
docs/cqdx-backfill.md; this page only records what is easy to get wrong.

## Trap 1: old partial files still look complete

Every download now goes through `download_atomic`, so a file under its
final name in `data/raw` is a complete archive. The scripts skip a download
when the file exists, so a partial file left by a run from before PRO-45 is
trusted forever. Delete such files by hand once. A 0-byte
`wsprspots-*.csv.gz` reads as zero spots with no error.

## Trap 2: only HTTP 404 means an RBN day has no archive

A 404 day is skipped, and acceptance mode lists it in the report's
`rbn_skipped_days`. Any other status, 429 included, or a dropped connection
stops the run and names the day. There is no retry: re-run later. Finished
days are not downloaded again, so the re-run resumes at the failed day.

## Trap 3: a killed run can leave a hidden temporary file

A process killed mid-download (SIGKILL, power loss) can leave a hidden
`.<name>.<random>.tmp` file of up to several GB in `data/raw`. Nothing
reads it, and it is safe to delete.

## Trap 4: the WSPRnet archive URL needs the `www.` host

The archive is fetched from `https://www.wsprnet.org/archive/`. The bare
`wsprnet.org` host answers 302.
