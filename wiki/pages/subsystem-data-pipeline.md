---
id: subsystem-data-pipeline
title: How does the data pipeline work and why is it pluggable?
kind: subsystem
status: current
maintainer: agent
sources:
  - ARCHITECTURE.md
  - docs/DECISIONS/0008-live-spaceweather-frame.md
  - docs/DECISIONS/0010-pskreporter-live-collector-flush.md
  - docs/DECISIONS/0015-pskreporter-silence-watchdog.md
  - docs/wspr-live.md
  - src/propagation/data/spaceweather.py
  - src/propagation/data/pskreporter.py
verified:
  commit: 825cdcd
  date: 2026-12-25
links:
  - overview
  - gotcha-open-closed-boundary
  - gotcha-wspr-live
  - gotcha-archive-downloads
---
The data pipeline converts heterogeneous amateur-radio spot archives from
multiple public sources (plus one optional private accelerant) into a unified
DuckDB-over-Parquet lake. The pluggable extractor interface is the technical
mechanism that enforces the open/closed boundary: the private cqdx R2 source
is an optional accelerant, never a dependency. The normative architecture is
in ARCHITECTURE.md §§2–3.

## How it works

**Lake layout** (`lake/`, gitignored):
- `spots/band=…/date=…/*.parquet` — spot rows in the common schema
- `receiver_uptime/band=…/date=…/*.parquet` — first-class label artifact
- `space_weather/date=…/*.parquet` — NOAA SWPC (Kp, F10.7, GOES X-ray)
- `labels/band=…/date=…/*.parquet` — openness labels, stored once
  (horizon is a training-time join offset, not a label property)

**Common spot schema**: columnar superset of all sources; key columns include
`source` (enum), `ts` (UTC), `band`, `mode`, `dx_call`/`de_call`,
`dx_grid`/`de_grid` (4-char Maidenhead), derived `dx_lat/lon`/`de_lat/lon`,
`snr_db`, `tx_dbm` (WSPR only), `distance_km`/`bearing_deg`. See
ARCHITECTURE.md §3.1 for the full schema table.

**Extractors** (one Python module per source, `src/propagation/data/`):
- `extract-wsprnet` — WSPRnet monthly CSV.gz archives (public, 2008–present)
- `wspr_live`: live WSPR spots for the scorer, because the archive lags
  months. `python -m propagation.data.wspr_live` runs from cron, queries
  wspr.live and merges into hourly `wsprnet-YYYY-MM-DDTHH.parquet` files,
  rows mapped exactly as the archive maps them. Not a training source.
  Operator page docs/wspr-live.md; traps in [[gotcha-wspr-live]]
- `extract-rbn` — RBN daily CSV zip archives (public, 2009–present)
- Both archive downloaders write through
  `propagation.data.download.download_atomic`, so a file under its final
  name is complete; traps in [[gotcha-archive-downloads]]
- `extract-pskreporter` — live MQTT subscriber, accumulates going forward;
  writes each UTC hour's file on a 2-minute timer by atomic replace (reader
  rules in docs/DECISIONS/0010-pskreporter-live-collector-flush.md); on the
  all-band default it warns after 10 min of silence and reconnects after 30,
  off for a single band (PRO-51,
  docs/DECISIONS/0015-pskreporter-silence-watchdog.md)
- `extract-cqdx` (**optional, private**) — cqdx R2 archive via S3-compatible API

**Space weather sources**: training reads NASA's OMNI2 archive
(`fetch_omni2_range`); live serving reads NOAA SWPC's real-time feeds
(`fetch_swpc_live`), both in `src/propagation/data/spaceweather.py` and both
in the same hourly frame shape, so the feature code is shared. The live rules
(finished periods only, active spacecraft only, provisional Kp and Dst) are in
docs/DECISIONS/0008-live-spaceweather-frame.md. Both sources stamp rows at
period start; since PRO-23 the feature code reads each value from its period
end plus 5 minutes (ADR 0012, [[gotcha-spaceweather-availability]]), so the
live frame's newest finished period feeds the "now" features. The live
scorer fills a late feed's unpublished hours within the ADR 0017 limits, see
docs/serving.md and [[gotcha-live-scoring]].

**Cross-source dedup**: key `(dx_call, de_call, band, mode, window)`;
source priority `wsprnet > rbn > pskreporter > cqdx`. Applied before labeling
and before any spot-count feature. See docs/SPEC-labeling.md §1.

**cqdx R2 backfill gotchas** (PRO-10): the archive partitions by UTC day
(`raw/YYYY-MM-DD/HH/{ulid}.ndjson.gz`) but a spot's OBSERVATION timestamp —
not its archive partition date — selects its evaluation month, so the
evaluator reads every daily file and filters by `ts`. Only automatic
payload sources (pskreporter/rbn mirrors) are admitted; rows keep archive
provenance `source='cqdx'` (lowest dedup priority). boto3 sits behind the
opt-in `cqdx-r2` extra. Spot rows spill to Parquet in batches before
daily deduplication. See docs/cqdx-backfill.md for the staging disk space
and credential requirements.

## Why it is shaped this way

The pluggable interface exists to enforce the open/closed boundary —
see [[gotcha-open-closed-boundary]] and README.md §"Licensing & boundaries".
Nothing downstream may know which extractor produced a row beyond the `source`
column. DuckDB-over-Parquet was chosen for local-first operation (runs on a
Mac, zero infra) with columnar scan performance over years of spots; Parquet
is the interchange format if the lake ever moves to a warehouse. See
ARCHITECTURE.md §3.1 for the storage decision rationale.
