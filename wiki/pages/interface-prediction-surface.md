---
id: interface-prediction-surface
title: What contract does this repo expose for HF band-opening predictions?
kind: interface
status: current
maintainer: agent
sources:
  - contracts/prediction-surface.v1.schema.json
  - docs/SPEC-contract-notes.md
  - docs/serving.md
  - docs/publishing.md
  - src/propagation/contract/validate.py
  - contracts/examples/index.json
verified:
  commit: 4811653
  date: 2026-12-27
links:
  - overview
  - decision-prediction-contract
  - gotcha-live-scoring
  - gotcha-publishing
  - gotcha-contract-validation
---
This repo PRODUCES the `propagation.prediction-surface.v1` contract — a
batch-published JSON surface of HF path-cell openness and expected SNR.
Published every 15 minutes to object storage; consumed by a thin closed-source
adapter inside cqdx (no cqdx code in this repo — contract only). The normative
schema is `contracts/prediction-surface.v1.schema.json`; encoding decisions and
consumer obligations are in `docs/SPEC-contract-notes.md`. The cross-repo
adoption question is dispensa Q-0029.

## Pointers

- **Schema**: `contracts/prediction-surface.v1.schema.json` — discriminator
  field is `"schema": "propagation.prediction-surface.v1"`; validate this
  const before parsing anything.
- **Encoding notes**: `docs/SPEC-contract-notes.md` — columnar parallel arrays,
  integer `p_open_pct` (0–100), integer SNR (FT8-equivalent dB, 100 W reference),
  null = abstain, sparse (missing cell ≠ closed). See [[decision-prediction-contract]].
- **dispensa**: Q-0029 — open question asking cqdx to validate the adapter seam
  and accept the contract. Until adopted by cqdx, this repo is the source of truth.
  If formally adopted, the schema is mirrored into `dispensa/contracts/propagation/`.
- **Version pin**: v1 is current. Breaking changes produce `v2`; dual-publish
  for ≥60 days. Additive fields (new optional columns) allowed without bump.
  See docs/SPEC-contract-notes.md §"Versioning & evolution".
- **Producer**: `python -m propagation.serving.score` (PRO-29) writes one
  surface per run from a model bundle, 24h30m of hourly spot files and a
  space-weather frame; operator notes in `docs/serving.md`, traps in
  [[gotcha-live-scoring]]. `python -m propagation.serving.cycle` (PRO-30)
  publishes it as `latest.json.gz` plus permanent `surface-*.json.gz` copies
  and a `status.json`; operator notes in `docs/publishing.md`, traps in
  [[gotcha-publishing]].
- **Validator**: `python -m propagation.contract validate PATH [--now TIME]`
  checks one surface file (plain or gzipped JSON, `-` for stdin). Exit codes:
  0 valid, 1 refused, 2 well formed but stale, 64 usage error. Staleness is
  checked only when `--now` is given (an RFC 3339 time, or `now`). The pinned
  examples and the exit code and problems each must give are listed in
  `contracts/examples/index.json`. Rules and size limits:
  [docs/SPEC-contract-notes.md "Validation and limits"](../../docs/SPEC-contract-notes.md#validation-and-limits);
  traps in [[gotcha-contract-validation]].
- **`inputs` block**: live surfaces carry an additive top-level `inputs`
  object (per-input `newest`, `age_s`, `limit_s`, `status`, plus
  `abstained`, `abstained_on`, `null_features`) that says why a surface
  abstained. Defined in docs/SPEC-contract-notes.md "Live surfaces"; example
  `contracts/examples/live-inputs.json`.
- **Consumer obligations** (summary from docs/SPEC-contract-notes.md):
  validate `schema` const; ignore unknown properties; treat `valid_until` as
  a hard staleness deadline; render null as absence; do not interpolate between
  horizons without labeling it as such.
