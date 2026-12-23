---
id: gotcha-model-bundles
title: What will bite you about saving a model and cutting training data at an end date?
kind: gotcha
status: current
maintainer: agent
sources:
  - src/propagation/models/bundle.py
  - scripts/train_bundle.py
  - src/propagation/features/uptime.py
verified:
  commit: 721de23
  date: 2026-12-23
links:
  - interface-prediction-surface
  - gotcha-eval-rules
---
Three traps around trained-model persistence (PRO-27). The normative rules
for model identity, `trained_through` and confidence tiers live in
docs/SPEC-contract-notes.md "Model identity and confidence tiers"; this page
only records why the code is shaped the way it is.

## Trap 1: trimming labels after the end date still leaks

Receiver uptime pads each spot 30 minutes before (and 45 after) its window
(src/propagation/features/uptime.py). A spot at 00:10 on the day after the
end date marks its receiver "up" in the 23:45 window of the end date, which
creates negative labels on the end date that only exist because of the later
spot. Dropping late label rows afterwards keeps those negatives.

**Fix:** cut the SPOTS at midnight after `--train-end` before
`build_receiver_uptime`; `scripts/train_bundle.py` does this in
`build_training_labels`, and its test checks that no receiver field seen
only after the cutoff reaches the confidence table.

## Trap 2: LightGBM loads a damaged booster silently

Editing one digit of a `leaf_value=` line in a LightGBM text model loads
without error and shifts raw scores. The bundle's per-file SHA-256 is the
only guard; the loader hashes the bytes once and parses those same bytes.

## Trap 3: a loaded booster reports best_iteration == -1

`lgb.train` with early stopping returns a booster whose `best_iteration` is
set, but a booster rebuilt from text reports -1, so `predict(num_iteration=
booster.best_iteration)` silently means "all trees". `GBTModel` stores the
early-stopping round itself, the manifest records `best_iteration` and
`num_trees`, and the loader checks the tree count.
