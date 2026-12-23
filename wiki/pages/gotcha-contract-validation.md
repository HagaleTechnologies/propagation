---
id: gotcha-contract-validation
title: What will bite you about validating a prediction-surface file?
kind: gotcha
status: current
maintainer: agent
sources:
  - src/propagation/contract/schema.py
  - src/propagation/contract/read.py
  - src/propagation/contract/cli.py
  - tests/contract/_surfaces.py
  - pyproject.toml
verified:
  commit: 721de23
  date: 2026-12-23
links:
  - interface-prediction-surface
---
Five traps surfaced while building the v1 surface validator
(`python -m propagation.contract validate`, PRO-28). Each one fails silently or
collides with another meaning, so a change that looks harmless can stop the
validator from refusing bad files. The normative rules and limits are in
docs/SPEC-contract-notes.md §"Validation and limits"; this page only points at
the traps.

## Symptom

- A surface with `"generated_at": "not a time"` passes the schema walk.
- The CLI works in a checkout but cannot find the schema after `pip install`,
  or the reverse.
- A test meant to cover "100 KB that expands to 1 GB" cannot be built.
- A bounded inflate quietly decompresses everything.
- A script reads a typo in the command line as "well formed but stale".

## Cause and fix

1. **No `date-time` checker without `rfc3339-validator`.** `jsonschema`'s
   `FORMAT_CHECKER` has no `date-time` entry unless `rfc3339-validator` is
   installed; without it, every `date-time` value passes. Evidence: with
   `jsonschema` 4.26 alone, `"not a time"` and `2026-02-30T00:00:00Z` both
   passed. Fix: `require_date_time` in `src/propagation/contract/schema.py`
   raises `RuntimeError` instead of checking nothing; both packages are base
   dependencies in `pyproject.toml`.
2. **Editable installs do not see force-included files.** The hatch
   `force-include` copies the schema into the wheel as
   `propagation/contract/prediction-surface.v1.schema.json`, but an editable
   install has no such package resource. Evidence: wheel install found the
   resource and not the repo path; editable install the reverse. Fix:
   `schema_path` in `src/propagation/contract/schema.py` tries the package
   resource first, then the repo's `contracts/` path.
3. **Deflate tops out near 1029:1.** "100 KB expanding to 1 GB" cannot exist.
   Evidence: 100 MiB of zeros gzips to 101,941 bytes at level 9. Fix: the
   tests build two bombs, 100 MiB in about 104 kB and 1 GiB in about 1.06 MB,
   with `gzip_bomb` in `tests/contract/_surfaces.py`.
4. **`max_length=0` means unlimited.** `zlib.decompressobj().decompress(data,
   0)` returns all its output. Evidence: it returned all 5,000,000 bytes of a
   test stream. Fix: the reader in `src/propagation/contract/read.py` passes
   `limit - produced`, which is never 0 inside the loop.
5. **`argparse` exits 2 on a usage error.** That collides with exit 2, "well
   formed but stale". Evidence: an invalid subcommand exited 2. Fix: the parser
   class in `src/propagation/contract/cli.py` overrides `error()` to exit 64
   (`EX_USAGE`).
