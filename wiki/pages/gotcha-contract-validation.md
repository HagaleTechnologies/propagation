---
id: gotcha-contract-validation
title: What can go wrong when validating a prediction surface?
kind: gotcha
status: current
maintainer: agent
sources:
  - src/propagation/contract/schema.py
  - src/propagation/contract/read.py
  - src/propagation/contract/cli.py
  - src/propagation/contract/limits.py
  - pyproject.toml
  - docs/SPEC-contract-notes.md
verified:
  commit: 4811653
  date: 2026-12-27
links:
  - interface-prediction-surface
---
Traps behind the validator `python -m propagation.contract validate PATH
[--now TIME]` (PRO-28). The rules, size limits and exit codes live in
docs/SPEC-contract-notes.md "Validation and limits"; this page only records
why the code is shaped the way it is.

## Trap 1: jsonschema has no `date-time` checker without `rfc3339-validator`

Evidence: with the `rfc3339_validator` import blocked,
`Draft202012Validator.FORMAT_CHECKER` had no `date-time` entry and gave zero
errors for `"not a time"`, so every `format: date-time` in the schema was
silently skipped. Code: `require_date_time` in
`src/propagation/contract/schema.py` raises `RuntimeError` instead, and
`schema_validator` calls it; `pyproject.toml` declares the dependency. Test:
`tests/contract/test_schema.py::test_missing_date_time_checker_fails_loudly`.

## Trap 2: an editable install does not see the force-included schema

Evidence: in the repo's editable install,
`importlib.resources.files("propagation.contract")` had no
`prediction-surface.v1.schema.json`; the hatch `force-include` mapping in
`pyproject.toml` only applies when a wheel is built. Code: `schema_path` in
`src/propagation/contract/schema.py` falls back to
`contracts/prediction-surface.v1.schema.json` in the checkout. Tests in the
checkout therefore never read the packaged copy; only
`tests/contract/test_packaging.py::test_wheel_ships_schema_and_validates_outside_checkout`
does.

## Trap 3: deflate tops out near 1029:1

Evidence: `gzip.compress(bytes(100 * 1024 * 1024), compresslevel=9)` returned
101,941 bytes, a ratio of 1028.61:1. So a bomb that inflates past the
25,000,000-byte expanded limit is about 24 kB, far under the 10,000,000-byte
compressed limit; only the expanded cap stops it, and the compressed cap only
stops a huge upload before inflating. Code: `MAX_EXPANDED_BYTES` in
`src/propagation/contract/limits.py`, enforced by `_inflate` in
`src/propagation/contract/read.py`. Test:
`tests/contract/test_read.py::test_gzip_bomb_is_refused_at_the_expanded_limit`.

## Trap 4: `zlib` treats `max_length=0` as unlimited

Evidence: on the same 5,000,000-byte gzip input,
`zlib.decompressobj(31).decompress(data, 0)` returned all 5,000,000 bytes,
and `decompress(data, 1000)` returned 1,000. An inflate loop that asks for
`limit - produced` bytes must stop before that reaches 0, or its last call
inflates without bound. Code: `_inflate` in
`src/propagation/contract/read.py` refuses as soon as `produced` reaches
`MAX_EXPANDED_BYTES`, so it never passes 0.

## Trap 5: `argparse` exits 2 on a usage error

Evidence: a stock `argparse.ArgumentParser` with a required subcommand exited
2 when the subcommand was omitted; `python -m propagation.contract` exits 64
for the same mistake. Exit 2 is the contract's "well formed but stale" code,
so a script would read a typo as a stale surface. Code: `_Parser.error` in
`src/propagation/contract/cli.py` exits `EX_USAGE` (64), and the scorer,
publisher and scoreboard commands reuse `_Parser`. Test:
`tests/contract/test_cli.py::test_usage_errors_exit_64`.
