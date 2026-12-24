# propagation

ML-based HF propagation nowcasting: train on real path reports (WSPRnet, RBN,
PSKReporter) to predict band openings, benchmarked against ITU-R P.533/VOACAP —
the 1980s empirical models the hobby still runs on. The novel methodological
contribution (and publication target) is the monitor-normalized negative
sampling that handles observation bias.

## Status

M0 complete (PR #11): WSPRnet extraction, monitor-normalized labeling,
climatology baseline, and eval harness run end-to-end via `scripts/run_m0.py`.
M1 complete (PR #13, with live-run fixes in #14–#16): vendored ITU-R P.533
baseline, `scripts/eval_m1.py` producing overall/storm/quiet headline
reports. **M2 complete and accepted** (code merged PR #20; memory/perf
fixes PR #22-26; label-leakage fix PR #27): full feature matrix, leakage-
audited, `GBTModel` (LightGBM + isotonic calibration), `scripts/eval_m2.py`.
The live acceptance run (ROADMAP.md's pass/fail gate) confirms GBT beats
both climatology and P.533 on Brier/log-loss at h=0 on 20m+10m across 3
held-out 2024 months incl. the Gannon storm — see
`docs/DECISIONS/0005-m2-acceptance-result.md` for headline numbers.
**M3 minimum credible result cleared** (capability merged PR #30, P.533
disk-cache PR #32): GBT beats both baselines at h=0 and +3h on all three
required bands (20m/15m/10m) across the same 3 held-out months — see
`docs/DECISIONS/0006-m3-minimum-credible-result.md`. Still open for the
full M3 milestone: RBN extractor, live PSKReporter accumulator, cqdx R2
backfill, storm-window case studies, TAPR/DCC writeup outline.
The M2/M3 GBT numbers above were measured before PRO-23 fixed a space-weather
look-ahead (`docs/DECISIONS/0012-spaceweather-features-join-on-availability-time.md`);
they are pending a re-run.

## Documents (read in this order)

- `README.md` — thesis, licensing & boundaries
- `ARCHITECTURE.md` — task formulation, data pipeline, feature engineering,
  modeling ladder, evaluation design
- `docs/SPEC-labeling.md` — the precise labeling methodology: universe
  definition, positive/negative rules, receiver-uptime tables, mode-class
  matching, leakage rules, physics-grounded QA gates. Two independent
  implementations must produce identical label sets from this spec.
- `contracts/prediction-surface.v1.schema.json` + `docs/SPEC-contract-notes.md`
  — the versioned public prediction contract (columnar, quantized encoding)
- `ROADMAP.md` — milestones M0–M4 with acceptance criteria

## Key constraints

- **Open/closed boundary (deliberate):** this repo will likely be open source
  (MIT/Apache-2.0 dual); cqdx will likely remain closed. Everything here must
  be reproducible from PUBLIC data (WSPRnet archives, RBN CSVs, PSKReporter
  MQTT, NOAA SWPC). The private cqdx R2 spot archive is an optional extractor
  behind a pluggable interface — an accelerant, never a dependency. No cqdx
  code imports, ever.
- The P.533 baseline vendors its own ITURHFProp build so the headline
  comparison is reproducible without cqdx access.
- cqdx integration = the JSON contract only, consumed by a thin closed adapter
  on the cqdx side (which may reuse cqdx's existing propagation-grid plumbing).
  Contract belongs in `dispensa` too (ADR pending).
- Stack: Python 3.11+/uv, DuckDB + Parquet (partitioned band=/date=), LightGBM
  first; spatiotemporal models gated on LightGBM beating P.533.
- Evaluation: blocked time-series CV with ≥48h gap; eval always on the full
  unsampled label set. Minimum credible result: beat P.533 + climatology on
  Brier at h=0/+3h on 20/15/10m over ≥3 months including one geomagnetic storm.
- Data licensing: no raw spot redistribution; pipelines pull canonical archives.

## Knowledge wiki

`wiki/INDEX.md` is the map of accumulated knowledge — read it before deep
exploration; open pages relevant to your task. After substantive work,
distill new gotchas/decisions/corrections into the wiki (or into docs/ if
normative — the wiki points, it never restates): edit/add pages under
`wiki/pages/`, then regenerate `manifest.json`/`INDEX.md` by cloning
`sunto` fresh (`git clone https://github.com/HagaleTechnologies/sunto.git`,
stdlib-only Python, no install needed) and running its `bin/wiki-lint
--manifest ./wiki > wiki/manifest.json` and `bin/wiki-lint --index ./wiki >
wiki/INDEX.md` (no `/wiki-update` skill exists in this harness — do this
manually). The wiki is descriptive and always loses conflicts with code
and docs/.

## Multi-agent hygiene

You are never alone in this repo — other agents may be working concurrently
in other clones, branches, or worktrees.

- **Start fresh:** `git fetch` and rebase onto `origin/main` before reading
  code or making decisions; stale context produces wrong work.
- **Claim before work:** search open PRs/issues first; open a draft PR early —
  the draft PR *is* the claim. Don't duplicate in-flight work.
- **Isolate:** always a branch (worktree preferred), never a shared checkout's
  main. Use per-session scratch dirs; don't bind fixed ports.
- **Flush at the end:** push (`--force-with-lease` only) and open/update your
  PR before finishing. Unpushed work is invisible work.
- **Main moves only by PR merge.**


## Code review convergence

Every review round fixes P1 findings inline. From round 2 onward, P2-and-
lower findings are not fixed inline — they're captured verbatim into a
follow-up ticket instead, so the PR converges instead of chasing
progressively finer findings across rounds. Round 1 is unrestricted (fix
everything reasonable). Full policy:
docs/DECISIONS/2026-08-07-pr-review-convergence-policy.md.
