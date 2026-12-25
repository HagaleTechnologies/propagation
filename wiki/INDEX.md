# propagation wiki index

- [propagation — what is this and where do things live?](pages/overview.md) — ML-based HF propagation nowcasting: train on real path-report data
- [How does the data pipeline work and why is it pluggable?](pages/subsystem-data-pipeline.md) — The data pipeline converts heterogeneous amateur-radio spot archives from
- [Which M0 scope reductions were deliberate, and when do they expire?](pages/decision-m0-scope-reductions.md) — The M0 implementation (PR #11) contains four deliberate, user-approved scope
- [Why did M2 start despite M1 not beating M0 on the eval harness?](pages/decision-m1-ladder-exception.md) — ARCHITECTURE.md §5 says the modeling ladder is "strictly ordered; each rung
- [Why does this repo use monitor-normalized negative sampling?](pages/decision-monitor-normalized-negatives.md) — A spot proves a path was open; the absence of a spot proves almost nothing —
- [Why is ITURHFProp vendored here rather than calling cqdx's P.533 sidecar?](pages/decision-p533-baseline.md) — The P.533 baseline is implemented by vendoring the ITU's public ITURHFProp C
- [Why is the prediction surface columnar and integer-quantized?](pages/decision-prediction-contract.md) — The prediction surface contract (v1) uses columnar parallel arrays (not
<<<<<<< HEAD
- [Why does a bot's login not match `dependabot[bot]` in a gh script?](pages/gotcha-bot-author-logins.md) — GitHub spells a GitHub App bot's login three different ways, depending on
=======
- [What will bite you when downloading the WSPRnet and RBN archives?](pages/gotcha-archive-downloads.md) — Traps behind the monthly WSPRnet and daily RBN archive downloads in
>>>>>>> cf3ad1bfd9e6e05b55e468546bc46fd6ebfa02c1
- [What will bite you about the Codex gate and Dependabot PRs?](pages/gotcha-codex-gate-and-dependabot.md) — The required check `Codex review clean (gate before expensive downstream
- [What will bite you about evaluation (blocked CV, full label set)?](pages/gotcha-eval-rules.md) — Three eval rules will produce silently invalid results if violated: (1) random
- [What will bite you about training LightGBM from Parquet batches within a memory limit?](pages/gotcha-gbt-batch-loading.md) — Traps found while adding `GBTModel.fit(parquet_paths=[...])` (PRO-32). The
- [What will bite you about a leakage audit that only blocklists columns by name?](pages/gotcha-label-leakage-via-nulls.md) — M2's leakage audit (`tests/test_leakage.py`) blocklisted label columns by
- [What will bite you when scoring a live prediction surface from recent spots?](pages/gotcha-live-scoring.md) — Traps behind the live scorer `python -m propagation.serving.score` (PRO-29).
- [What will bite you if you only test against mocked externals/binaries?](pages/gotcha-live-system-bugs.md) — M1 shipped through nine task-level reviews and a whole-branch review with a
- [What will bite you about saving a model and cutting training data at an end date?](pages/gotcha-model-bundles.md) — Three traps around trained-model persistence (PRO-27). The normative rules
- [What will bite you if you add a cqdx dependency?](pages/gotcha-open-closed-boundary.md) — This repo is intended to be open source; cqdx is closed. If you import any
- [What will bite you about implementing from a plan drafted before its dependencies merged?](pages/gotcha-plan-drift-before-merge.md) — A single PR (#10) once drafted implementation plans for M1 through M4, all
- [What will bite you when publishing prediction surfaces to the stable latest.json.gz path?](pages/gotcha-publishing.md) — Traps behind the publisher `python -m propagation.serving.cycle` (PRO-30).
- [What will bite you about the QA diurnal-ratio checks (1 and 2)?](pages/gotcha-qa-diurnal-checks.md) — QA checks 1 (20m day/night open-rate ratio > 2) and 2 (160m/80m night/day
- [What will bite you when scoring stored surfaces on the live scoreboard?](pages/gotcha-scoreboard.md) — Traps behind `python -m propagation.eval.scoreboard` (PRO-31). The command,
- [What will bite you about Serena symbol search and thoughts docs?](pages/gotcha-serena-and-thoughts-tooling.md) — Serena symbol search in this repo is configured by `.serena/project.yml`.
- [What will bite you about OMNI2 start stamps and space-weather availability?](pages/gotcha-spaceweather-availability.md) — OMNI2 and the live SWPC frame stamp each hourly row at the **start** of the
- [What will bite you when fetching live WSPR spots from wspr.live?](pages/gotcha-wspr-live.md) — Traps behind the live WSPR fetcher `python -m propagation.data.wspr_live`
- [What contract does this repo expose for HF band-opening predictions?](pages/interface-prediction-surface.md) — This repo PRODUCES the `propagation.prediction-surface.v1` contract — a
