# SPEC: Prediction-surface contract notes (v1)

Companion to `contracts/prediction-surface.v1.schema.json`. Status: v1.0
(2026-07-06).

## Encoding decisions

**Columnar, not row-oriented.** **[deviation]** ARCHITECTURE §7 sketches
per-cell objects (`"cells": [{...}, ...]`). At realistic scale (~10–40k active
path-cells × 6 horizons) repeating keys per cell dominates the payload. The
schema instead uses parallel arrays under `columns` — element `i` of every
column describes cell `i`. Rough sizes for 20k cells, 6 horizons: row-objects
~6 MB raw; columnar ~1.6 MB raw, ~250–400 kB gzipped — comfortably under
Cloudflare KV's 25 MB value limit and cheap to ship to browsers. JSON Schema
cannot express "all arrays have length `n_cells`"; that invariant is normative
here and checked by `propagation.contract` (see Validation and limits).

**Integer quantization.** `p_open_pct` is 0–100 integer percent (calibration
finer than 1% is illusory); SNR is integer dB. Halves payload vs floats and
avoids cross-platform float-formatting drift.

**Null = abstain.** A `null` in a per-horizon slot means the model declines to
predict (out-of-universe cell at that horizon, low-confidence SNR, or an input
older than its freshness limit (see Live surfaces)). Consumers must render
abstention as "no data", never as 0%.

**Sparse by construction.** Only cells in the activity-gated universe
(SPEC-labeling §2, plus model-scored extensions) appear. Absence of a cell
means "not scored", not "closed" — consumers needing a dense map fall back to
their own default (e.g. climatology or P.533) for missing cells.

**Delivery.** The publisher (`python -m propagation.serving.cycle`,
docs/publishing.md) writes one document per 15-minute cycle as
`surface-YYYYMMDDTHHMMSSZ.json.gz`, named by `valid_from` and never changed
once written, then points the stable name `latest.json.gz` at it;
`status.json` beside them says what the last attempt did. Consumers poll
`latest.json.gz` and check `generated_at`/`valid_until`. Gzip on the wire is
assumed (serve with `Content-Encoding: gzip`). Where the directory is served
from is a deployment choice.

## Versioning & evolution

- **Additive (allowed within v1, no version bump):** new optional properties
  at any level (e.g. a `p_open_pct_p10`/`p90` uncertainty column, new `model`
  metadata). Consumers MUST ignore unknown properties — the schema keeps
  `additionalProperties: true` everywhere for exactly this reason.
- **Breaking (requires v2):** removing/renaming a required property, changing
  a type or unit, changing `cell_scheme` or the SNR reference, reordering
  semantics of parallel arrays, adding a new *required* property.
- Breaking changes ship as a new file `prediction-surface.v2.schema.json` with
  `"schema": "propagation.prediction-surface.v2"`; the publisher dual-publishes
  v1 and v2 for ≥60 days. The `schema` string is the discriminator — consumers
  hard-match it before parsing anything else.
- New enum members for `band` (e.g. 2m if the project ever covers VHF) are
  treated as **breaking** (closed enum), because consumers index UI by band.
- If cqdx (or anyone) formally adopts the contract, this file and the schema
  are promoted/mirrored into `dispensa` per that repo's ADR process; this repo
  remains the source of truth until then.

## Model identity and confidence tiers

Every surface traces to one training run through a **model bundle**
(manifest schema `propagation.model-bundle.v1`, written by
`scripts/train_bundle.py` via `propagation.models.bundle.ModelBundle`).

- **`model` object.** The surface's `model` is copied unchanged from the
  bundle manifest's `model` object, which has exactly the contract's keys.
  A publisher never computes these values itself.
  - `model.id` — the model family, `gbt` (`GBTModel.model_id`).
  - `model.version` — by default the UTC date of the training run as
    `YYYY.MM.DD` (override with `--version`). The bundle directory is
    `<id>-<version>` and an existing one is never overwritten, so one
    version is one training run.
  - `model.trained_through` — the UTC date of the latest training label
    `window_start`, calibration tail included (every label row goes to
    `fit`, which splits off the early-stopping/calibration tail). Spots are
    cut at the end of the inclusive `--train-end` date before receiver
    uptime is built, because uptime pads each spot 30 minutes before its
    window and a later spot would otherwise create earlier negatives. The
    value is computed from the data, so it is earlier than `--train-end`
    when the data ends early; the requested date is kept separately in the
    manifest's `training.requested_end_date`.
- **`confidence` tier per cell.** `n_labels` is the number of training
  label rows (positive and negative) for the cell `(tx_field, rx_field,
  band)`, counted on the unsampled labels of the training folds only — never
  evaluation data.
  - Tier 0: `n_labels < 100`, or the cell (including its band) is absent
    from the bundle's table.
  - Tier 1: `100 <= n_labels < 1000`.
  - Tier 2: `n_labels >= 1000`.
  - The default cut points are 100 and 1000. A cell holds at most 96 label
    rows a day, so 100 is about one fully active day and 1000 about ten;
    counts scale with the training window. The cut points are stored in the
    manifest's `confidence.cut_points` (the table in `confidence.json`) and
    a publisher uses the bundle's values, so a later bundle can change them
    without a schema change.
- **`training.space_weather`.** How much space weather the training run
  had (PRO-42, docs/DECISIONS/0014-omni2-lead-in-year-and-cache-finality.md).
  `omni2_years` lists every OMNI2 year read, starting one year before the
  earliest training month. `matrices` holds one `train` entry per horizon
  with `horizon_hours`, `rows` (training label rows) and `null_share`: for
  each of the 11 space-weather features, the share of rows where it is
  null, rounded to 6 significant digits. The share measures presence, not
  completeness: `f107_smoothed_27d` stays non-null over a short 27-day
  window, so read it with `f107_daily`. Bundles written before PRO-42 lack
  the key.
- **Integrity.** The manifest holds a SHA-256 for every bundle file except
  itself, and the loader verifies every hash, refuses missing, unlisted or
  symlinked files, and checks each booster's tree count before parsing
  anything. Nothing in a bundle is a pickle. This guards against
  corruption and accidental edits, not against a deliberate rewrite of the
  manifest and the files together (bundles are not signed).

## Live surfaces

A surface written by the live scorer (`python -m propagation.serving.score`,
PRO-29; operator notes in docs/serving.md) carries an optional top-level
`inputs` object, an additive property within v1. It says how old each input
was and why a surface abstained. A consumer may ignore it; one that reads it
can explain a null surface.

- `inputs.abstained` — `true` when every `p_open_pct` slot is null because an
  input failed its freshness rule. `null` slots keep their v1 meaning
  (abstain); this only says why.
- `inputs.abstained_on` — the inputs that caused it, in the order `spots`,
  `kp`, `f107`, `bz_gsm`, `solar_wind_speed`, `dst`; empty when not
  abstained.
- One object per input: `spots`, `kp`, `f107`, `bz_gsm`,
  `solar_wind_speed`, `dst`. Each has:
  - `newest` — the newest spot `ts`, or the newest hourly stamp with a value,
    as RFC 3339 UTC, or `null` when there is none;
  - `age_s` — whole seconds from `newest` to `generated_at` (`null` when
    `newest` is);
  - `limit_s` — the freshness limit in seconds;
  - `status` — `ok`, `too_old` when `age_s > limit_s`, or `missing` when
    there is no value at all.
- `spots` also has `files` (hourly files read) and `rows` (spot rows used).
- Each space-weather input also has `filled_hours`: the hours the scorer
  filled with the input's newest value because its feed had not published
  them yet. The scorer fills only hours whose value would already be
  available at `valid_from`, and only while that newest value became
  available no more than 3 hours (`bz_gsm`, `solar_wind_speed`, `dst`), 4
  hours (`kp`) or 48 hours (`f107`) before `valid_from`. Past that the
  input's features are null and listed in `null_features` (docs/serving.md
  explains the fill). It is 0 when the feeds are current. When the live SWPC
  feed for that input failed, it also has `error`, the feed's one-line error.
- `inputs.null_features` — the space-weather model features that were null
  for every cell, or `null` when no feature matrix was built (abstained, or
  zero cells).

Spots that are `too_old` or `missing` abstain the surface, and so does a
space-weather input that is `too_old`. A space-weather input that is
`missing` does not: its features go to the model as null and appear in
`null_features`. `contracts/examples/live-inputs.json` shows the block.

**Live population.** A live surface lists every cell on the bundle's bands
that was in the activity-gated universe in any window from `valid_from` − 24
hours through the `valid_from` window, judged from spots up to the scoring
time. Evaluation scored a cell only at windows where it was in the universe,
judged with spots up to 45 minutes after the window (docs/REVIEW-FINDINGS.md
R2). So a live surface includes cells evaluation would have left unlabeled
(active yesterday, quiet now) and leaves out cells that first become active
after the scoring time, and evaluation scores do not describe live output
exactly. Live output carries no quality claim.

## Validation and limits

`python -m propagation.contract validate PATH [--now TIME]` checks one surface
file. `PATH` is a file, or `-` for standard input; plain JSON and gzip are both
accepted. In Python, `read_document(path)` does the bounded read and raises
`Refused` with one problem, and `validate(document, now)` returns a list of
typed problems (`kind`, JSON Pointer `path`, `message`) without reading a file
or the clock. `exit_code(problems)` maps the list to the command's exit code.

**Exit codes.** exit 0: valid. exit 1: refused (any problem other than
staleness, including an unreadable file). exit 2: well formed but stale.
exit 64: command-line usage error (so that 2 always means stale). The command
prints at most 20 problems, each message cut to 300 characters.

**Rules beyond the schema.** `validate()` runs these gates in order, and each
gate stops the run when it finds a problem, so the schema walk only sees a
document of bounded size:

1. The document is an object, and `schema` equals
   `propagation.prediction-surface.v1` (a wrong or missing value is
   `wrong_version`).
2. `n_cells` is a non-negative integer, `horizons_s` an array and `columns` an
   object.
3. The limits below (over the cell limit, the horizon-slot limit is not also
   reported), then every `horizons_s` entry is an integer, because the schema's
   `uniqueItems` check is quadratic on items it cannot sort.
4. Shape: every array-valued member of `columns`, known or unknown, has
   `n_cells` elements. Every row of `p_open_pct` and `snr_db_ft8eq_p50` has one
   entry per horizon. Inner lengths of unknown additive columns are not
   checked, because v1 does not say which of them are per-horizon.
5. The JSON Schema walk, with `date-time` format checks on.
6. Then, all reported together: `horizons_s` ascends; no cell repeats, where a
   cell is the directional triple (`tx_field`, `rx_field`, `band`), so FN->JO
   and JO->FN are different cells; `valid_from` is on a quarter hour (minute in
   {0, 15, 30, 45}, seconds and microseconds both 0); `generated_at` is not
   after `valid_until`; every time is UTC (offset zero: `Z`, `+00:00` and
   `-00:00` pass, lower-case `t` and `z` pass, `+02:00` is refused; a time
   refused as not UTC is not also checked against the two rules before it).

Unknown extra properties pass at every level, as additive evolution requires.

**Staleness.** A surface is stale when `now > valid_until`, strictly. The
command judges staleness only when `--now` is given (`--now now` reads the
system clock), and only for a file with no other problem: a file that is both
broken and out of date exits 1.

**Limits.** Each byte limit is "smaller than": the reader asks `zlib` for at
most `limit - produced` bytes and refuses when the output reaches the limit, so
no more than 25,000,000 bytes are ever decompressed.

| Limit | Value | Applies to |
|---|---|---|
| Compressed size | under 10,000,000 bytes | gzip input, as read |
| Expanded size | under 25,000,000 bytes | the JSON text, after gzip if any |
| Cells | `n_cells` at most 100,000, and no `columns` array longer than 100,000 | the document |
| Horizon slots | `n_cells` × number of horizons at most 600,000 (an empty surface counts as 1 cell) | the document |

Measurements behind them: 20,000 cells is 1.41 MB compact, 1.73 MB with default
separators and 291 kB gzipped; 100,000 cells is 7.04 MB, 8.64 MB and 1.38 MB.
The schema walk costs about 120 µs per cell, so the cell limit bounds it near
13 s of CPU. The horizon-slot limit closes a case the other three miss: 60 cells
× 86,401 horizons is 21 MB and took 85 s of schema time. 600,000 slots equals
100,000 cells at the canonical 6 horizons. Deflate tops out near 1029:1, so a
real surface is far below the compressed limit and a gzip bomb hits the
expanded limit first.

**Gzip and JSON rules.** Gzip is detected by its first two bytes (`1f 8b`), not
the file name. The input must be exactly one complete gzip member: truncation,
a second member and trailing bytes are refused, so the validator checks the
same bytes a consumer's decoder sees. JSON text must be UTF-8 with no
byte-order mark. `NaN`, `Infinity` and `-Infinity` are refused. Duplicate
object keys are refused, because parsers disagree on which one wins. Nesting
too deep to parse and integers longer than 4,300 digits are refused.

**Examples.** `contracts/examples/index.json` lists pinned example files
(valid, additive, abstaining, stale, wrong version, and one malformed file per
rule) with the exit code and problems each one gives. Oversized cases are
recipes in the index that the tests generate, not committed files.

## Consumer obligations (summary)

1. Validate `schema` const before parsing.
2. Ignore unknown properties.
3. Treat `valid_until` as a hard staleness deadline.
4. Render `null` as absence, missing cells as "not scored".
5. Do not interpolate between horizons without labeling it as interpolation.
6. Refuse a file that breaks a rule or limit in Validation and limits.
