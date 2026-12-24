# Live scoreboard (`eval/scoreboard.py`)

`python -m propagation.eval.scoreboard` scores one UTC day of stored
prediction surfaces against what the spots of that day show (PRO-31). For
each model version, band and horizon it writes the model's Brier score,
clipped log loss, pair count, open rate and coverage, next to the same
measures for climatology on the same pairs and for P.533 on its own pairs.
After every run it rewrites a Markdown and a JSON summary of the last 7 and
30 days. The design record is docs/DECISIONS/0013-live-scoreboard.md. This
page is for whoever runs the command.

## The command

```console
python -m propagation.eval.scoreboard --surfaces-dir DIR --spots-dir DIR --out-dir DIR --day YYYY-MM-DD
    [--climatology-days N] [--no-p533] [--p533-workers N] [--allow-less-data]
```

- `--surfaces-dir`: a directory of v1 surfaces named
  `surface-YYYYMMDDTHHMMSSZ.json.gz`, the publisher's names
  (docs/publishing.md "Files"). Usually the publisher's `--out-dir`. Point it
  at `<out-dir>/replay` to score replays. Only the top level is read.
  `latest.json.gz` and other names are ignored.
- `--spots-dir`: the hourly spot files `<source>-YYYY-MM-DDTHH.parquet` that
  the scorer reads (docs/serving.md).
- `--out-dir`: where the history, summaries and caches live. Created if
  missing.
- `--day`: the UTC day to score. It must be over: its labels need spots until
  00:30 UTC the next day, so the command refuses a day whose end plus 30
  minutes is still in the future.
- `--climatology-days`: how many days the climatology baseline learns from.
  Default 28, at least 1. For horizon h they are the days before
  `--day` minus ceil(h / 24 h) days, so h = 0 uses the days before `--day`.
- `--no-p533`: leave the P.533 columns empty with the reason
  `skipped (--no-p533)`.
- `--p533-workers`: threads for P.533 calls, at least 1. Default: the CPU
  count, as `P533Model` does.
- `--allow-less-data`: replace a stored day even when this run found fewer
  surfaces or fewer spot files than the stored rows used.

A run prints a first line `scored: DAY (N rows; replaced M)`, or
`scored: DAY (N rows; new day)`, then the surface, spot, climatology and
P.533 inputs it used and one table per model version. Warnings start with
`  warning:`, for example
`  warning: horizon 1234 s is not a multiple of 900 s; not scored` or
`  warning: climatology skips 2026-06-02: <message>`.

| Exit | Meaning |
|---|---|
| 0 | scored: the day's rows, the label counts and both summaries were written |
| 1 | failed: an input error, a refused re-score, or a write error; a `failed:` line goes to standard error and the history is unchanged |
| 64 | usage error, including a `--day` that is not over yet |
| 75 | busy: another run holds `.scoreboard.lock`; nothing was read or written |

## Files

All files live in `--out-dir`.

| File | What it holds |
|---|---|
| `scoreboard.parquet` | the history: one row per day, model version, band and horizon |
| `summary.json` | the last 7 and 30 days, schema `propagation.scoreboard-summary.v1` |
| `summary.md` | the same summary, for people |
| `label_counts/YYYY-MM-DD.parquet` | per-day label counts that the climatology baseline learns from |
| `cache/p533_scores.parquet` | P.533 scores by (cell, band, month, hour, SSN) |
| `cache/swpc_solar_cycle.json` | SWPC monthly sunspot numbers |
| `.scoreboard.lock` | held with `flock` while a run works; do not delete it |

Every file is written to a temporary file in the same directory and then
renamed over the old one, so a reader never sees half a file. The history
schema is listed in ADR 0013 D14. Each row keeps sums as well as means, so
the summaries pool days exactly without reading spots again.

## What is scored

Both summaries carry this statement:

> Scored set: cells (transmit field, receive field, band, 15-minute window) in the activity-gated label universe, meaning at least one qualifying spot, or an active monitor and transmitter on that band. A cell with no label is not scored and is not treated as closed. Scores describe paths where activity was observable, not all paths.

And this one about weights:

> Every scored pair weighs 1, the same as scripts/eval_m3.py: the evaluation drivers pass no weight column (ADR 0011). The scored set is the full unsampled label set.

A slot is one `p_open_pct` entry of one stored surface: a cell and a
horizon. Its target window is `valid_from + horizon`. A slot belongs to the
UTC day of its target window, so a +3h slot issued at 22:00 belongs to the
next day. The command therefore reads surfaces whose `valid_from` runs from
24 hours before the day to 23:45 on the day.

Labels come from the same code evaluation uses (`build_receiver_uptime`,
`build_universe` and `build_labels`, through `serving.score.live_labels`).
They are built from spots between 23:30 the day before and 00:30 the day
after, because receiver uptime looks 30 minutes either side of a window, and
only windows inside the day are kept. A slot is paired with a label on
transmit field, receive field, band and window. A slot with no label is not
scored. A label with no slot is not scored either.

## Measures

| Measure | Definition |
|---|---|
| n_windows | distinct target windows in the day that have slots (at most 96) |
| coverage | non-null slots divided by all slots with a target in the day, labeled or not |
| n_labeled | slots that have a label, null or not |
| pairs | slots with a label and a non-null forecast; only these enter scores |
| open rate | open pairs divided by pairs |
| Brier | mean of (p - open)^2 over pairs, p = `p_open_pct` / 100, not clipped |
| log loss | mean of -(y ln p + (1 - y) ln(1 - p)) with p clipped to [0.005, 0.995], the range cqdx's comparison protocol uses |

A surface that abstains counts all its slots as null. A missing surface is
not an abstention: it lowers `n_windows`, not coverage. `headline_table.csv`
keeps its own log loss; the clip above is used only here and in
`eval/compare.py`.

## Baselines

Climatology is always scored. It is `ClimatologyModel` (open rate per cell
and hour of day) built with `ClimatologyModel.from_counts` from the label
counts of the 28 days before the scored day (`--climatology-days`). The day's
own labels never enter. A row with horizon h gets its own climatology that
learns only from days that ended by the earliest surface `valid_from` it
scores, D 00:00 minus h: its 28 days end ceil(h / 24 h) days earlier, so h = 0 uses
the days through D - 1 and 1 h to 24 h use the days through D - 2.
`clim_fit_days` and `clim_fit_rows` are per row. Each run writes its day's counts to
`label_counts/`. A missing earlier day is labeled from the spot directory
and its count file written, and a spot-file error on such a day skips it with
a warning. With no earlier counts at all, the climatology columns are empty
with the reason `no label history before the day`. Climatology never
abstains, so it is scored on exactly the model's pairs.

P.533 is scored when its binary is built (`uv run build-p533`). Its block
has its own pair count: the model's pairs where P.533 gave a value. It
abstains on 6m. The block repeats the model's Brier score and log loss on
that subset so the two are compared on the same pairs. The SSN is the one
for the day's month, or the newest earlier month SWPC has published. A
cached SWPC table older than 24 hours is fetched again when the month is
missing. Empty P.533 columns carry one of these reasons:

- `skipped (--no-p533)`
- `binary not built`
- `no SSN table`

## Summaries

`summary.json` and `summary.md` cover the last 7 and the last 30 days, ending
at the newest day in the history, not at the clock. The same history always
gives the same bytes. Each model version (`model_id`, `model_version`,
`trained_through`) gets its own section; versions never share a row.

Each window pools the stored sums: Brier is the sum of `brier_sum` over the
sum of `n_pairs`, and coverage is 1 minus the sum of `n_null_slots` over the
sum of `n_slots`. A row compares the model with each baseline by Brier score
on the same pairs:

- `better` when the 95% interval of the relative change lies below zero;
- `worse` when it lies above zero;
- `no clear difference` otherwise;
- `one day only` when the window holds one day, because a bootstrap over one
  day has no width;
- `not enough data` when the pooled counts have fewer than 5,000 pairs, 250
  open or 250 closed (`compare.DEFAULT_RULE`). Such a row shows its counts and
  no mark. Each baseline block checks its own counts.

The interval is a percentile bootstrap over whole UTC days with seed
20240510 and 10,000 draws, as in ADR 0011. A window with fewer than 14 days
carries a warning that its intervals are unreliable. Log loss is shown with
its point change but does not set the mark. When a baseline is empty for
every day in a window, its table is one line, for example
`P.533: empty (binary not built).`

## Scoring a day again

Run the command again for the same `--day`. It removes every history row of
that day and adds the new ones, so there are never duplicate rows for a day.
Use this when late spots arrive.

The command refuses to replace a day when this run found fewer surfaces or
fewer spot files than the stored rows recorded. It exits 1 and leaves the
history unchanged. Pass `--allow-less-data` to replace it anyway. A run that
finds no surfaces in range, or no spot files for the day, fails before it
writes anything.

## Running it daily

The command scores one day and exits. Schedule it after the day is over:

```cron
15 1 * * * cd /srv/propagation && uv run python -m propagation.eval.scoreboard --surfaces-dir public --spots-dir spots --out-dir scoreboard --day "$(date -u -d yesterday +\%F)" >> scoreboard.log 2>&1
```

`%` must be escaped as `\%` in a crontab. `date -d yesterday` is GNU
syntax; on BSD or macOS use `date -u -v-1d +\%F`.

The publisher keeps 7 days of surfaces by default (docs/publishing.md). A day
can be scored again with all its horizons only while the surfaces that
target it are still there: 6 days back for a +24 h horizon.

## Cost

- Reading: `validate` takes about 1.3 s per 20,000-cell surface (PRO-31
  research, section 2), so about 4 minutes for a day's 192 surfaces.
- P.533: about 0.12 s per new (cell, hour, month, SSN) key on 2 CPUs, and
  nothing for a cached key. The first run of a month computes every key again
  and can take hours at full size. `--no-p533` skips it and
  `--p533-workers` sets the threads.
- Memory: scoring works one horizon at a time, so the peak is about one
  horizon of one day (1.92 million slots at 20,000 cells) plus one compact
  frame per surface.

## What this does not do

- It does not host a web page or publish the summaries anywhere.
- It does not schedule itself or retrain a model.
- It does not score PR-AUC or SNR.
- It does not score every path: only cells in the activity-gated label
  universe, as stated above.
