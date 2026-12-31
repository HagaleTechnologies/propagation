# Live scoring (`serving/score.py`)

`python -m propagation.serving.score` turns the last day of spots, a
space-weather frame and a model bundle into one `prediction-surface.v1` file
(PRO-29). It is the producer side of the contract; what a consumer needs to
read the file is in docs/SPEC-contract-notes.md, including its
`## Live surfaces` section. This page is for whoever runs the command.

This command writes one file and exits. `python -m propagation.serving.cycle`
(PRO-30, docs/publishing.md) runs the same scoring for an outside scheduler
and publishes the result at a stable name. `python -m propagation.eval.scoreboard`
(PRO-31, docs/scoreboard.md) scores stored surfaces daily against spot-derived
labels; uploading and hosting the scoreboard are not built.

## The command

```console
$ python -m propagation.serving.score --bundle DIR --spots-dir DIR \
    --space-weather PATH|live --out PATH [--now TIME]
```

- `--bundle`: a model bundle directory, loaded with `ModelBundle.load`
  (every file hash-checked). The surface's `model` block, `horizons_s` and
  bands come from the bundle; a horizon the bundle has no model for is never
  listed.
- `--spots-dir`: a directory of hourly spot files named
  `<source>-YYYY-MM-DDTHH.parquet`. The PSK Reporter collector writes
  `pskreporter-…`. `python -m propagation.data.wspr_live` writes
  `wsprnet-…` from wspr.live (docs/wspr-live.md).
- `--space-weather`: a Parquet file in the OMNI2 frame shape
  (`SPACEWEATHER_SCHEMA`: `time`, `kp`, `f107`, `bz_gsm`,
  `solar_wind_speed`, `dst`), or `live` to call `fetch_swpc_live(now)`.
- `--out`: the surface file. A name ending `.gz` is written gzipped. The
  file is written to a temporary name in the same directory, then renamed,
  so a reader never sees half a file.
- `--now`: RFC 3339 with an offset, or `now`; the default is the system
  clock. Same parser as `python -m propagation.contract validate --now`.

The issue time is `now` truncated to whole seconds. `valid_from` is `now`
floored to the quarter hour, `valid_until` is `valid_from` + 30 minutes and
`generated_at` is `now`.

Exit codes:

| Exit | Meaning |
|---|---|
| 0 | scored and written |
| 2 | written but abstained (every `p_open_pct` null) |
| 1 | failed, nothing written (`failed:` line on standard error) |
| 64 | command-line usage error |

Before writing, the command runs `propagation.contract.validate` on the
finished document and writes nothing if it reports a problem
(`failed: the surface breaks the contract (N problems)`, then up to 20
problem lines). This also enforces the validator's cell and horizon-slot
limits on live output.

Sample output (a space-weather frame that lags like the live SWPC frame, with
its solar wind and Dst feeds 2 hours late, so their newest value is 09:00):

```console
$ python -m propagation.serving.score --bundle bundle/gbt-2026.01.19 --spots-dir spots \
    --space-weather omni_lagged.parquet --now 2026-01-20T12:07:00Z --out lagged.json
scored: lagged.json
  model gbt version 2026.01.19, trained through 2026-01-18
  valid 2026-01-20T12:00:00Z to 2026-01-20T12:30:00Z, generated 2026-01-20T12:07:00Z
  72 cells x 2 horizons (horizons_s 0, 10800)
  input            status   newest                      age     limit
  spots            ok       2026-01-20T12:06:58Z    0:00:02   0:30:00  26 files, 15,187 rows
  kp               ok       2026-01-20T11:00:00Z    1:07:00   6:00:00
  f107             ok       2026-01-20T11:00:00Z    1:07:00  48:00:00
  bz_gsm           ok       2026-01-20T09:00:00Z    3:07:00   6:00:00  filled 1 h
  solar_wind_speed ok       2026-01-20T09:00:00Z    3:07:00   6:00:00  filled 1 h
  dst              ok       2026-01-20T09:00:00Z    3:07:00   6:00:00  filled 1 h
```

An abstained run prints `abstained:` instead of `scored:` and ends with a
line naming the input, for example `every p_open_pct is null: abstained on
spots`.

## What it reads

- **Hourly spot files.** Only names matching
  `<source>-YYYY-MM-DDTHH.parquet` whose hour lies from the hour of
  `valid_from` − 24h30m to the hour of `now` are opened. A missing hour is
  not an error. A file without the spot columns (`source`, `ts`, `band`,
  `mode`, `dx_call`, `de_call`, `dx_grid`, `de_grid`) fails the run and is
  named in the `failed:` line. The writer is trusted to have run hygiene;
  cross-file duplicates are removed with `dedup_spots`.
- **24h30m of history.** The live path needs spots from `valid_from` −
  24h30m. Receiver uptime pads each spot 30 minutes before its window
  (`features/uptime.py`), and `same_hour_yesterday_open` reads the label at
  `valid_from` − 24h, whose negatives depend on spots up to 30 minutes
  earlier. With only 24 hours read, that feature is null where evaluation
  has 0.
- **Bundle bands only.** Rows on bands the bundle has no model for are
  dropped.
- **Rows after `now` are dropped**, inside `score()` as well as in the
  reader. A spot after the scoring time can create a monitor, and so a
  negative label, for a window before it; one future monitor spot is enough
  to add cells to the surface.

Labels and features are built by the same functions training and evaluation
use (`build_receiver_uptime`, `build_universe`, `build_labels`,
`build_feature_matrix`), per band, with no second feature path. The horizon
convention: the issue time is fixed at `valid_from` and the target window is
`valid_from` + h. Time and solar features belong to the target window;
history and space-weather features belong to the issue time. So a run builds
the whole matrix once, for its first horizon, and for each later horizon
recomputes only `window_start` and the time and solar columns with the same
builders (`retarget_feature_matrix` calls `add_time_features` and
`add_solar_features`, PRO-44); a horizon that is not a multiple of 900 s is
built in full. At h = 0 a live probability equals the evaluation path's to
within 1e-6.

## Which cells a surface lists

A live surface lists every cell `(tx_field, rx_field, band)` on the bundle's
bands that was in the activity-gated universe in any window from
`valid_from` − 24 hours through the `valid_from` window, judged from spots up
to the scoring time. The same cells are listed for every horizon, sorted by
band order, then `tx_field`, then `rx_field`. This population differs from
the one evaluation scored (docs/REVIEW-FINDINGS.md R2); the consumer-facing
statement is in docs/SPEC-contract-notes.md `## Live surfaces`.

## Freshness limits and abstention

Each input's age is measured from its newest value to `now`. Limits:

| Input | Limit (s) | Normal age live | Too old means |
|---|---|---|---|
| `spots` | 1,800 (30 min) | under 6 min after the PRO-26 timer flush; up to 60 min before it | abstain |
| `kp` | 21,600 (6 h) | 1 to 4 h by hourly stamp (a 3-hour block is used once it has ended) | abstain |
| `f107` | 172,800 (48 h) | 1 to 2 h by stamp (the day's reading fills all 24 hours) | abstain |
| `bz_gsm` | 21,600 (6 h) | 1 to 2 h | abstain |
| `solar_wind_speed` | 21,600 (6 h) | 1 to 2 h | abstain |
| `dst` | 21,600 (6 h) | 1 to 2 h | abstain |

An age equal to the limit is `ok`; one second more is `too_old`. Spots that
are `too_old` or `missing` abstain. A space-weather input that is `too_old`
abstains (PRO-29's rule; PRO-53 asks whether it should score with that
input's features null instead). The fill below never carries a value that
old, so its features would be null anyway. A space-weather input that is `missing` (no value in the frame at
all, for example a dead SWPC feed) does not abstain: its features go to the
model as null, which the model accepts, and the `inputs` block records them in
`null_features`.

Abstaining writes a valid file with the full cell list and `confidence`, every
`p_open_pct` slot null, and `inputs.abstained_on` naming the inputs. The model
is not run when abstaining or when there are no cells (`build_feature_matrix`
raises on an empty target frame).

## The space-weather fill

`fetch_swpc_live` uses finished periods only, so its newest row is 1 to 2
hours behind `now`. Since PRO-23 the feature code reads each value from its
period end plus 5 minutes
(docs/DECISIONS/0012-spaceweather-features-join-on-availability-time.md), so
with current feeds the newest live rows feed the "now" features directly and
the fill changes nothing.

When a feed is late, the hours it has not published yet are null rows in the
frame, and the feature code reads a period with only null rows as null. That
hides the older values behind it. Before building features the scorer fills
those hours (PRO-34,
docs/DECISIONS/0017-live-space-weather-fill-limits.md):

- for each input it takes the newest value whose period is available at
  `valid_from` (period end plus 5 minutes at or before `valid_from`);
- it writes that value into the later rows whose periods are also available
  at `valid_from`;
- it does so only while that value became available no more than the input's
  fill limit before `valid_from`, inclusive.

| Input | Fill limit | Feature-code tolerance (training) | Freshness limit before abstaining |
|---|---|---|---|
| `bz_gsm`, `solar_wind_speed`, `dst` | 3 h | 1 h | 6 h |
| `kp` | 4 h | 4 h | 6 h |
| `f107` | 48 h | 48 h | 48 h |

For example, at `valid_from` 14:15 the 11:00 hour of solar wind (available
12:05, 2 h 10 min earlier) feeds `bz_gsm_now`; the 10:00 hour (available
11:05, 3 h 10 min earlier) does not, and the feature is null. On the
15-minute issue grid an hour H is used through `valid_from` H + 4:00 and is
blank from H + 4:15.

Kp: a 3-hour block SWPC has not published yet does not hide the block before
it while that block became available at most 4 h before `valid_from`, the
same 4 h tolerance training uses. F10.7: a missed day is carried for at most
48 h.

Interior gaps before an input's newest value are never filled, and periods
not yet available at `valid_from` are left as they are, so the fill adds no
look-ahead. Rows stamped after `now` are dropped. A Parquet frame
(`--space-weather PATH`) that ends early is padded with null rows through the
newest hour available at `valid_from`, so `PATH` and `live` follow one rule.

`filled_hours` counts the hours the fill wrote for each input; it is 0 when
the feeds are current. Past a fill limit the input's features are null and
listed in `null_features`, and the surface still publishes. Past the
freshness limit the surface abstains. Training and evaluation never run this
code.

## Running it

- **Threads.** Set `OMP_NUM_THREADS` to the container's CPU quota (the
  `cpu.max` quota divided by its period). LightGBM otherwise starts one
  thread per host core: on a 2-CPU quota of a 32-core host an uncapped
  `GBTModel.fit` did not finish in 120 s. `tests/conftest.py` caps it for
  pytest; production code never sets it.
- **Memory** grows about 2 GB per million spots in the 24h30m window (the
  PRO-29 benchmark below peaked at 2,349 MiB with 985,027 spots read).
- **PRO-26 dependency.** Until the collector's timer flush ships, the PSK
  Reporter collector flushes only when the UTC hour changes, so a run in the
  second half of an hour sees spots up to 60 minutes old and abstains under
  the 30-minute limit. The scorer is correct either way; it is only useful on
  a schedule after PRO-26.

## Benchmark

`scripts/bench_score.py --work-dir DIR` builds a synthetic case (hourly spot
files for 100 × 100 fields on 20m and 15m, an OMNI-shaped frame, a bundle
whose six horizons share one fixed-size booster of 127 leaves), runs the
command in a fresh process, validates the output and prints one record line
with wall time and the child's peak RSS. Targets: under 300 s and under
4,096 MiB.

| Cells | Horizons | Spots | Trees per horizon | Wall (s) | Peak RSS (MiB) | CPU quota | OMP_NUM_THREADS | Load average |
|---|---|---|---|---|---|---|---|---|
| 20,000 | 6 | 1,063,419 | 2,000 | 106.6 | 2,349 | 6 | 6 | 25.2 to 41.1 |
| 20,000 | 6 | 821,683 | 2,000 | 206.0 | 1,440 | 2 | 2 | 47.5 |
| 20,000 | 6 | 1,063,419 | 2,000 | 175.2 | 1,700 | 2 (taskset) | 2 | 27.0 to 25.2 |
| 20,000 | 6 | 1,063,419 | 2,000 | 53.3 | 1,636 | 2 (taskset) | 2 | 25.2 to 18.9 |

The first row is the PRO-29 implementation run of this script, on
2026-12-24: `OMP_NUM_THREADS=6 uv run python scripts/bench_score.py
--work-dir "$(mktemp -d)"` in a container with `cpu.max` `600000 100000` on a
32-core host (Python 3.12.3, polars 2.2.0, LightGBM 4.7.0). Building the
inputs and the booster took 24.6 s; the timed child run printed
`cells=20000 horizons=6 spots=1063419 trees=2000 wall_s=106.6
peak_rss_mib=2349 exit=0 problems=0`. The Spots column counts generated
spots; the scorer read 985,027 of them from 25 hourly files. The load
average is the 1-minute value before and after the run.

The second row is the plan-phase prototype run (a 2-CPU quota of a 32-core
host with load average 47.5, same library versions). Stage split on the
same inputs: bundle load 1.0 s, read 1.3 s, labels 6.1 s, features 32.0 s per
horizon, predict 1.9 s per horizon. Features, not the model, set the cost.

The third and fourth rows are the PRO-44 before and after pair, measured
back to back in one container on 2026-12-26. The third row is `origin/main`
at `9dfcfe4` (its `src` and `contracts` extracted with `git archive` and put
first on `PYTHONPATH`), the fourth is the PRO-44 branch. The container's
`cpu.max` was `600000 100000` on a 32-core host, so every run was pinned to
two CPUs: `OMP_NUM_THREADS=2 taskset -c 0,1 uv run python
scripts/bench_score.py --work-dir DIR` (Python 3.12.3, polars 2.2.0,
LightGBM 4.7.0). Each run built its own identical inputs (47 to 57 s). The
record lines, with the 1-minute load average before and after each run:

- before, pair A (load 26.96 to 25.15): `cells=20000 horizons=6
  spots=1063419 trees=2000 wall_s=175.2 peak_rss_mib=1700 exit=0 problems=0`
- after, pair A (load 25.15 to 18.87): `cells=20000 horizons=6
  spots=1063419 trees=2000 wall_s=53.3 peak_rss_mib=1636 exit=0 problems=0`
- after, pair B (load 18.87 to 23.44): `cells=20000 horizons=6
  spots=1063419 trees=2000 wall_s=63.5 peak_rss_mib=1590 exit=0 problems=0`
- before, pair B (load 23.44 to 31.05): `cells=20000 horizons=6
  spots=1063419 trees=2000 wall_s=200.7 peak_rss_mib=1699 exit=0 problems=0`

Pair A is 3.29 times faster and pair B 3.16 times. `cmp` found the before
and after surface files byte-identical in both pairs (742,275 bytes each).

Before PRO-44 every horizon rebuilt the whole matrix. The PRO-44 research
timed each builder on these inputs on 2 CPUs: per horizon, history took
about 23 s, solar about 2.4 s, geometry about 0.2 s, and time, band and
space weather about 0.01 s, of about 25.7 s. A run now builds history,
space weather, geometry and band once, so an extra horizon costs about one
solar step. After PRO-44, 40,000 cells (`--tx-fields 200 --rx-fields 100`,
2,134,081 spots) took 152.1 s with a peak RSS of 2,604 MiB on the
same two CPUs (load 31.05 to 39.94), under the 300 s target.

## What this does not claim

Live output carries no quality claim. The evaluation scores in
docs/DECISIONS/ describe the evaluation population, not live surfaces:

- the live cell population differs (docs/REVIEW-FINDINGS.md R2);
- live Kp and Dst are provisional, live Kp is hours old, and the fill
  carries a late feed's newest value for up to 3 h (4 h for Kp, 48 h for
  F10.7), where training's limit for hourly values is 1 h, while training saw
  OMNI2's definitive values (docs/DECISIONS/0008-live-spaceweather-frame.md);
- `snr_db_ft8eq_p50` is not produced.
