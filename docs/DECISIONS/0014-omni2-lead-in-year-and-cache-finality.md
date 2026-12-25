# 0014: OMNI2 is read from the year before the first label month, and a cached year counts as final only from 1 April of the next year

## Status

Accepted.

## Context

Training and evaluation scripts fetched OMNI2 only for the years of their
label months, and `fetch_omni2_year` never refreshed a cached year file. Both
left blanks in the space-weather features, with no message.

1. **The start of a range.** The features read values from before the first
   label window: Kp lags up to 48 h, as-of joins with tolerances, and a
   27-day rolling F10.7 mean
   (`src/propagation/features/spaceweather.py`, ADR 0012). With only the
   label year fetched, a January 2024 range had `kp_now` null on 0.44% of
   rows, `kp_lag48h` on 6.89%, `f107_daily` and `f107_smoothed_27d` on
   3.26%, and `bz_gsm_now` on 0.17%. The 2024-01-01T00:00Z window had all
   four Kp/F10.7 values null, and the 27-day mean was taken over fewer days
   for the first 27 days. With 2023 added, every share was 0.00%. ADR 0012
   left fetching the previous year to the re-run.
2. **The end of a range.** NASA pre-allocates each OMNI2 year file at full
   length and fills the unmeasured tail with fill values. A cached copy of
   the current year therefore does not get shorter as it ages. It nulls
   every row after its download date. A stale `omni2_2026.dat` downloaded on
   2026-10-15 made every space-weather feature 100% null for windows from
   2026-12-01 to 2026-12-20, and the fetch made no network call and printed
   nothing.

OMNI2 lags the present: the research for PRO-42 measured up to 34 days for
Bz, and upstream `Last-Modified` dates show revisions to a year's file for a
year or more.

## Decision

Rules live in `src/propagation/data/spaceweather.py` and
`src/propagation/features/coverage.py`. The feature code and ADR 0012's
rules do not change.

1. **D1. The lead-in year is always fetched.** `omni2_year_range(months)`
   returns `(min(year) - 1, max(year))` for label months in `YYYY-MM` form,
   and every training and evaluation script fetches that range:
   `scripts/train_bundle.py` over `--train-months`; `scripts/eval_m2.py`,
   the `scripts/eval_m3.py` sweep and its acceptance mode over train plus
   eval months; `scripts/eval_storm_case_studies.py` over train months plus
   the storms' eval months. The rule is unconditional, so it does not
   hard-code the feature lookbacks. It costs one cached file of about
   2.9 MB.
2. **D3. A cached year is final only in a copy downloaded on or after
   1 April of the next year, 00:00 UTC.** `omni2_final_from(year)` returns
   that instant, and `fetch_omni2_year` compares it with the cache file's
   mtime. Any older copy is downloaded again on every fetch, with one stdout
   line naming the file and the reason. The rule reads the file's mtime, not
   the clock: "the year has ended" alone would treat an `omni2_2025.dat`
   downloaded in October 2025 as final in 2026 and null every December
   row. Three months is more than twice the 34-day lag measured. Copy cache
   files with `cp -p`: a plain `cp` resets the mtime and can make a stale
   copy look final. Delete a file to force a download.
3. **D5. A failed refresh keeps a readable cached copy.** When the download
   fails (an `httpx` error, an `OSError`, or a body that is not an OMNI2
   year file) and a readable cached copy exists, the fetch prints
   `Warning: could not download omni2_<year>.dat (...); using the cached
   copy from <date>.` on stderr and returns that copy. The run does not
   fail; the null shares below record the damage. With no readable cached
   copy, the error propagates.
4. **D6. Downloads are validated, then written atomically.** A download
   must parse as OMNI2 and hold at least one row before anything is
   written. The write goes through a temporary file in the cache directory
   and `os.replace`, and the temporary file is removed on any interruption,
   so the cache never holds a partial or non-OMNI2 file. A final-by-date
   cached copy that does not parse is downloaded again. There is no
   row-count check (the repository's own fixtures hold 3 and 744 rows).
5. **D8. Each script reports the space-weather null share.** For one
   feature matrix and one of the 11 space-weather features
   (`matrix.SPACEWEATHER_COLUMNS`), `null_share = (rows where the feature
   is null) / (rows in the matrix)`, rounded to 6 significant digits so one
   null in millions of rows stays above 0. Each script prints one line per
   matrix it builds:
   `space weather null share, <matrix> h=<hours>h, <rows> rows: kp_now 0.00%, ...`.
6. **D9. The shares are recorded** in one block shape,
   `{"omni2_years": [y0, ..., y1], "matrices": [{"matrix", "horizon_hours",
   "rows", "null_share"}]}`: in the bundle manifest's
   `training.space_weather` (`scripts/train_bundle.py`, one `train` entry
   per horizon); in the `space_weather` key of the acceptance reports
   `public.json` and `augmented.json` (`scripts/eval_m3.py
   --acceptance-pskreporter-dir`, with a `train_augmented` entry when the
   cqdx arm runs); and in `spaceweather_coverage.json` in the report
   directory of `scripts/eval_m2.py`, the `scripts/eval_m3.py` sweep and
   `scripts/eval_storm_case_studies.py`.

## Consequences

- The share measures presence, not completeness. `f107_smoothed_27d` stays
  non-null while its 27-day window holds fewer than 27 days, so read it
  together with `f107_daily`. The lead-in year fixes the short window at
  the start of a range; a short window at the end of a live range remains,
  and only `f107_daily`'s share reveals it.
- A run whose range includes the current year downloads that year on every
  run, until 1 April of the next year. Offline, it prints the warning,
  continues with the cached copy and records the resulting null shares.
- The newest weeks of a live training range may still be absent upstream.
  The coverage line makes that visible; it never fails the run.
- Bundles written before PRO-42 have no `training.space_weather` key.
  `ModelBundle.load` accepts either.
- The published M2/M3 scores still need PRO-43's re-run, which this change
  unblocks.
- ADR 0012's rules are unchanged. Its consequence on fetched ranges now
  points here.

## Alternatives considered

- **Clock-only finality ("the year has ended").** Rejected (D3): a copy
  downloaded before the year ended would count as final the next day.
- **A conditional lead-in** (only for ranges that start within about 27
  days of 1 January). Rejected (D1): it hard-codes the lookbacks of
  `features/spaceweather.py` and goes stale when they change.
- **A row-count completeness check** (24 x days in the year). Rejected
  (D6): it rejects the repository's short fixtures, NASA's files are full
  length anyway, and atomic writes already remove torn files.
- **A refresh throttle** (for example once a day, as `ssn_on_or_before`
  does). Rejected: a second knob for a small file on rare runs. Each
  download prints a line, so a refresh is never silent.
