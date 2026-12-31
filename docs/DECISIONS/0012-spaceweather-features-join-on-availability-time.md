# 0012: Space-weather features join on availability time, not on the OMNI2 start stamp

## Status

Accepted (PRO-23). Supersedes in part [[0004]]: its premise that a row
stamped exactly at `window_start` is known at that instant, and the
F10.7-only `allow_exact_matches=False` asymmetry. 0004's point that a
quantity's cadence decides its treatment still stands.

## Context

OMNI2 (`fetch_omni2_range`) and the live SWPC frame (`fetch_swpc_live`)
stamp each hourly row at the **start** of its hour. They repeat Kp over its
3-hour block and F10.7 over its UTC day. `add_spaceweather_features` joined
on that start stamp with a 1-hour backward as-of join, so every feature saw
a value from the first minute of the period the value describes:

- `kp_now` at 00:15 held the Kp of the 00:00-03:00 block, which is known
  only after 03:00. The lags had the same problem.
- `bz_gsm_now`, `solar_wind_speed_now` and `dst_now` read the hourly mean of
  the hour still in progress (up to one hour of look-ahead).
- `f107_daily` read the whole UTC day's F10.7 from 00:00:01, but the reading
  is taken near 20:00 UTC. `f107_smoothed_27d` averaged hourly rows that
  included today's partial day.

`docs/SPEC-labeling.md` section 6 rule 4 allows only as-of-available series.
A live service cannot reproduce these values, so scores built on them may be
optimistic. The 48 h CV gap does not catch it: space weather is exempt from
the gap (rule 1). The null-pattern leakage test does not catch it either,
because the leaked values are ordinary non-null numbers.

Sample rows on real OMNI2 2024, horizon 0 (plan-phase measurement):

| window_start | feature | before | after | why |
|---|---|---|---|---|
| 2024-05-10 18:15 (Gannon onset) | `kp_now` | 8.667 | 7.667 | the 18:00-21:00 block (8.667) ends 21:00 |
| 2024-05-10 18:15 | `dst_now` | -33 | 66 | the 18:00 hour ends 19:00 |
| 2024-05-10 18:15 | `bz_gsm_now` | -18.0 | -5.9 | same |
| 2024-05-11 00:15 | `bz_gsm_now` | -35.3 | 4.8 | the 00:00 hour ends 01:00 |
| 2024-07-30 03:15 | `f107_daily` | 412.9 | 230.0 | 412.9 is 30 July's reading, taken near 20:00 |

Across every 15-minute window of 2024-01, 2024-05 and 2024-09, 77-83 % of
`kp_now` values and every `f107_daily` value change under this decision.

## Decision

Every quantity is **available at its period end plus `AVAILABILITY_DELAY`
(5 min)**, and features join on that availability time. The delay is SPEC
section 6 rule 0's `Δ_avail`. It is a convention, not a measured SWPC
publication latency. The constants are exported from
`src/propagation/features/spaceweather.py`.

| quantity | features | period | available at | tolerance |
|---|---|---|---|---|
| Kp | `kp_now`, `kp_lag3h` ... `kp_lag48h` | 3-hour block aligned to 00/03/.../21 UTC | block end + 5 min | 4 h (`KP_TOLERANCE`) |
| Bz GSM, solar wind speed, Dst | `bz_gsm_now`, `solar_wind_speed_now`, `dst_now` | hour | hour end + 5 min | 1 h (`HOURLY_TOLERANCE`) |
| F10.7 | `f107_daily`, `f107_smoothed_27d` | UTC day | day end + 5 min | 48 h (`F107_TOLERANCE`) |

Rules:

1. Prediction time is `t = window_start - horizon` (unchanged).
2. A feature takes the newest period whose availability time is at or
   before `t` (inclusive). If that availability time is older than the
   tolerance, the feature is null, so a real gap still gives null.
3. A period's value is its last non-null row. A period whose rows are all
   null (OMNI2 fill values) gives null, not an older value.
4. `kp_lagNh` is `kp_now` evaluated at `t - N h`: the value that was
   available N hours before the prediction time, with the same 4 h tolerance.
5. F10.7 counts as known at the end of its UTC day, not at its ~20:00
   reading. That costs up to about 3 hours of freshness and cannot leak.
6. `f107_smoothed_27d` is the mean of the non-null daily values whose
   availability lies in `(A - 27 d, A]`, where `A` is the availability time
   of the day `f107_daily` uses. It no longer includes a partial day.
7. The same function serves OMNI2 (training and evaluation) and the live
   SWPC frame (serving), so training and serving read the same rule.

The guards are `tests/test_leakage.py::test_future_spaceweather_values_never_change_a_feature`
(changing any value whose period ends after the prediction time changes no
feature) and `tests/test_leakage.py::test_spaceweather_value_is_used_from_period_end_plus_delay`
(the 5 min boundary per quantity).

## Consequences

- The published M2 ([[0005]]), M3 ([[0006]]) and storm case-study GBT
  numbers were measured with the look-ahead. They are marked as measured
  before this fix and are not changed. Re-running them is a human step.
  Climatology and P.533 read no space-weather feature and are unaffected.
- Model bundles trained before this change still load (the column names did
  not change) but carry the look-ahead. Retrain them after merge.
- The scorer's `bridge_space_weather` stays (PRO-34). With current feeds it
  changes no feature, because the rows it appends belong to periods that
  have not ended by `valid_from`. When a feed lags past a tolerance it
  carries the last known value forward within the freshness limits, which is
  a stale value, not a later one.
- Update (PRO-34, ADR 0017): `fill_space_weather` replaces the bridge and
  carries a late feed's newest value for at most 3 h (solar wind, Dst), 4 h
  (Kp) or 48 h (F10.7).
- Eval and training scripts fetch OMNI2 for the train/eval years only, so
  the first hour (hourly means), 3 h 05 min (Kp) and 24 h 05 min (F10.7) of
  a fetched range are now null. LightGBM accepts nulls; fetching the
  previous year is left to the re-run. PRO-42 now fetches it in every
  training and evaluation script (ADR 0014).
- QA check 7's Kp buckets now use the last finished block. No code change.
- Live F10.7 for day D exists from about 20:50 UTC but is used from D+1
  00:05, the same as in training.

## Tests that changed and why

- `test_kp_lags_pick_the_right_trailing_hourly_value` was replaced by
  `test_kp_now_comes_from_the_last_finished_block` and
  `test_kp_lags_are_the_value_available_n_hours_earlier`. Its fixture
  changed Kp every hour, which real Kp never does, and it pinned `kp_now` to
  the row stamped at the prediction instant: the look-ahead itself.
- `test_f107_smoothed_27d_is_a_trailing_not_centered_mean` keeps its
  trailing-window intent. It pinned day 29's F10.7 at day 30 00:00; day 29
  becomes available at 00:05.
- `test_horizon_hours_shifts_the_asof_reference_point` and
  `tests/features/test_matrix.py::test_build_feature_matrix_forwards_horizon_hours_to_asof_features`
  keep the horizon-shift property, on a block-constant Kp fixture.
- `test_live_frame_feeds_the_spaceweather_features` is re-pinned. Its values
  were computed under the start-stamp join; it now also pins `kp_now`, which
  was null before.
- `test_bridge_fills_the_live_gap` became
  `test_bridge_changes_no_feature_on_the_current_live_frame`. The one-hour
  gap it proved no longer exists. PRO-23 closes the tolerance gap PRO-34
  tracked; removing the bridge stays with PRO-34.
- `tests/test_leakage.py`: no test failed. Its docstring described the old
  rule; it gains the boundary test and the future-values property test.
