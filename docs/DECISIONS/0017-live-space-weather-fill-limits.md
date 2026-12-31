# 0017: Live space weather is carried over unpublished hours for at most 3 h (Kp 4 h, F10.7 48 h)

## Status

Accepted (PRO-34). Builds on [[0012]]
(docs/DECISIONS/0012-spaceweather-features-join-on-availability-time.md) and
[[0008]] (docs/DECISIONS/0008-live-spaceweather-frame.md). Replaces the
PRO-29 bridge (`bridge_space_weather`) in the live scorer.

## Context

The live SWPC frame (`build_live_frame`, ADR 0008) has one row for every hour
through the hour before `as_of`. An hour a feed has not published yet is a
null cell, not a missing row. The feature code (ADR 0012) reads each value on
its period end plus `AVAILABILITY_DELAY` (5 minutes), and a period with only
null rows gives null rather than an older value. So when a feed is late, its
unpublished hours hide the older values behind them.

PRO-29's bridge handled that by carrying each `ok` input's newest value
forward to the hour of `valid_from`. It reached as far as the 6-hour
freshness limit, so live features could use solar wind, Dst and Kp values 3
to 6 hours old.

The ticket's own reproduction (2026-12-23: "now" features null for most of
each hour) predates ADR 0012 and no longer holds. Re-run on `7ee2644`, the
live frame built at 2026-12-22 14:20 gives all 11 space-weather features
non-null at every window start from 14:00 to 14:45. The defect that remains
is the opposite one: a late feed's values were used for too long.

Measured on a synthetic frame at `valid_from` 14:15 (`now` 14:20), moving the
newest hourly value back with the rows kept:

| newest hourly | age at 14:15 | bare join | the bridge | this fill | statuses |
|---|---|---|---|---|---|
| 13:00 | 0:10 | values | values | values, filled 0 | ok |
| 12:00 | 1:10 | null | values (filled 2) | values (filled 1) | ok |
| 11:00 | 2:10 | null | values (filled 3) | values (filled 2) | ok |
| 10:00 | 3:10 | null | values (filled 4) | null | ok |
| 09:00 | 4:10 | null | values (filled 5) | null | ok |
| 08:00 | 5:10 | null | null | null | too_old, abstains |

## Decision

The owner's decision on PRO-34 (Tony, 2026-12-30):

> Live forecasts use solar wind data up to 3 hours old, then treat it as missing.
> Serving only; do not change training.

- **The rule.** `fill_space_weather` (in `src/propagation/serving/score.py`)
  runs before the scorer builds features. For each input it takes the newest
  non-null value whose period is available at `valid_from` (period end +
  `AVAILABILITY_DELAY` at or before `valid_from`). It writes that value into
  the later rows whose periods are also available at `valid_from`, only while
  the value became available no more than the input's fill limit before
  `valid_from`, inclusive. Interior gaps and periods not yet available are
  left alone, so the fill adds no look-ahead.
- **The limits** (`FILL_LIMITS`), measured like the feature tolerances, from
  availability time to `valid_from`:

  | Input | Fill limit | Feature-code tolerance (training, unchanged) | Freshness limit (unchanged) |
  |---|---|---|---|
  | `bz_gsm`, `solar_wind_speed`, `dst` | 3 h (`HOURLY_FILL_LIMIT`) | 1 h | 6 h |
  | `kp` | 4 h (`KP_TOLERANCE`) | 4 h | 6 h |
  | `f107` | 48 h (`F107_TOLERANCE`) | 48 h | 48 h |

- **Dst goes with solar wind.** The feature code treats Bz, solar wind speed
  and Dst as one hourly class, and the ticket groups them. Dst changes more
  slowly than Bz, so a 3-hour-old Dst is less stale in effect than the
  3-hour-old Bz the owner accepted.
- **Kp and F10.7 are filled at their training tolerances.** Without a Kp
  fill, an unpublished 3-hour block hides the block before it. With the
  12:00 block removed from the fixtures, `kp_now` at 15:20 is null while the
  09:00 block is 3 h 10 min old, inside the 4 h training tolerance. Using
  `KP_TOLERANCE` and `F107_TOLERANCE` means serving never uses an older Kp or
  F10.7 than training accepts.
- **Short files.** A Parquet frame that ends before the newest hour
  available at `valid_from` is padded with null rows through that hour only.
  Live frames always reach it.
- **`filled_hours`** now counts the hours the fill wrote per input. It is 0
  when the feeds are current. The key and its type are unchanged.
- **Abstention is unchanged.** `LIMITS_S`, `check_inputs` and `abstains_on`
  stay as PRO-29 set them; statuses are computed on the unfilled frame.
  PRO-53 asks the owner whether an input past its freshness limit should
  score with blank features instead.

## Alternatives rejected

- **A serving tolerance argument to `add_spaceweather_features`.** With
  `HOURLY_TOLERANCE` patched to 3 h and no fill, a frame whose newest good
  hour is 12:00 still gives null hourly features at 14:15: the 13:00 period
  is available and holds only nulls, which hides 12:00. It would also change
  the feature module, which the owner ruled out.
- **`LIMITS_S` at 3 h.** That abstains the whole surface instead of treating
  the input as missing, and changes the published `limit_s`.
- **Keeping the bridge.** It uses values 3 to 6 hours old (table above).
- **No Kp fill.** `kp_now` would go blank after every block ends until SWPC
  publishes it (the 15:20 case above), a regression against the bridge.

## Consequences

- Solar wind and Dst values 3 to 6 hours old (Kp 4 to 6 hours) are now null
  in live features, listed in `null_features`, and the surface still
  publishes.
- `filled_hours` is 0 with current feeds; `contracts/examples/live-inputs.json`
  shows that.
- Training output and model bundles are unchanged; no retrain is needed.
  `src/propagation/features/` is not touched.
- Serving uses hourly values up to 3 hours old where training's join uses at
  most 1 hour. That is a known train/serve difference.
