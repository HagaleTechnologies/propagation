# 0008: The live space-weather frame reads SWPC feeds and keeps the OMNI2 shape

## Status

Accepted.

## Context

The model's space-weather features (`propagation.features.spaceweather`) read
Kp, F10.7, solar wind Bz and speed, and Dst from an hourly frame. Training
builds that frame from NASA's OMNI2 archive (`fetch_omni2_range`). The archive
lags too far for live use: on 2026-12-22 its status page listed Kp only to
2026-12-14 and Dst only to 2026-10-31, and the research for PRO-24 found Bz
only to 2026-11-21. A live surface built from it cannot respond to a storm in
progress.

NOAA SWPC publishes all five inputs as public JSON under
`https://services.swpc.noaa.gov`:

- `/products/noaa-planetary-k-index.json`: planetary Kp in 3-hour blocks, about 7 days.
- `/json/f107_cm_flux.json`: F10.7, three readings a day, about 40 days.
- `/json/rtsw/rtsw_mag_1m.json`: real-time solar wind (RTSW) magnetic field, one-minute rows
  from several spacecraft, each row flagged `active` or not, about 24 hours.
- `/json/rtsw/rtsw_wind_1m.json`: RTSW plasma (`proton_speed`), same layout.
- `/products/kyoto-dst.json`: Kyoto's hourly Dst, about 7 days.

SWPC retired its older `/products/solar-wind/` files in 2026; they return 404.

## Decision

`propagation.data.spaceweather.fetch_swpc_live(as_of)` reads those five feeds
and returns a frame with exactly the OMNI2 frame's columns, dtypes
(`SPACEWEATHER_SCHEMA`, which `_parse_omni2` now uses too) and stamping: each
row is stamped at the start of its hour, Kp repeats for its block's three
hours and F10.7 for its day's 24 hours. The feature code needs no second rule.
All parsing is in the pure `build_live_frame`.

- **Finished periods only.** An RTSW hour or Dst hour `H` is used only once
  `H + 1h <= as_of`; a Kp block `B` only once `B + 3h <= as_of`; an F10.7
  reading at `t` only once `t <= as_of`. The grid ends at the hour before
  `as_of`'s hour. A half-filled hour can already pass the 30-minute rule (the
  running hour had 36 active minutes at 20:39 on 2026-12-22), so the two rules
  are separate.
- **F10.7.** The 20:00 UTC reading at 2800 MHz fills day D. On the grid's last
  UTC day, a missing reading carries D-1's value; nothing else is carried and a
  past day without a reading stays null.
- **Kp.** Snapped to thirds in `_decode_omni2_kp`'s own arithmetic, so a live
  0.67 equals OMNI2's decoded `7` exactly.
- **Solar wind.** Only rows with `active` exactly `true` count. Readings are
  averaged within each minute first (a re-sent minute never counts twice),
  then the minute values within the hour. An hour needs at least 30 distinct
  minutes with a value. `bz_gsm` comes from the mag file and `proton_speed`
  from the wind file.
- **Nulls.** A value is null when it is missing, a bool, a string, not finite,
  or outside the column's bounds: Kp 0 to 9 inclusive, F10.7 between 0 and
  999.9, Bz between -999.9 and 999.9, speed between 0 and 9999, Dst between
  -9999 and 9999 (exclusive). Strings are never coerced.
- **Duplicates.** Valid values sharing a Kp block, Dst hour or F10.7 day are
  averaged, whatever order the feed uses.
- **Structure.** A top level that is not a list, a row that is not an object,
  a row missing `time_tag`, its value key or (RTSW) `active`, an unparseable
  `time_tag`, or a Kp or Dst stamp off its boundary fails that feed. A failed,
  dead or empty feed leaves its column null and is named in `missing`; the
  others still fill.
- **Transport.** One client per call with a 10 s read and 5 s connect timeout,
  an 8 MiB cap on decoded bytes (the wind file is about 3 MB decoded and is
  gzipped without a `Content-Length`), a 30 s deadline per feed, no retries
  and no cache.

## Consequences

Train/serve differences remain and are accepted:

- Live Kp and Dst are provisional: Kp is SWPC's estimate, and Kyoto revises
  Dst after each hour. The OMNI2 archive later holds definitive values, which
  can differ.
- Live Kp is 3 to 6 hours old, because a block is used only once it has ended.
- Live F10.7 is the previous day's value until the 20:00 UTC reading is out
  (about 20:50 UTC).
- RTSW is measured at L1; OMNI2 shifts solar wind to the bow shock. The live
  frame applies no shift.

The newest live row is 1 to 2 hours behind `as_of`, while
`add_spaceweather_features` matches at most one hour back. So the "now"
features are null for most of each live hour unless serving bridges the gap.
Changing that tolerance would change training behaviour that
`tests/test_leakage.py` pins, so the gap is left to M4 serving and tracked as
PRO-34.

Update (PRO-23, ADR 0012): the feature code now joins each value on its
period end plus 5 minutes, with tolerances of 4 h (Kp), 1 h (hourly means)
and 48 h (F10.7), so the newest finished live rows feed the "now" features
directly. The paragraph above describes the state before that change.

Update (PRO-34, ADR 0017): when a feed is late the scorer fills the frame's
null hours with the newest value for at most 3 h (solar wind, Dst), 4 h (Kp)
or 48 h (F10.7); past that the features are null.
