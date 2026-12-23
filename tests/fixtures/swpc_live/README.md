# Recorded SWPC live feeds (PRO-24)

Fetched from `https://services.swpc.noaa.gov` at 2026-12-23T02:02Z with
`curl --compressed`, then trimmed. Tests replay them at
`as_of = 2026-12-22T14:20Z`. CI never fetches these URLs. SWPC data is a
US Government work in the public domain.

| File | Source path | Trimming |
|---|---|---|
| `noaa-planetary-k-index.json` | `/products/noaa-planetary-k-index.json` | none: every row and key as served (oldest first) |
| `f107_cm_flux.json` | `/json/f107_cm_flux.json` | every row (newest first); keys kept: `time_tag`, `frequency`, `flux`, `reporting_schedule` |
| `rtsw_mag_1m.json` | `/json/rtsw/rtsw_mag_1m.json` | rows with `time_tag` in [2026-12-22T12:00, 2026-12-22T14:20), all three sources (newest first); keys kept: `time_tag`, `active`, `source`, `bz_gsm` |
| `rtsw_wind_1m.json` | `/json/rtsw/rtsw_wind_1m.json` | same window and order; keys kept: `time_tag`, `active`, `source`, `proton_speed` |
| `kyoto-dst.json` | `/products/kyoto-dst.json` | none: every row and key as served (oldest first) |

Each file holds one JSON object per line. Row order is the order SWPC served.

The Kp, F10.7 and Dst files hold rows stamped after 14:20 because they were
captured later. A builder replaying them at 14:20 must drop those rows.

In the RTSW files only `SOLAR1` is `active: true`; `ACE` and `IMAP` rows are
`active: false`. Values are SWPC's provisional live values at capture time.
