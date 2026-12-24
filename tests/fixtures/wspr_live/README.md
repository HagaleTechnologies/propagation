# Recorded wspr.live responses and WSPRnet archive lines (PRO-25)

Captured at 2026-12-24T12:17Z by `uv run python scripts/make_wspr_live_fixtures.py`
from `https://db1.wspr.live/` (GET, User-Agent `propagation-wspr-live/1`) and
`http://www.wsprnet.org/archive/wsprspots-2026-05.csv.gz` (one range request).
CI never fetches these URLs. Callsigns and spot ids are replaced; grids, times,
frequencies, power and S/N are as served. The site warns that its data may
hold duplicates and false spots; these files keep them as served.

## Requests

- **A** (`build_query(["20m"], 2026-12-22T14:00Z, 2026-12-22T15:00Z, 100_000)`):

  `SELECT toUnixTimestamp(time) AS ts, band, rx_sign, rx_loc, tx_sign, tx_loc, frequency, power, snr FROM wspr.rx WHERE time >= toDateTime(1797948000) AND time < toDateTime(1797951600) AND band IN (14) ORDER BY time, id LIMIT 100000 FORMAT JSONCompact`

  95,459 rows.
- **B** (band codes outside the archive table, same hour):

  `SELECT toUnixTimestamp(time) AS ts, band, rx_sign, rx_loc, tx_sign, tx_loc, frequency, power, snr FROM wspr.rx WHERE time >= toDateTime(1797948000) AND time < toDateTime(1797951600) AND band IN (-1, 0, 13, 40, 144, 432, 1296, 2301) ORDER BY time, id LIMIT 2000 FORMAT JSONCompact`

  2,000 rows; the first 2 per band code in response order were kept: 13 rows
  (`13` 2, `0` 2, `432` 2, `144` 2, `40` 2, `-1` 2, `1296` 1; no `2301` row).
- **C**: `GET http://www.wsprnet.org/archive/wsprspots-2026-05.csv.gz` with
  `Range: bytes=0-1499999`, answered `206`. Decompressed with
  `zlib.decompressobj(wbits=31)`; the cut last line dropped: 83,289 complete lines.
- **D** (the same spots from wspr.live, matched by spot id):

  `SELECT id, toUnixTimestamp(time) AS ts, band, rx_sign, rx_loc, tx_sign, tx_loc, frequency, power, snr FROM wspr.rx WHERE time >= toDateTime(1777593600) AND time < toDateTime(1777595160) AND band IN (1, 3, 5, 7, 10, 14, 18, 21, 24, 28, 50) ORDER BY time, id LIMIT 200000 FORMAT JSONCompact`

  130,309 rows; all 1,000 picked archive spots matched.

## Files

| File | Content |
|---|---|
| `20m-2026-12-22T14.json.gz` | A's envelope; `data` is every 32nd row of A (2,984) plus B's 13 picks, stably sorted by `ts`; `rows` and `rows_before_limit_at_least` set to 2,997 |
| `agree-archive.csv.gz` | 1,000 archive lines from C: the first 90 in file order per supported band code (6m has 65), then the next 20m lines in file order. Column 0 renumbered 1 to 1,000; columns 2 and 6 scrubbed; every other byte kept |
| `agree-response.json.gz` | D's rows for the same 1,000 spots, sorted by `(ts, id)`, without `id`; `meta` is `COLUMNS` with D's types; `rows` 1,000 |

All three are compact JSON or CSV, gzipped with `mtime=0`. A second run of the
builder at 2026-12-24T12:23Z gave identical rows in all three files; only the
server's `statistics` block (query timing) in the hour file differed.

## Scrub rule

Each callsign is split into alphanumeric runs and separators. Every run of 3
or more characters that contains a digit (case-insensitive) becomes a made-up
upper-case run of the same length and letter/digit pattern. Its first
character is `Q` for a letter or `0` for a digit (ITU allocates no call sign
series starting with either); the others come from `random.Random(25)`. Every
other run and separator is kept, so `/MM`, `/P`, `-1` and `DL/` survive. One
map covers every field and file, is injective, and never outputs a run that
occurs in the input (1,766 runs mapped). The builder checked that every row's
`is_qualifying_spot` verdict is the same before and after scrubbing and that
no real run remains.

## Counts the tests assert

- `20m-2026-12-22T14.json.gz` through `extract_wspr_live_response`:
  `n_lines_read` 2,997, `n_parsed` 2,997, `n_qualifying` 2,369,
  `rejection_counts` `{"invalid_callsign": 508, "distance_too_short": 43,
  "unsupported_band": 13, "self_spot": 1}`. Slots from 2026-12-22T14:00Z to 14:58Z.
- Agreement pair: 1,000 identical row dicts; 625 spots after hygiene and dedup
  on both routes; rejections `{"invalid_callsign": 265, "distance_too_short": 46,
  "self_spot": 1}` on both. Archive `code` mix: `1` 924, `3` 76.
