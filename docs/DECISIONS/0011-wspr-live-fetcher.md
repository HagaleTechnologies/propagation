# 0011: Live WSPR spots come from wspr.live into hourly spot files (PRO-25)

## Status

Accepted.

## Context

The live scorer (`python -m propagation.serving.score`, PRO-29) reads hourly
spot files named `<source>-YYYY-MM-DDTHH.parquet`. Before PRO-25 only the PSK
Reporter collector wrote them. WSPR, the source the models were trained on,
had no live route. Training reads the WSPRnet monthly archive, and on
2026-12-24 its newest file was `wsprspots-2026-05.csv.gz`, seven months
behind.

wspr.live serves the same WSPRnet reports from a read-only ClickHouse
interface at `https://db1.wspr.live/`, a few minutes after each slot. Its
page asks for GET requests only and at most 20 requests a minute. It warns
that the data may hold duplicates and false spots. Its terms allow use only
when results are "accessable free of charge for everyone" and forbid
"commercial or profit oriented use cases".

The scorer needs 24h30m of spot history (`HISTORY_LOOKBACK`). Spots keep
arriving for several minutes after their slot. The lake writer
`write_partitioned` only appends files, so it would store an overlap twice.

This record covers `src/propagation/data/wspr_live.py`. The operator page is
docs/wspr-live.md.

## Decision

1. **Layout.** The fetcher writes flat hourly files
   `wsprnet-YYYY-MM-DDTHH.parquet` and merges into them by atomic replace.
   This is the PSK Reporter collector's layout (ADR 0010). The scorer reads
   it with no change.

2. **One fixed query template, all requested bands in one query.**

   ```
   SELECT toUnixTimestamp(time) AS ts, band, rx_sign, rx_loc, tx_sign, tx_loc, frequency, power, snr FROM wspr.rx WHERE time >= toDateTime({since}) AND time < toDateTime({until}) AND band IN ({bands}) ORDER BY time, id LIMIT {limit} FORMAT JSONCompact
   ```

   `since` and `until` are epoch seconds from timezone-aware datetimes.
   `bands` is the sorted band codes, each formatted as an integer. `limit`
   is an integer from 1 to 200,000. Nothing else enters the string. One
   query per band would cost 11 requests every run, more than 10 a minute,
   and every band comes from the same server and table anyway.

3. **Page by slot time.** If a page returns `limit` rows, its last row's
   slot is the cut. Rows before the cut are kept, and the next page starts at
   the cut. If the cut is not after the page's start, one slot holds `limit`
   rows or more, and the run stops with an error naming that slot ("holds at
   least"). The busiest real slot is far below this; a whole peak 20m hour
   held 95,459 rows.

4. **Row limit.** `DEFAULT_LIMIT` is 100,000 and `MAX_LIMIT` is 200,000.
   Research saw 199,981 rows come back complete. Nothing above 200,000 was
   tested.

5. **Rate limit.** At most 10 request starts in any 60 seconds, shared by
   first attempts and retries. `RequestBudget` keeps the recent start times
   and sleeps until the oldest leaves the window. It runs on wall time and is
   seeded from the state file's `requests`, so back-to-back cron runs share
   the limit.

6. **Backoff.** HTTP 429, any 5xx and `httpx.TransportError` are retried.
   The wait is `min(300, max(Retry-After, 30 × 2^attempt))` seconds, with
   `Retry-After` used only when it is an integer, and at most 4 attempts per
   page. Any other status is not retried and ends the run: redirects are not
   followed, so a 3xx ends it too, as do 400 and 403. The error reads
   `HTTP <status>: <first line of body>` (body read capped at 2,000 bytes,
   message at 300 characters). A size-cap or deadline error and a column
   mismatch also end the run. One query covers all bands, so an error stops
   the run rather than one band. The next cron run retries.

7. **Window and stored end.** `until` is `now` floored to the even minute.
   Each band starts at its stored end minus 10 minutes, or at the lookback
   anchor minus the maximum lookback when it has no stored end, and never
   earlier than that. The anchor is `now` floored to the quarter hour, or
   `until` when that is earlier: the scorer's history starts
   `HISTORY_LOOKBACK` before its quarter-hour `valid_from`, so a lookback
   measured from `until` would miss up to 14 minutes of it. The run starts
   at the earliest band start. After each page is merged, every requested
   band's stored end moves to the page's end if that is later; it never
   moves back. A 24-hour backfill that fails at page 40 resumes there, not
   at page 1. The default lookback is 24h30m, equal to the scorer's
   `HISTORY_LOOKBACK`, and a test pins the equality. An empty window sends
   no request and exits 0. The stored end is the window end, not the
   newest spot time: slot stamps lag the clock, and a quiet band would fall
   behind.

8. **Row mapping identical to the archive.** `parse_wspr_live_row` returns
   the same dict, keys and values, as `parse_wsprnet_row` gives for the same
   spot: epoch `ts`, band from `WSPR_BAND_CODE_TO_BAND`, integer `freq_hz`,
   upper-cased callsigns and grids, null lat/lon, `source` `wsprnet` and
   `mode` `WSPR`. It returns `None` for a malformed row or an unknown band.
   `code` is never selected or filtered, so every WSPR-family submode is
   kept, as in the archive route. wspr.live's own lat/lon columns are never
   copied. `wsprnet.py` is not changed. Integer fields accept an `int` or a
   numeric string and reject `bool`, `float` and anything else.

9. **Counts.** `n_lines_read` is the number of data rows. `n_parsed` counts
   well-formed rows, including those with an unknown band code.
   `rejection_counts` adds `unsupported_band`. So `n_parsed` equals the sum
   of the rejection counts plus the rows that passed hygiene. `n_qualifying`
   is the row count after dedup. The result type is the existing
   `ExtractResult`.

10. **Output cast to `SPOT_SCHEMA`.** After `normalize_spot_columns` and
    `dedup_spots`, frames and files are cast to `SPOT_SCHEMA`. The scorer
    casts every file to the same schema anyway. The archive route keeps its
    own types.

11. **Bounded memory.** Each page is parsed, checked, deduped and merged
    into its hour files before the next request, so nothing accumulates
    across pages. A 95,459-row page peaked at 223 MiB.

12. **Response handling.** Requests use `client.stream("GET", …)` with the
    query as the only parameter, the fixed User-Agent and
    `follow_redirects=False`. The body is read with a 32 MiB cap and a 60 s
    deadline (a 100,000-row page is about 7.7 MB). The default client uses a
    60 s timeout and a 10 s connect timeout. The format is `JSONCompact`, and
    the `meta` column names must equal the nine selected columns.

13. **Errors while writing.** An `OSError` or polars error while merging or
    writing state stops the run like a fetch error. The atomic replace keeps
    the old file, and the stored end stays at the last good page. A bad state
    file raises `WsprLiveError` before any request. The command catches it,
    and any `OSError` on the directory, and exits 1 with a `failed:` line.

14. **Command.** `python -m propagation.data.wspr_live` is a one-shot
    command for cron; without it nothing feeds the scorer's directory. Like
    the scorer, it reuses `_Parser`, `_now_arg` and `EX_USAGE` (64) from
    `propagation.contract.cli`. A non-blocking `fcntl.flock` on `.wspr_live.lock` keeps two runs from
    merging the same hour at once. A busy lock exits 75. `fcntl` makes the
    command POSIX-only, which matches the Mac and Linux targets.

15. **User-Agent.** The literal `propagation-wspr-live/1`, with no name,
    email or URL. A literal is stable and easy to pin in a test.

16. **Fixtures: real data, scrubbed, built by a committed script.**
    `scripts/make_wspr_live_fixtures.py` captures fixed past windows from
    wspr.live, plus real archive lines by HTTP range request, so a re-run
    gives the same rows. CI never touches the network.

17. **Scrub rule.** Each callsign is split into alphanumeric runs and
    separators. Every run of 3 or more characters is replaced by a made-up
    run of the same length and letter/digit pattern, starting with `Q` for a
    letter or `0` for a digit (no ITU call sign series starts with either).
    The rest comes from `random.Random(25)`. Pass 1 maps the runs that
    contain a digit, over every callsign captured. Pass 2 maps the runs with
    no digit, over the callsigns of the rows written: real calls can have no
    digit (two coast stations in the capture had none), and neither do
    receiver names or suffixes like `/SWL`. Shorter runs and separators are
    kept, so `/MM`, `/P`, `-1` and `DL/` survive. Each pass's map is shared
    by all fields and files, never maps two runs to one, and never outputs a
    run found in its input. Pattern and length decide every hygiene verdict,
    so no verdict changes.

## Evidence

**The archive and live routes agree on real data.** On 2026-12-24 a range
request for the first 1.5 MB of the 2026-05 archive gave 83,289 complete
lines (slots 2026-05-01 00:00 to 00:24 UTC). Their frequencies came in mixed
formats (`10.140147`, `14.0971`) and their `code` values were 1 (79,246),
3 (3,981), 2 (60) and -1 (2). One wspr.live request for the same 26 minutes
returned 132,136 rows. Matching by spot id and comparing `parse_wsprnet_row`
with the live mapping gave:

```
archive lines 83289, matched by id 83289, not in wspr.live 0
identical parse dicts 83289 (of which both-unsupported-band 1153), differing 0
differing fields: {}
```

**Overlap, rate limit and backoff against a test server.** A prototype of
this design ran the ticket's scenarios 3 and 4 in virtual time (2.1 s wall
time). The scenario-3 server made each spot visible 2 to 9 minutes after its
slot. The prototype sent the User-Agent `propagation-wspr-live/0.1`; the
code sends `/1`.

```
S3 run1 window 2026-12-22T13:20:00Z..2026-12-22T14:20:00Z requests 1
S3 run2 window 2026-12-22T14:10:00Z..2026-12-22T14:34:00Z requests 1 query since values ['2026-12-22T14:10:00Z']
S3 files ['wsprnet-2026-12-22T13.parquet', 'wsprnet-2026-12-22T14.parquet'] rows on disk 1164, max rows per dedup key 1, equals single-pass extraction of all visible rows: True (expected 1164)
S3 file schema == SPOT_SCHEMA: True
S3 rows before 14:20 visible at 14:20: 908; visible at 14:35: 990 (the overlap recovers 82)
S3 state until values: ['2026-12-22T14:34:00Z'], requests kept 1
S4 requests 59 over 420 s virtual; max in any 60 s window: 10; methods {'GET'}; UA {'propagation-wspr-live/0.1'}
S4 gap after 429 (Retry-After 90): 90.0 s; after 503: 30.0 s; after 502: 60.0 s; min other gap 0.0 s
S4 retries 3, backoff 180.0 s, error None
S4 complete: on disk 15840 == expected 15840: True; files 25
S4b give-up: requests 5, gaps [0, 30, 60, 120], error 'WsprLiveError: gave up after 4 attempts: HTTP 503', watermark {'2026-12-21T15:01:00Z'} (window since 2026-12-21T14:34:00Z)
S4c HTTP 400: requests 1, error 'WsprLiveError: HTTP 400: busy'
INC window 2026-12-22T14:20:00Z..2026-12-22T14:34:00Z requests 1; limiter seeded with 10 requests in the last 30 s made the first request wait 30 s
```

The command exits in the same harness were 64 for a bad band, 75 when busy,
1 when every request answered 503, and 0 otherwise.

## Consequences

- The scorer reads `wsprnet-…` files beside `pskreporter-…` files with no
  change. Its cross-source dedup ranks `wsprnet` first, so a wspr.live row
  wins over a PSK Reporter report of the same WSPR transmission.
- A live input now comes from a third-party service whose terms forbid
  commercial use. Merging the code is safe, because it fetches public data
  only when someone runs it. No published surface may depend on wspr.live
  data until a person confirms the terms fit. There is no gate in code;
  docs/wspr-live.md and the README say so.
- Spots that arrive more than 10 minutes after their slot are missed. PRO-25
  research measured 0.04% of spots in that tail. A late spot with a higher
  S/N replaces the stored row of its 15-minute window at the next merge.
- An error stops every band for that run. The next run resumes from the
  stored end.
- A first run with the default lookback takes about 6 minutes of rate-limit
  time. Cron runs that start meanwhile exit 75.
- Each merge rereads and rewrites the whole hourly file. Two merges of a
  51,220-row result took 0.09 s.
- The command is POSIX-only.
- Not verified: what wspr.live answers when its own limiter fires (429 and
  every 5xx are treated alike), responses above 200,000 rows (never
  requested), a real 24h30m first run (estimated, not made), and Windows.
