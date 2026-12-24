# Live WSPR spots (`data/wspr_live.py`)

`python -m propagation.data.wspr_live` fetches recent WSPR spots from
wspr.live and stores them as hourly spot files for the live scorer (PRO-25).
The models were trained on the WSPRnet monthly archive, but that archive lags
months behind. wspr.live serves the same WSPRnet reports within minutes. This
page is for whoever runs the command.

Read [Terms of use](#terms-of-use) before you rely on the output. No
published surface may depend on wspr.live data until a person confirms the
terms fit.

The command fetches once and exits. A scheduler is not built; cron is the
example below. The archive route (`extract-wsprnet`) stays the training
source.

## The command

```console
$ python -m propagation.data.wspr_live --out-dir DIR [--bands LIST] \
    [--max-lookback-hours H] [--now TIME]
```

- `--out-dir`: the spot directory. Pass the same directory to the scorer as
  `--spots-dir` (docs/serving.md). It is created if missing.
- `--bands`: comma-separated band names, default all 11
  (`160m,80m,60m,40m,30m,20m,17m,15m,12m,10m,6m`). These are the bands of
  the archive's band table. An unknown name is a usage error.
- `--max-lookback-hours`: default `24.5`, above 0 and at most 168. A band
  with no stored end starts this far before the lookback anchor (see "The
  window"). A band whose stored end is older also starts there.
- `--now`: RFC 3339 with an offset, or `now`; the default is the system
  clock. Same parser as `python -m propagation.serving.score --now`.

### The window

Each run fetches one window, from `since` to `until`:

- `until` is `now` floored to the even minute. WSPR slots are 2 minutes long
  and start on even minutes.
- The lookback anchor is `now` floored to the quarter hour, or `until` when
  that is earlier. The quarter hour is the scorer's issue time
  (`valid_from`), and the scorer reads history from `HISTORY_LOOKBACK`
  before it.
- Each requested band starts at its stored end minus 10 minutes. A band with
  no stored end starts at the anchor minus the maximum lookback. No band
  starts earlier than that.
- `since` is the earliest of these starts.

So each run starts 10 minutes before the previous run's end. The default
lookback, 24h30m, equals the history the scorer reads (`HISTORY_LOOKBACK`).
A first run at 14:14 starts at 13:30 the day before, which is where a
scorer run at 14:00 to 14:14 starts reading.

One query covers all requested bands and asks for at most 100,000 rows. A
page that comes back full (100,000 rows) is cut at its last slot, and the
next page starts at that slot. If one slot alone holds 100,000 rows, the run
stops with an error containing `holds at least`. The busiest real data seen
is far below that: a whole peak 20m hour held 95,459 rows.

If the window is empty, the run sends no request and exits 0. That happens,
for example, with a `--now` 10 minutes or more before every stored end.

### Exit codes

| Exit | Meaning |
|---|---|
| 0 | fetched: the whole window is stored |
| 1 | stopped early or failed (`failed:` line on standard error). Pages fetched before the failure stay written, and the stored end moves to the end of them |
| 64 | command-line usage error |
| 75 | busy: another run holds `.wspr_live.lock`; nothing was done |

Exit 1 also covers a state file that cannot be used (not valid JSON, a
version other than 1, or a bad entry) and a directory that cannot be
created. Both fail before any request.

### Output

A real incremental run against `db1.wspr.live` (2026-12-24T11:02:24Z):

```console
$ python -m propagation.data.wspr_live --out-dir spots --max-lookback-hours 1
fetched: spots
  window    2026-12-24T10:48:00Z to 2026-12-24T11:02:00Z, complete to 2026-12-24T11:02:00Z
  requests  1 (0 retried, 0 s backoff; at most 10 in any 60 s)
  rows      45,364 read, 0 malformed, 35,489 passed hygiene
  rejected  invalid_callsign 8,667, distance_too_short 1,173, self_spot 35
  stored    2 hourly files, 110,476 -> 116,993 rows (+6,517)
```

- `window`: the window asked for, and how far it is stored without a gap.
- `requests`: requests sent, retries among them, and seconds spent in
  backoff.
- `rows`: response rows read, rows that could not be parsed, and rows that
  passed hygiene (before dedup).
- `rejected`: every rejection reason with its count, largest first, or
  `none`. Band codes outside the archive's table count as
  `unsupported_band`.
- `stored`: the hourly files this run touched, and their total rows before
  and after the merge. Overlap rows that were already stored add nothing.

A run that stops early. Here a test server answered 503 to every request;
the `failed:` line goes to standard error:

```console
$ python -m propagation.data.wspr_live --out-dir spots --now 2026-12-22T14:35:00Z
stopped: spots
  window    2026-12-21T14:04:00Z to 2026-12-22T14:34:00Z, complete to 2026-12-21T14:04:00Z
  requests  4 (3 retried, 210 s backoff; at most 10 in any 60 s)
  rows      0 read, 0 malformed, 0 passed hygiene
  rejected  none
  stored    0 hourly files, 0 -> 0 rows (+0)
failed: WsprLiveError: gave up after 4 attempts: HTTP 503
```

Another run already holds the directory:

```console
$ python -m propagation.data.wspr_live --out-dir spots
busy: another fetch holds spots/.wspr_live.lock
```

## Files in the spot directory

- `wsprnet-YYYY-MM-DDTHH.parquet`: one file per UTC hour of the spot time.
  Columns, order and types are exactly `SPOT_SCHEMA`. Every row has `source`
  `wsprnet` and `mode` `WSPR`, has passed hygiene, and is deduped within the
  file. A file is rewritten by atomic replace whenever a page touches its
  hour, so a reader sees the old file or the new one. The name matches the
  scorer's `<source>-YYYY-MM-DDTHH.parquet` pattern, as `pskreporter-…`
  does.
- `.wspr_live_state.json`: written by atomic replace after every page.
  `until` holds, per band, the end of the window stored without a gap.
  `requests` holds the start times (Unix seconds) of the last 10 requests at
  most, so the next run's rate limit counts them. `version` is 1.
- `.wspr_live.lock`: an empty file, held with `fcntl.flock` while a run
  works. It keeps two runs from merging the same hour at once.

Temporary files start with `.` and end with `.tmp`
(`.wsprnet-YYYY-MM-DDTHH.<8 hex>.tmp`). Neither they, the state file nor the
lock match the scorer's pattern.

When the scorer reads PSK Reporter and wspr.live files from the same
directory, it dedups across them. A `wsprnet` row wins over a PSK Reporter
report of the same WSPR transmission.

Keep the spot directory out of git. Raw rows are never redistributed.

## Requests, rate limit and backoff

- Every request is a GET to `https://db1.wspr.live/` whose only query
  parameter is `query`. Redirects are not followed.
- The SQL comes from one fixed template. Only integers fill it: two epoch
  seconds, the band codes and the row limit. Callsigns and free text never
  enter a query.

  ```
  SELECT toUnixTimestamp(time) AS ts, band, rx_sign, rx_loc, tx_sign, tx_loc, frequency, power, snr FROM wspr.rx WHERE time >= toDateTime({since}) AND time < toDateTime({until}) AND band IN ({bands}) ORDER BY time, id LIMIT {limit} FORMAT JSONCompact
  ```

- The `code` column is neither selected nor filtered. Every WSPR-family
  submode (WSPR-2, WSPR-15, FST4W) is kept, as the archive route keeps them.
- The User-Agent is the generic `propagation-wspr-live/1`. It carries no
  name, email or URL.
- At most 10 requests in any 60 seconds, counting retries. wspr.live asks for
  at most 20 a minute. The state file carries the last request times, so
  back-to-back runs share the limit.
- HTTP 429, any 5xx and transport errors (timeouts, connection errors) are
  retried. Before retry number `attempt + 1` the run waits
  min(300, max(Retry-After, 30×2^attempt)) s: 30, 60 and then 120 s, unless
  an integer `Retry-After` asks for more. After 4 attempts on one page the
  run stops with `gave up after 4 attempts`.
- Other statuses are not retried. A 3xx, 400, 403 or any other status stops
  the run at once, reported as `HTTP <status>: <first line of the body>`.
- A response larger than 32 MiB, or slower than 60 s, stops the run. So does
  a response whose columns differ from the expected nine.
- One query covers all bands, so an error stops the whole run, not one band.
  The next cron run retries.

What wspr.live answers when its own limiter fires has not been observed.
Research sent 30 requests in 12 s and every one returned 200. The backoff
treats 429 and every 5xx alike.

## The 10-minute overlap and late spots

Spots reach wspr.live a few minutes after their slot. Measured on 2026-12-24
over all 11 bands (PRO-25 research): about half of a slot was present 2m45s
after it started, about 98% after 5 minutes (98.02% at 4m46s), and 99.97%
at 6m46s. In a sample of 115,122 spots, 0.04% arrived more than 10 minutes
late, the latest after 38 minutes.

Each run re-reads the last 10 minutes of the previous window, so it picks up
spots that were not there yet. A spot seen in both runs is stored once,
because each hourly file is deduped on `(dx_call, de_call, band, mode,
15-minute window)`. Spots later than the overlap are missed. A late spot
with a higher S/N than the stored row in its 15-minute window replaces that
row at the next merge.

In a real run the newest stored spot was 4 minutes old. The scorer's spot
limit is 30 minutes.

## First run and cron

A first run with the default lookback fetches 24h30m on 11 bands, about
6 million rows. That is about 60 pages, so about 6 minutes of rate-limit
time, plus about 2 s per page to download and parse. This is an estimate;
a full first run was not made. Later runs need 1 or 2 requests.

For a light start, pass `--max-lookback-hours 1`. Until 24h30m of spots are
stored, the scorer's history features differ from evaluation
(docs/serving.md, "What it reads").

From cron, every 5 minutes:

```
*/5 * * * * cd /srv/propagation && uv run python -m propagation.data.wspr_live --out-dir spots >> wspr-live.log 2>&1
```

Cron runs that start while another run holds the lock exit 75 and do
nothing. That is expected during the first run. The next free run picks up
from the stored end.

## Data caveats

- The site warns that the data is "raw as reported by wsprnet.org: So there
  might be duplicates, false spots and other errors". Hygiene and dedup
  remove some of these, not all.
- About 18% of 20m rows fail `invalid_callsign`. That is normal. In one real
  hour (20m, 2026-12-22 14:00 UTC) 17,056 of 95,459 rows failed it. The
  archive route rejects the same rows by the same rule.
- Each row is mapped exactly as `parse_wsprnet_row` maps an archive line. A
  check of 83,289 real archive lines against wspr.live matched every line by
  spot id, with identical results (docs/DECISIONS/0011-wspr-live-fetcher.md).
- The WSPRnet archive lags months. On 2026-12-24 its newest file was
  `wsprspots-2026-05.csv.gz`.
- The command is POSIX-only, because it locks with `fcntl`.

## Terms of use

The wspr.live page (https://wspr.live/, read on 2026-12-24) allows use "for
your own reasearch and projects, as long as the results are
accessable free of charge for everyone" (spelling as on the site). It also
says: "You are not allowed to use this service for any
commercial or profit oriented use cases". It gives no guarantee of
correctness, availability or stability.

This repository is public, but the cqdx adapter that consumes surfaces is
closed. Whether a surface built from wspr.live data fits both conditions is
a decision for a person. Running the fetcher is safe: it fetches public data
only when someone runs it. No published surface may depend on wspr.live data
until a person confirms the terms fit. The command has no gate for this in
code.
