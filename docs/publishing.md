# Publishing surfaces (`serving/cycle.py`)

`python -m propagation.serving.cycle` scores one surface, validates it and
publishes it to a directory (PRO-30). An outside scheduler runs it every 15
minutes. Consumers read one stable file, `latest.json.gz`, and it only ever
holds a surface that passed the validator. Scoring itself is described in
docs/serving.md, and what a consumer needs to read a surface is in
docs/SPEC-contract-notes.md. This page is for whoever runs the command.

## The command

```console
$ python -m propagation.serving.cycle --bundle DIR --spots-dir DIR \
    --space-weather PATH|live --out-dir DIR [--keep-days N] [--replay --now TIME]
```

- `--bundle`, `--spots-dir`, `--space-weather`: exactly as for
  `python -m propagation.serving.score` (docs/serving.md "The command"). The
  cycle calls the same scoring code.
- `--out-dir`: the publish directory. The command creates it if it is
  missing.
- `--keep-days`: whole days of timestamped surfaces to keep, from 1 to 36500
  (about a century). The default is 7. A value outside that range is a usage
  error, refused before the command touches the output directory.
- `--replay`: score for a past time and write only under `replay/`. It needs
  `--now` and a Parquet `--space-weather` (see Replays).
- `--now`: RFC 3339 with an offset. It is accepted only with `--replay`. A
  live cycle always uses the system clock.

Each run takes the lock, scores, validates the exact bytes it is about to
write, publishes, prunes old files and writes `status.json`. Then it exits.
There is no loop.

A good cycle, run at 12:07 UTC on 2026-01-20 into an empty directory:

```console
$ python -m propagation.serving.cycle --bundle bundle --spots-dir spots \
    --space-weather omni.parquet --out-dir pub
published: surface-20260120T120000Z.json.gz -> latest.json.gz
  model gbt version 2026.01.19, trained through 2026-01-18
  valid 2026-01-20T12:00:00Z to 2026-01-20T12:30:00Z, generated 2026-01-20T12:07:00Z
  72 cells x 2 horizons (horizons_s 0, 10800)
  input            status   newest                      age     limit
  spots            ok       2026-01-20T12:06:58Z    0:00:02   0:30:00  26 files, 15,187 rows
  kp               ok       2026-01-20T12:00:00Z    0:07:00   6:00:00
  f107             ok       2026-01-20T12:00:00Z    0:07:00  48:00:00
  bz_gsm           ok       2026-01-20T12:00:00Z    0:07:00   6:00:00
  solar_wind_speed ok       2026-01-20T12:00:00Z    0:07:00   6:00:00
  dst              ok       2026-01-20T12:00:00Z    0:07:00   6:00:00
```

The first line names what happened: `published:`, `kept:`, `unchanged:`,
`replayed:` or `busy:` on standard output, or `failed:` on standard error.
The lines after it are the scorer's own summary. When retention deletes
files, one more line follows: `  pruned N files`.

Exit codes:

| Exit | Meaning |
|---|---|
| 0 | published, unchanged, kept (older than latest) or replayed |
| 2 | the same, but the surface abstained (every `p_open_pct` null) |
| 1 | failed: invalid, stale, slot taken, input error or write error (`failed:` line on standard error) |
| 64 | command-line usage error |
| 75 | busy: another cycle holds `.publish.lock`; nothing was read or written |

0, 1, 2 and 64 mean what they mean for `python -m propagation.serving.score`.
75 is the busy code the live WSPR fetcher (PRO-25) uses too.

These are usage errors (exit 64):

- `--now` without `--replay`;
- `--replay` without `--now`;
- `--replay` with `--space-weather live`;
- `--keep-days` below 1, above 36500 or not a whole number;
- a missing required flag.

The lock uses `fcntl`, which is POSIX-only. Windows is not supported.

## Files

After a good cycle the output directory holds:

```console
$ ls -l pub
-rw-r--r-- 647 latest.json.gz
-rw-r--r-- 1144 status.json
-rw-r--r-- 647 surface-20260120T120000Z.json.gz
```

- `surface-YYYYMMDDTHHMMSSZ.json.gz`: one permanent copy per 15-minute slot,
  named by the surface's `valid_from`. It is never changed once written. A
  consumer can build the name of any slot's file from its time.
- `latest.json.gz`: the stable name. It is always a byte copy of one
  `surface-*.json.gz` file. It always passed the validator when it was
  written, and its `valid_from` never moves back.
- `status.json`: what the last live attempt did. Plain JSON, rewritten on
  every live attempt (see status.json).
- `replay/surface-YYYYMMDDTHHMMSSZ.json.gz`: replayed surfaces. The live
  pointer, `status.json` and retention never touch `replay/`.
- `.publish.lock`: an empty file. A running cycle holds it with `flock`. It
  stays after the run. Do not delete it.
- `.<name>.<8 chars>.tmp`: a write in progress. A crash can leave one
  behind. The next cycle deletes its own leftovers, at the top level and in
  `replay/`, while it holds the lock.

Neither dotfile should be served.

Every write goes to a temporary file in the same directory, which is synced
and then renamed over the final name. The directory is synced after the
rename. A reader sees the old file or the new one, never half a file. The
permanent copy is written before the pointer, so the pointer never names a
slot whose copy is missing. Files get the mode the umask allows (`0644`
under umask `022`).

Each gzip member has mtime 0, no file name, XFL 2 and OS byte 255, so the
first 10 bytes are always `1f8b08000000000002ff`. The JSON inside is compact
with sorted keys. The same surface always gives the same bytes.

## status.json

`status.json` has the schema id `propagation.publish-status.v1`. It is
pretty-printed JSON (indent 2, sorted keys, trailing newline). After the good
cycle above it reads, exactly:

```json
{
  "last_attempt": {
    "abstained": false,
    "at": "2026-01-20T12:07:00Z",
    "exit_code": 0,
    "inputs": {
      "bz_gsm": {
        "age_s": 420,
        "limit_s": 21600,
        "status": "ok"
      },
      "dst": {
        "age_s": 420,
        "limit_s": 21600,
        "status": "ok"
      },
      "f107": {
        "age_s": 420,
        "limit_s": 172800,
        "status": "ok"
      },
      "kp": {
        "age_s": 420,
        "limit_s": 21600,
        "status": "ok"
      },
      "solar_wind_speed": {
        "age_s": 420,
        "limit_s": 21600,
        "status": "ok"
      },
      "spots": {
        "age_s": 2,
        "limit_s": 1800,
        "status": "ok"
      }
    },
    "problem_kinds": [],
    "reason": "published",
    "surface_generated_at": "2026-01-20T12:07:00Z",
    "surface_valid_from": "2026-01-20T12:00:00Z"
  },
  "last_success": {
    "abstained": false,
    "at": "2026-01-20T12:07:00Z",
    "file": "surface-20260120T120000Z.json.gz",
    "surface_generated_at": "2026-01-20T12:07:00Z",
    "surface_valid_from": "2026-01-20T12:00:00Z"
  },
  "schema": "propagation.publish-status.v1"
}
```

Top-level keys:

- `schema`: always `propagation.publish-status.v1`.
- `last_attempt`: the most recent live attempt.
- `last_success`: the most recent attempt that moved the pointer, or `null`
  until the first one.

Keys of `last_attempt`:

- `at`: the publisher's clock when it decided, after scoring.
- `reason`: one of `published`, `unchanged`, `older_than_latest`,
  `invalid`, `stale`, `slot_taken`, `input_error` or `write_error` (see
  Failure modes). `replayed` appears only in printed output, because replays
  never write this file.
- `exit_code`: the command's exit code for that attempt.
- `abstained`: `true` when the surface abstained: its `inputs.abstained` is
  `true`, or it has cells and every `p_open_pct` is null.
- `surface_valid_from`, `surface_generated_at`: the surface's own times, or
  `null` when no surface was built.
- `problem_kinds`: the validator's problem kinds, sorted and unique. It is
  empty unless the reason is `invalid` or `stale`.
- `inputs`: one object per input (`spots`, `kp`, `f107`, `bz_gsm`,
  `solar_wind_speed`, `dst`) with `age_s`, `limit_s` and `status`, copied
  from the surface's `inputs` block. It is `null` when no surface was built.

Keys of `last_success`: `at`, `surface_valid_from`, `surface_generated_at`,
`file` (the `surface-*.json.gz` name the pointer now copies) and
`abstained`. It changes only when the reason is `published`.

Every string in the file is a time, a reason, a problem kind, an input
status, a `surface-*.json.gz` name or the schema id. No message text, path,
host name or feed error string ever appears. The details go to the `failed:`
lines in the log.

A live attempt always rewrites the file, except a busy run (exit 75), a
run whose output directory cannot be created, and a run that crashes with a
traceback (a bug in scoring). So also watch the age of `last_attempt.at`: if
it is older than one cycle, cycles are not finishing. Replays never write it. A
missing or unreadable `status.json`, or one with another schema id, counts as
absent, so `last_success` is `null` until the next publish.

To check what consumers see, read `latest.json.gz` and compare its
`valid_until` with the clock. `status.json` explains why it is what it is.

## Timing

The slot is fixed when scoring starts: `valid_from` is the clock floored to
the quarter hour and `valid_until` is 30 minutes later (docs/serving.md "The
command").

- Run at minutes 2, 17, 32 and 47. At minute 0, clock jitter can put `now`
  in the previous slot. Two minutes also lets the PSK Reporter collector's
  120 s flush land.
- Scoring takes 106.6 to 206.0 s for 20,000 cells (docs/serving.md
  "Benchmark"). A slow SWPC can add up to 150 s (five feeds at 30 s each).
  Publishing takes about 1.9 s at 20,000 cells.
- So a surface lands about 4 to 6 minutes into its slot and stays valid for
  about 24 more minutes.
- A cycle must finish within 15 minutes. Otherwise the next start finds the
  lock, exits 75, and that slot is lost.
- One missed cycle leaves consumers with no valid surface for about 2
  minutes plus one cycle time, about 4 to 6 minutes. Two misses in a row
  leave about 20 minutes.

The cron line, every 15 minutes, two minutes into each slot:

```
2,17,32,47 * * * * cd /srv/propagation && OMP_NUM_THREADS=2 uv run python -m propagation.serving.cycle --bundle bundle/current --spots-dir spots --space-weather live --out-dir public >> cycle.log 2>&1
```

Set `OMP_NUM_THREADS` to the host's CPU quota (docs/serving.md "Running
it"). The log gets both the result lines and the `failed:` lines. Cron
ignores exit codes, so watch `status.json` or the log. With launchd, use
the same minutes in `StartCalendarInterval`, one entry per minute.

## Limits

The validator's limits apply to every surface before it is written. A
surface over a limit is `invalid` and is not published.

| Limit | Value |
|---|---|
| Cells | at most 100,000 (`MAX_CELLS`) |
| Compressed size | under 10,000,000 bytes (`MAX_COMPRESSED_BYTES`) |
| Expanded JSON size | under 25,000,000 bytes (`MAX_EXPANDED_BYTES`) |

Retention keeps 7 days of timestamped surfaces by default (`--keep-days`,
1 to 36500). That is 96 files a day, so 672 files plus the current one.
Disk use for those files:

- about 196 MB at 20,000 cells with SNR (291 kB each, docs/SPEC-contract-notes.md
  "Validation and limits");
- about 123 MB at 20,000 cells without SNR (about 183 kB each, measured);
- about 927 MB at 100,000 cells (1.38 MB each).

Retention runs after a live outcome of `published`, `unchanged` or
`older_than_latest`, never after a failure and never in replay mode. It
deletes top-level files whose names match `surface-YYYYMMDDTHHMMSSZ.json.gz`
and whose time is more than `--keep-days` days before the earlier of the
pointer's `valid_from` and the clock. It deletes nothing else. A delete that
fails is skipped, and the next run tries again. Retention runs after the
pointer moves, so the command checks `--keep-days` before it scores or writes
anything. The longest retention is 36500 days, about a century. It is still a
cutoff: with `--keep-days 36500`, a file whose time is more than 36500 days
before that earlier time is deleted. No value keeps surfaces forever.

Replays are never pruned. Files under `replay/` stay until someone deletes
them.

## Failure modes

"Copy" is the permanent `surface-*.json.gz` file for the run's slot.

| Situation | Reason | Pointer (`latest.json.gz`) | Copy | Exit | What to do |
|---|---|---|---|---|---|
| A valid surface for a newer slot, or no readable pointer yet | `published` | moves to the new surface | written | 0, or 2 if abstained | Nothing. |
| The slot's file already holds this exact surface (for example a replay run twice) | `unchanged` | unchanged | unchanged | 0, or 2 if abstained | Nothing. |
| The surface is for an older slot than the pointer (a clock jump, or a second host writing the directory) | `older_than_latest` | unchanged; it holds the newer surface | written if the slot has no file | 0, or 2 if abstained; prints `kept:` | Nothing if rare. If it repeats, check the host clock and make sure only one host writes the directory. |
| The surface breaks the contract or a limit | `invalid` | unchanged | not written | 1 | Read the `failed:` lines in the log. This is a scorer or bundle bug. Consumers keep the previous surface until its `valid_until`. |
| The surface's `valid_until` passed before it could be published | `stale` | unchanged | not written | 1 | Find out why the cycle was slow (cell count, `OMP_NUM_THREADS`, SWPC) or whether the clock jumped. |
| The slot's file or the pointer holds a different surface for this slot (usually a manual rerun inside one slot) | `slot_taken` | unchanged | unchanged | 1 | Wait for the next slot. A live rerun in the same slot always differs, because `generated_at` is the run's own time. |
| The bundle, spots or space weather cannot be read | `input_error` | unchanged | not written | 1 | Fix the input named in the `failed:` line. `status.json` records the reason with `inputs` `null`. A failed SWPC feed is not an input error; the surface records it. |
| A read or write failed (disk full, permissions, a directory at a file's path, I/O error). The `failed:` line says `reading NAME` or `writing NAME` for the file that failed | `write_error` | unchanged, unless only the final `status.json` write failed (the line then says `latest.json.gz now holds ...`) | may exist if the pointer write failed | 1 | Free space or fix permissions on the named file. The next cycle publishes. |
| A replay | `replayed` | untouched | written as `replay/surface-*.json.gz` | 0, or 2 if abstained | Nothing. `status.json` is not written. |
| The process dies between the copy and the pointer (power loss, kill) | none | still holds the previous surface | present and valid | none | Nothing. The next cycle publishes its own slot, moves the pointer and deletes any leftover temporary file. |
| Another cycle holds the lock | none | untouched | untouched | 75 | Once: the previous cycle ran long. Every time: a cycle takes over 15 minutes or hangs, so check the log. The kernel drops the lock when its holder dies. Never delete `.publish.lock`. |
| Scoring crashes with a traceback (a bug, not a bad input) | none | unchanged | not written | 1 | Read the traceback in the log. `status.json` is not rewritten, so `last_attempt.at` stops moving. |
| The output directory cannot be created or written | none | unchanged | not written | 1 | Fix the path or its permissions. No `status.json` is written, so it still shows the previous attempt. |

A surface that abstains (every `p_open_pct` null) is valid. It is handled like
any other surface, and the exit code is 2 instead of 0. `status.json` then
has `abstained: true`.

If the host clock ran ahead, the pointer can hold a slot from the future, and
every real cycle until that time comes is `older_than_latest`. Fix the clock,
then delete `latest.json.gz` and the future `surface-*` files by hand. The next
cycle republishes.

## Replays

`--replay --now TIME` scores the surface for a past time. It writes only
`replay/surface-YYYYMMDDTHHMMSSZ.json.gz`, skips the stale check, and never
touches `latest.json.gz`, `status.json` or retention.

```console
$ python -m propagation.serving.cycle --bundle bundle --spots-dir spots \
    --space-weather omni.parquet --out-dir pub --replay --now 2026-01-20T12:07:00Z
replayed: replay/surface-20260120T120000Z.json.gz (latest.json.gz untouched)
  ...
$ python -m propagation.serving.cycle ... --replay --now 2026-01-20T12:07:00Z
unchanged: replay/surface-20260120T120000Z.json.gz already holds this surface
```

- `--now` is required: it is the past time to score for. A live cycle
  refuses `--now` (see Design decisions).
- `--space-weather` must be a Parquet frame. The live feeds hold only recent
  values. A month back, every space-weather input would be `missing`, which
  does not abstain, so the surface would carry 11 null features and
  real-looking probabilities.
- `--spots-dir` must hold the hourly files for the 24h30m before `--now`.
- The slot rules apply. The same replay twice is `unchanged`. A different
  surface for a slot that already has a file is `slot_taken`.
- To compare models, replay each one into its own `--out-dir`. `replay/` is
  flat, so a second model's surface for the same slot is refused.
- A replay takes the same lock as a live cycle. A live cycle that starts
  while a replay is scoring exits 75 and loses its slot, so prefer a
  separate `--out-dir` for replays.

## Serving the directory

- Serve `latest.json.gz`, `status.json` and the `surface-*.json.gz` files.
  Send the `.json.gz` files with `Content-Encoding: gzip` and
  `Content-Type: application/json`. `status.json` is plain JSON.
- Give `latest.json.gz` and `status.json` a short cache lifetime. SWPC uses
  `max-age=60`. A `surface-*.json.gz` file never changes, so it can be
  cached for longer.
- Do not serve dotfiles (`.publish.lock`, `.*.tmp`).
- Keep the directory on a local disk. `flock` on network filesystems is
  unreliable.
- If you copy the directory elsewhere, copy the `surface-*.json.gz` files
  before `latest.json.gz`, and skip the dotfiles.

## Design decisions

**Content-only gzip bytes (D4).** The file is encoded with
`gzip.GzipFile(filename="", mtime=0)` at level 9, never
`gzip.compress(mtime=0)`. `gzip.compress` writes the platform's OS byte
(03 on Linux), while `GzipFile` writes ff. With sorted keys and compact JSON,
the bytes depend only on the content, on any platform. The "same content"
check still compares parsed JSON, not bytes, so a different zlib cannot turn
a harmless rerun into a conflict.

**One permanent file per slot (D6).** The file name comes from `valid_from`,
so a consumer can compute it. The file is never rewritten. If the slot's
file, or the pointer, already holds a different surface for the slot, the run
is refused as `slot_taken` and writes nothing. Both checks run before any
write. The cost is that a manual live rerun inside a slot waits for the next
slot.

**Abstention is a flag, not a reason (D8).** The contract treats an abstaining
surface as a deliverable that consumers read and explain
(docs/SPEC-contract-notes.md "Live surfaces"). So it is published like any
valid surface, with exit 2 as the scorer uses for "written but abstained".
Holding it back would make `latest.json.gz` look fresher than the pipeline
is. A separate reason would hide whether the pointer moved.

**Synced writes (D10).** Each write syncs the temporary file, renames it,
then syncs the directory. The PSK Reporter collector does not sync
(docs/DECISIONS/0010-pskreporter-live-collector-flush.md). Its hourly file
is a working buffer, rewritten every 120 s, and a power loss there costs
spots, not a broken public file. Here the files are the published product. Without a sync, a
power loss can leave `latest.json.gz` naming data that never reached the
disk, or undo the rename and move the pointer back. Those are the broken and
outdated files this command exists to prevent. The cost is a few syncs every
15 minutes.

**Retention by name, anchored on the pointer (D15).** Retention deletes only
names matching `surface-YYYYMMDDTHHMMSSZ.json.gz`, by the time in the name.
The cutoff is `--keep-days` before the earlier of the pointer's `valid_from`
and the clock. Anchoring on the pointer never deletes the file the pointer
copies. Taking the earlier time stops a pointer stamped in the future from
deleting a week of real files.

**A live cycle uses the clock only (D16).** A live `--now` in the future
would publish a future slot, and every real run after it would be
`older_than_latest` until that time came. So `--now` is a replay-only flag,
and tests inject the clock in code. The cycle reads the clock before scoring
and again after. The second reading is the staleness and status time,
because the question is whether the surface is still valid when it lands.

## What this does not do

- There is no upload. The command writes to a local directory. Copying it
  to object storage, a CDN or KV is a separate step that is not built.
- There is no alert. Nothing pages anyone when cycles fail. Watch
  `status.json` or the exit codes in the log.
- There is no public address. Where the directory is served from is a
  deployment choice.
- There is no pruning of `replay/`. Replays are operator-managed.
- There is no loop or daemon. An outside scheduler runs the command.
- Live surfaces carry no quality claim (docs/serving.md "What this does not
  claim").
