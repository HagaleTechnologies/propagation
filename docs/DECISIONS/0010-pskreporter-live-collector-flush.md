# 0010: The PSK Reporter collector writes each hour's file on a 2-minute timer by atomic replace

## Status

Accepted. See also [[0015]]: the silence watchdog built on this flush timer
(docs/DECISIONS/0015-pskreporter-silence-watchdog.md).

## Context

`PSKReporterAccumulator` (`src/propagation/data/pskreporter.py`) used to hold
one buffer for one UTC hour and wrote it only when a message from another hour
arrived. That had four faults, all reproduced for PRO-26:

- A live forecast could be blind to the whole open hour, because nothing
  reached disk until the hour changed.
- A late message from the previous hour flushed the buffer, and the next
  current-hour message flushed it back: 1,000 messages alternating between
  13:59 and 14:00 caused 1,000 file writes.
- SIGTERM killed the process with the buffer unwritten.
- A write that failed partway left a corrupt hourly file. Every later merge
  into that hour then failed to read it, so the hour stayed blocked.

The feature code assumes spots are available 5 minutes after their time
(Δ_avail in `docs/SPEC-labeling.md` and `docs/REVIEW-FINDINGS.md` R1).

## Decision

**Buffers and timer.** The collector keeps one buffer per UTC hour of each
spot's own `t_tx` (or `t` when `t_tx` is absent or null). paho's network
thread (`loop_start`) only parses JSON and appends under a lock. The main
thread wakes every second (`tick_s`) and, every 120 s (`flush_interval_s`),
writes every buffered hour, oldest first. An hour change alone never writes.
The worst case from arrival to disk is one interval plus one tick plus the
write time (about 121 s plus the write). A clock that steps backwards counts
as due, so an NTP correction cannot stall flushing.

**Drop window.** A message is dropped and counted in `dropped` when it has no
usable time (reason `no_time`), when its time is more than 10 minutes ahead of
the clock (`too_far_ahead`) or more than 2 hours behind it (`too_late`), or
when it is not a JSON object (`malformed`). Exactly 10 minutes ahead and
exactly 2 hours behind are kept. An exception inside `ingest` is counted as
`ingest_error`; nothing escapes paho's callback. The counts are logged after
each flush.

**Cap.** At most 500,000 payloads stay buffered across all hours (about
680 MB at the measured 1,356 bytes per payload, about 15 minutes of all-band
traffic). Over the cap the oldest hour loses its earliest arrivals first,
counted as `buffer_cap` and logged as `buffer cap of N spots reached: dropped
the M oldest spots`. A batch being written is outside the buffer, so peak
memory is the cap plus one hour's batch.

**Writes.** Each hourly file is merged through `normalize_spot_columns` and
`dedup_spots` as before (PRO-9), written to a temporary file in the same
directory, and swapped in with `os.replace`. A failed write leaves the old
file as it was, removes the temporary file and puts the batch back in the
buffer ahead of anything that arrived meanwhile, so the next flush retries
it. An existing file that cannot be read is never replaced; its hour keeps
failing until someone fixes or moves the file, and the cap bounds the memory.
A payload whose fields have the wrong types is skipped by
`parse_pskreporter_payload`, so it cannot fail its hour on every retry.

**Stop.** `scripts/run_pskreporter_accumulator.py` turns SIGTERM and SIGINT
into `request_stop()`, which only sets a flag. Within about one tick the loop
disconnects, stops paho's thread and writes every buffered spot. The script
exits 0 when nothing is left buffered and 1 otherwise, after logging
`shutdown: N buffered spots could not be written`.

**Reader rules.**

- Read only names matching `pskreporter-YYYY-MM-DDTHH.parquet`
  (`scripts/eval_m3.py` already filters with that pattern).
- A file changes only by atomic replace: a reader sees the old file or the new
  one, never a partial one.
- Temporary files start with `.` and end with `.tmp`
  (`.pskreporter-YYYY-MM-DDTHH.<8 hex>.tmp`), so neither
  `pskreporter-*.parquet` nor `*.parquet` matches them.
- The file for hour H can be rewritten until about H+3h plus one flush
  interval (the 2-hour late window after the hour ends, plus the interval),
  and later only while writes are failing.

**Scope.** One collector process per output directory. A restart keeps what
was buffered (the stop writes it) but not the spots sent while the process is
down: the default client uses a clean session with a random client id, so the
broker keeps nothing for it. No `fsync`: `os.replace` makes the swap atomic
for readers, not durable across power loss.

## Consequences

"At most five minutes old" holds for the collector's own share, not for every
spot. One 61-second all-band sample on 2026-12-23 (about 15:03 UTC, 32,596
messages) measured PSK Reporter's own delivery lag (arrival time minus `t_tx`)
at a median of 69 s and a p95 of 290 s; 4.4% of spots were already older than
5 minutes on arrival. With the 120 s timer added, roughly 10% (average wait)
to 18% (worst-case wait) of spots are older than 5 minutes when they reach
disk. These figures are evidence for the empirical check of Δ_avail that
`docs/REVIEW-FINDINGS.md` R1 asks for at the serving milestone. Δ_avail and
`AVAIL_BUFFER_MIN` stay unchanged here.

Each flush rereads and rewrites the whole hourly file, so its cost grows
through the hour (0.02 s at 29,000 rows, 0.51 s at 1,000,000 rows, measured on
synthetic data). The write runs on the main thread, so it never stalls the
network thread.
