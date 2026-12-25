# 0015: The PSK Reporter collector warns on a silent feed and restarts the connection after 30 minutes

## Status

Accepted. Builds on [[0010]] (docs/DECISIONS/0010-pskreporter-live-collector-flush.md):
the silence check runs on the same main-thread tick as the flush timer.

## Context

PSK Reporter has no bulk archive. `mqtt.pskreporter.info` is the only source,
so an hour the collector misses can never be backfilled. Before PRO-51,
`PSKReporterAccumulator` (`src/propagation/data/pskreporter.py`) had three
gaps, all reproduced for PRO-51 against real paho 2.2.0 and a throwaway local
MQTT 3.1.1 broker:

1. **Silence was invisible.** The run loop only slept and flushed. A flush
   with nothing buffered writes and logs nothing, and nothing recorded when
   the last message arrived. A broker that answered pings but sent nothing
   kept paho connected indefinitely, so paho's keepalive could not catch the
   fault either. 65 minutes of fake-clock silence after 3 spots produced three
   log lines: the connect, one write and the shutdown disconnect.
2. **A refused subscription was ignored.** No `on_subscribe` callback was
   registered. A SUBACK of 0x80 left the connection up and the log showed only
   `connected ... subscribing`.
3. **A refused connection was logged as a subscription.** `_on_connect`
   subscribed whatever the CONNACK code was. A "Not authorized" CONNACK logged
   `connected (reason_code=Not authorized), subscribing to ...` while the
   broker saw no SUBSCRIBE.

Feed rates decide whether a fixed threshold can false-alarm. A 90-second live
sample on 2026-12-25 measured the all-band feed at 497 messages a second (ADR
0010 measured about 534). The single bands spanned four orders of magnitude:
20m 162, 40m 143, 15m 56, 10m 3.6, 6m 0.3, 630m 0.1, 70cm 0.033 and 11m 0.011
messages a second.

## Decision

- **Thresholds.** `DEFAULT_SILENCE_WARN_S = 600` (10 minutes) and
  `DEFAULT_SILENCE_RECONNECT_S = 1800` (30 minutes), driven by the injected
  clock so tests need no sleeping. On the all-band feed 10 minutes of silence
  means about 300,000 expected messages missing, so neither threshold can
  false-alarm there.
- **Single band.** Both thresholds are on by default for the all-band
  subscription (`band="+"`) and off by default for a single band. No single
  multiplier fits rates that differ ten-thousand-fold, and a per-band rate
  table is more than this needs. The constructor arguments `silence_warn_s`
  and `silence_reconnect_s` turn either on for any band; `None` turns either
  off. A sentinel default, not `None`, tells "not given" from "off". No
  command-line flag was added (PRO-26's convention), so `--band 20m` runs
  without the watchdog.
- **What counts as a message.** Any MQTT message that reaches `_on_message`,
  stamped before JSON decoding. The fault is "the feed stopped", not "the feed
  sends bad data"; bad payloads are already counted in `dropped`. `ingest()`
  does not stamp.
- **Reference times.** The warning counts from the last message, or from
  construction before any message, so a collector that never receives
  anything is reported (`no message since startup`). A connect that brings no
  message does not reset it: a broker that keeps dropping and reconnecting
  without sending anything is still reported 10 minutes after the last
  message. The restart counts from the latest of: the last message, the last
  accepted connect, the last silence restart and construction. So a paho
  reconnect after an outage does not trigger an immediate restart, and a
  forced restart is followed by a full 30 minutes before the next one. The
  warning always names the true last message time. A clock that steps
  backwards resets both references to now, mirroring `flush_if_due`'s rule, so
  an NTP correction cannot stall or spam the watchdog.
- **Throttle.** The warning fires when silence reaches 10 minutes (inclusive),
  then at most once per flush interval (`flush_interval_s`, default 120 s)
  while the silence lasts. A new message clears the throttle, so the next
  silence warns at its own 10-minute mark. The restart tick counts as that
  interval's warning.
- **Restart recipe.** At 30 minutes the collector logs a WARNING (topic,
  silence length, last message time), then runs `disconnect()`, `loop_stop()`,
  `connect_async()` and `loop_start()`, each step guarded. Resubscription comes
  from `_on_connect` on the fresh CONNACK. The restart's own disconnect is
  logged at DEBUG, not as the `paho will reconnect` WARNING. `run_forever`'s
  start, its shutdown and the restart share `_start_client`/`_stop_client`, so
  the three cannot drift. A restart can stall the tick for up to about 5 s
  while paho's connect times out; that is accepted, not coded around.
- **Why not `reconnect()`.** It connects on the calling thread and raises
  (`ConnectionRefusedError`, `TimeoutError`) when the broker is unreachable,
  which would end the process. After a callback has killed paho's network
  thread it sends a CONNECT nobody reads, so it never resubscribes. Both were
  reproduced for PRO-51. The restart does not depend on the connected flag,
  because a dead network thread still reports connected.
- **Refusals.** An `on_subscribe` callback logs any failing SUBACK code at
  ERROR with the topic, and one INFO `subscribed to ...` line otherwise. It
  accepts paho's `ReasonCode` (`is_failure`) and plain ints (0x80 and above
  refused) and never raises, since an exception on paho's network thread kills
  it. A failing CONNACK code is logged at ERROR and not subscribed. Both apply
  to every band: they are protocol failures, not rate signals.
- **Exit code unchanged.** `scripts/run_pskreporter_accumulator.py` still exits
  non-zero only when buffered spots could not be written.

## Consequences

- The 30-minute restart is also the backstop for a dead paho network thread,
  for a first connect that never succeeds (no `on_connect_fail` handler
  exists) and for a refused subscription, which keeps the connection up.
- During a long outage the warning repeats every flush interval and the
  connection restarts every 30 minutes. That is deliberate: the log shows the
  whole length of the gap.
- A restart does not recover the spots lost while silent. Sessions are clean
  (PRO-26's D15), so the broker queues nothing for the collector.
- Alerting outside the log and process supervision stay out of scope.
