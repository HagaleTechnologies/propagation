"""PRO-25: the callsign scrubber that makes the committed wspr.live fixtures."""
from __future__ import annotations

import datetime as dt
import itertools
import re

from propagation.data.hygiene import is_qualifying_spot
from scripts.make_wspr_live_fixtures import (
    ARCHIVE_RX,
    ARCHIVE_TX,
    RX,
    TX,
    Scrubber,
    callsign_runs,
    digitless_pass,
)

# Every shape the plan's E6 edge-case run covered, plus a self-spot pair.
CALLS = [
    "K1JT", "AB1CD/MM", "AB1CD/P", "AA9/A9AAA", "DL/AB1CD", "AB1CD-1", "2E0ABC",
    "W1AB/AB1CD", "<PJ4/K1ABC>", "ab1cd", "K1JT/P", "AB1CD/AM", "G4ABC", "VK2XYZ",
]


def _row(dx: str, de: str) -> dict:
    return {
        "source": "wsprnet", "ts": dt.datetime(2026, 12, 22, 14, tzinfo=dt.timezone.utc),
        "band": "20m", "mode": "WSPR", "freq_hz": 14_097_100,
        "dx_call": dx.strip().upper(), "de_call": de.strip().upper(),
        "dx_grid": "FN31", "de_grid": "JO22",
        "dx_lat": None, "dx_lon": None, "de_lat": None, "de_lon": None,
        "snr_db": -10, "tx_dbm": 23,
    }


def _pattern(run: str) -> str:
    return "".join("A" if c.isalpha() else "9" for c in run)


def test_scrubber_keeps_every_hygiene_verdict():
    scrub = Scrubber(CALLS, seed=25)
    verdicts = set()
    for dx, de in itertools.product(CALLS, repeat=2):
        before = is_qualifying_spot(_row(dx, de))
        after = is_qualifying_spot(_row(scrub(dx), scrub(de)))
        assert before == after, (dx, de, scrub(dx), scrub(de))
        verdicts.add(before)
    # The crafted set reaches each verdict the callsigns decide.
    reasons = {reason for _, reason in verdicts}
    assert {None, "invalid_callsign", "mm_am_suffix", "self_spot"} <= reasons
    assert is_qualifying_spot(_row(scrub("K1JT"), scrub("K1JT/P"))) == (False, "self_spot")


def test_scrubber_is_consistent_and_injective():
    scrub = Scrubber(CALLS, seed=25)
    again = Scrubber(list(reversed(CALLS)), seed=25)
    for call in CALLS:
        assert scrub(call) == scrub(call) == again(call)
    assert scrub("ab1cd") == scrub("AB1CD")
    assert scrub("AB1CD/P").split("/")[0] == scrub("DL/AB1CD").split("/")[1] == scrub("AB1CD")
    fakes = list(scrub.mapping.values())
    assert len(fakes) == len(set(fakes)), "two real runs share a fake run"
    input_runs = {run.upper() for call in CALLS for run in callsign_runs(call)}
    assert not set(fakes) & input_runs, "a fake run occurs in the input"
    assert len({scrub(c.upper()) for c in CALLS}) == len({c.upper() for c in CALLS})


def test_scrubbed_runs_start_with_q_or_zero_and_keep_their_pattern():
    scrub = Scrubber(CALLS, seed=25)
    assert scrub.mapping, "nothing was mapped"
    for real, fake in scrub.mapping.items():
        assert len(fake) == len(real)
        assert _pattern(fake) == _pattern(real)
        assert fake[0] == ("Q" if real[0].isalpha() else "0")
        assert fake == fake.upper()
    for call in CALLS:
        for run in callsign_runs(scrub(call)):
            if len(run) >= 3 and any(c.isdigit() for c in run):
                assert run[0] in "Q0", (call, run)


def test_scrubber_keeps_short_and_digitless_runs():
    """Pass 1 alone. Pass 2 (digitless_pass) then maps the digit-free runs of
    3+ characters; see test_digitless_pass_leaves_no_real_run_of_three_or_more."""
    scrub = Scrubber(CALLS, seed=25)
    assert scrub("AB1CD/MM").endswith("/MM")
    assert scrub("AB1CD/AM").endswith("/AM")
    assert scrub("AB1CD/P").endswith("/P")
    assert scrub("AB1CD-1").endswith("-1")
    assert scrub("DL/AB1CD").startswith("DL/")
    assert re.fullmatch(r"<Q[A-Z]\d/Q\d[A-Z]{3}>", scrub("<PJ4/K1ABC>"))
    # Separators and their positions are kept.
    for call in CALLS:
        assert re.sub(r"[A-Za-z0-9]", "", scrub(call)) == re.sub(r"[A-Za-z0-9]", "", call)


# Made-up digit-free shapes the recorded fixtures showed: a station call with
# no digit, receiver names, and digit-free suffixes on valid calls.
DIGITLESS = ["ABC", "RXNAME", "PLANX/SWL", "AB1CD/SDR", "SWL-AB1CD", "K1JT-KIWI", "AB1CD/QRP"]


def test_digitless_pass_leaves_no_real_run_of_three_or_more():
    calls = CALLS + DIGITLESS
    first = Scrubber(calls, seed=25)
    rows = [[1797948000, 14, first(dx), "JO22", first(de), "FN31", 14097100, 23, -10]
            for dx, de in zip(calls, reversed(calls), strict=True)]
    lines = [f"{i},1777593600,{first(dx)},IO86ha,-23,14.0971,{first(de)},KM71jf,27,0,1,2,14,v,1\r"
             for i, (dx, de) in enumerate(zip(calls, calls[1:] + calls[:1], strict=True), start=1)]
    scrub, rows_s, agree_s, lines_s = digitless_pass(rows, rows[:3], lines)
    assert scrub.mapping and set(scrub.mapping) == {
        "ABC", "RXNAME", "PLANX", "SWL", "SDR", "KIWI", "QRP"}
    out = [r[RX] for r in rows_s + agree_s] + [r[TX] for r in rows_s + agree_s]
    out += [ln.split(",")[ARCHIVE_RX] for ln in lines_s] + [ln.split(",")[ARCHIVE_TX] for ln in lines_s]
    for call in out:
        for run in callsign_runs(call):
            assert len(run) < 3 or run[0] in "Q0", (call, run)
    # Only the callsign fields change; spot ids and the line's CR are kept.
    for before, after in zip(rows, rows_s, strict=True):
        assert [x for i, x in enumerate(before) if i not in (RX, TX)] == \
            [x for i, x in enumerate(after) if i not in (RX, TX)]
    assert agree_s == rows_s[:3]
    for before, after in zip(lines, lines_s, strict=True):
        b, a = before.split(","), after.split(",")
        assert [x for i, x in enumerate(b) if i not in (ARCHIVE_RX, ARCHIVE_TX)] == \
            [x for i, x in enumerate(a) if i not in (ARCHIVE_RX, ARCHIVE_TX)]
    # Same pattern, length and separators; injective; never a run of the input.
    for real, fake in scrub.mapping.items():
        assert _pattern(fake) == _pattern(real) and fake[0] == "Q"
    assert len(set(scrub.mapping.values())) == len(scrub.mapping)
    input_runs = {run.upper() for call in calls for run in callsign_runs(first(call))}
    assert not set(scrub.mapping.values()) & input_runs
    assert scrub(first("AB1CD/MM")).endswith("/MM") and scrub(first("DL/AB1CD")).startswith("DL/")


def test_both_passes_keep_every_hygiene_verdict():
    calls = CALLS + DIGITLESS
    first = Scrubber(calls, seed=25)
    second = Scrubber([first(c) for c in calls], seed=25, digitless=True)
    for dx, de in itertools.product(calls, repeat=2):
        before = is_qualifying_spot(_row(dx, de))
        after = is_qualifying_spot(_row(second(first(dx)), second(first(de))))
        assert before == after, (dx, de, second(first(dx)), second(first(de)))
