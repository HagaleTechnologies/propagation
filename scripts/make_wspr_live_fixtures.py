"""PRO-25: record the wspr.live test fixtures under tests/fixtures/wspr_live/.

Network, run by hand once; CI only reads the committed files. Sends 3 GET
requests to https://db1.wspr.live/ (through the module's RequestBudget, with
its generic User-Agent) and 1 range request to the WSPRnet archive, all for
fixed past windows, so a re-run gives the same rows unless the service
changed its data.

  A  one 20m hour, 2026-12-22T14:00Z to 15:00Z, through build_query
  B  the same hour on band codes outside the archive table (first 2 rows each)
  C  the first 1.5 MB of wsprspots-2026-05.csv.gz (complete lines only)
  D  the wspr.live rows for C's 26 minutes, matched to C's picks by spot id

Callsigns are scrubbed in two passes before anything is written, so every
alphanumeric run of 3 or more characters becomes a made-up run of the same
length and letter/digit pattern starting with Q or 0 (ITU allocates no call
sign series starting with either). Pass 1, Scrubber(seed=25), maps the runs
that contain a digit, over every callsign captured. Pass 2, digitless_pass(),
maps the runs with no digit (calls with no digit, receiver names, suffixes
like SWL), over the callsigns of the rows written. Each row's hygiene verdict
is checked before and after; the builder refuses to write otherwise.

Usage:
    uv run python scripts/make_wspr_live_fixtures.py [--out-dir tests/fixtures/wspr_live]
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import random
import re
import string
import sys
import time
import zlib
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import httpx

from propagation.data.hygiene import is_qualifying_spot
from propagation.data.wspr_live import (
    COLUMNS,
    MAX_BYTES,
    USER_AGENT,
    RequestBudget,
    _Counters,
    _decode,
    _get,
    build_query,
    extract_wspr_live_response,
    parse_wspr_live_row,
)
from propagation.data.wsprnet import WSPR_BAND_CODE_TO_BAND, parse_wsprnet_row

SEED = 25
HOUR_START = dt.datetime(2026, 12, 22, 14, tzinfo=dt.timezone.utc)
HOUR_END = dt.datetime(2026, 12, 22, 15, tzinfo=dt.timezone.utc)
EVERY_NTH = 32
UNSUPPORTED_PER_CODE = 2
QUERY_B = (
    "SELECT toUnixTimestamp(time) AS ts, band, rx_sign, rx_loc, tx_sign, tx_loc, "
    "frequency, power, snr FROM wspr.rx "
    "WHERE time >= toDateTime(1797948000) AND time < toDateTime(1797951600) "
    "AND band IN (-1, 0, 13, 40, 144, 432, 1296, 2301) ORDER BY time, id LIMIT 2000 FORMAT JSONCompact"
)
ARCHIVE_URL = "http://www.wsprnet.org/archive/wsprspots-2026-05.csv.gz"
ARCHIVE_RANGE = "bytes=0-1499999"
PICK_PER_BAND = 90
PICK_TOTAL = 1000
QUERY_D = (
    "SELECT id, toUnixTimestamp(time) AS ts, band, rx_sign, rx_loc, tx_sign, tx_loc, "
    "frequency, power, snr FROM wspr.rx "
    "WHERE time >= toDateTime(1777593600) AND time < toDateTime(1777595160) "
    "AND band IN (1, 3, 5, 7, 10, 14, 18, 21, 24, 28, 50) ORDER BY time, id LIMIT 200000 FORMAT JSONCompact"
)
RX, TX = COLUMNS.index("rx_sign"), COLUMNS.index("tx_sign")
ARCHIVE_RX, ARCHIVE_TX = 2, 6

_RUN_SPLIT = re.compile(r"([A-Za-z0-9]+)")


def _scrubbable(run: str, digitless: bool = False) -> bool:
    return len(run) >= 3 and any(c.isdigit() for c in run) != digitless


def callsign_runs(call: str) -> list[str]:
    """The alphanumeric runs of a callsign, in order."""
    return [part for i, part in enumerate(_RUN_SPLIT.split(call)) if i % 2 == 1]


class Scrubber:
    """Maps every alphanumeric run of 3+ characters containing a digit (or,
    with digitless=True, containing no digit) to a made-up upper-case run of
    the same length and letter/digit pattern, whose first character is Q
    (letter) or 0 (digit). The map is built once over the callsigns given: it
    is case-insensitive, consistent, injective, and never outputs a run that
    occurs in them. Shorter runs, runs of the other kind and every separator
    are kept."""

    def __init__(self, calls: Iterable[str], seed: int = SEED, *, digitless: bool = False) -> None:
        rng = random.Random(seed)
        runs = {run.upper() for call in calls for run in callsign_runs(call)}
        taken = set(runs)
        self.digitless = digitless
        self.mapping: dict[str, str] = {}
        for run in sorted(r for r in runs if _scrubbable(r, digitless)):
            while True:
                fake = "".join(
                    ("Q" if c.isalpha() else "0") if i == 0
                    else rng.choice(string.ascii_uppercase if c.isalpha() else string.digits)
                    for i, c in enumerate(run)
                )
                if fake not in taken:
                    break
            taken.add(fake)
            self.mapping[run] = fake

    def __call__(self, call: str) -> str:
        parts = _RUN_SPLIT.split(call)
        out = []
        for i, part in enumerate(parts):
            if i % 2 == 1 and _scrubbable(part, self.digitless):
                out.append(self.mapping[part.upper()])
            else:
                out.append(part)
        return "".join(out)


def _verdict(parsed: dict | None) -> tuple[bool, str | None] | None:
    if parsed is None:
        return None
    row = dict(parsed)
    row["ts"] = dt.datetime.fromtimestamp(row["ts"], tz=dt.timezone.utc)
    return is_qualifying_spot(row)


def scrub_json_row(row: list[Any], scrub: Scrubber, offset: int = 0) -> list[Any]:
    out = list(row)
    out[RX + offset] = scrub(out[RX + offset])
    out[TX + offset] = scrub(out[TX + offset])
    return out


def scrub_archive_line(line: str, spot_id: int, scrub: Scrubber) -> str:
    parts = line.split(",")
    parts[0] = str(spot_id)
    parts[ARCHIVE_RX] = scrub(parts[ARCHIVE_RX])
    parts[ARCHIVE_TX] = scrub(parts[ARCHIVE_TX])
    return ",".join(parts)


def digitless_pass(
    rows: Sequence[list[Any]], agree_rows: Sequence[list[Any]], lines: Sequence[str], seed: int = SEED
) -> tuple[Scrubber, list[list[Any]], list[list[Any]], list[str]]:
    """Pass 2: map the digit-free runs of 3+ characters in the rows written
    (hour rows, agreement rows without id, archive lines). Pass 1 neither adds
    nor removes a digit-free run, so running this on pass 1's output and
    running it on the committed fixtures give the same map."""
    calls = [r[RX] for r in [*rows, *agree_rows]] + [r[TX] for r in [*rows, *agree_rows]]
    calls += [ln.split(",")[ARCHIVE_RX] for ln in lines] + [ln.split(",")[ARCHIVE_TX] for ln in lines]
    scrub = Scrubber(calls, seed=seed, digitless=True)
    return (
        scrub,
        [scrub_json_row(r, scrub) for r in rows],
        [scrub_json_row(r, scrub) for r in agree_rows],
        [scrub_archive_line(ln, int(ln.split(",")[0]), scrub) for ln in lines],
    )


def check_json_verdicts(before: Sequence[list[Any]], after: Sequence[list[Any]]) -> None:
    for b, a in zip(before, after, strict=True):
        if _verdict(parse_wspr_live_row(b)) != _verdict(parse_wspr_live_row(a)):
            raise SystemExit(f"scrubbing changed a hygiene verdict: {b} -> {a}")


def check_archive_verdicts(before: Sequence[str], after: Sequence[str]) -> None:
    for b, a in zip(before, after, strict=True):
        if _verdict(parse_wsprnet_row(b)) != _verdict(parse_wsprnet_row(a)):
            raise SystemExit(f"scrubbing changed a hygiene verdict: {b} -> {a}")


def check_no_real_runs(calls: Iterable[str], scrub: Scrubber) -> None:
    real = set(scrub.mapping)
    for call in calls:
        left = [r for r in callsign_runs(call) if r.upper() in real]
        if left:
            raise SystemExit(f"a real callsign run survived scrubbing: {call!r}")


def pick_archive_lines(lines: Sequence[str]) -> list[str]:
    """The first PICK_PER_BAND lines per supported band code in file order,
    then further 20m lines in file order until PICK_TOTAL."""
    per_band: dict[int, int] = {code: 0 for code in WSPR_BAND_CODE_TO_BAND}
    picked: list[int] = []
    for i, line in enumerate(lines):
        code = int(line.split(",")[12])
        if code in per_band and per_band[code] < PICK_PER_BAND:
            per_band[code] += 1
            picked.append(i)
    chosen = set(picked)
    for i, line in enumerate(lines):
        if len(picked) >= PICK_TOTAL:
            break
        if i not in chosen and int(line.split(",")[12]) == 14:
            picked.append(i)
    if len(picked) != PICK_TOTAL:
        raise SystemExit(f"picked {len(picked)} archive lines, need {PICK_TOTAL}")
    return [lines[i] for i in picked]


def _write_gz(path: Path, text: str) -> None:
    path.write_bytes(gzip.compress(text.encode("utf-8"), mtime=0))
    print(f"wrote {path} ({path.stat().st_size:,} bytes gzipped)")


def _query(client: httpx.Client, budget: RequestBudget, query: str) -> dict[str, Any]:
    body = _get(client, query, budget, _Counters(), sleep=time.sleep, max_bytes=MAX_BYTES, deadline_s=120.0)
    return json.loads(body)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="PRO-25: record the wspr.live test fixtures (network)")
    ap.add_argument("--out-dir", type=Path, default=Path("tests/fixtures/wspr_live"))
    args = ap.parse_args(argv)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    budget = RequestBudget()
    with httpx.Client(timeout=httpx.Timeout(120.0, connect=10.0)) as client:
        a = _query(client, budget, build_query(["20m"], HOUR_START, HOUR_END, 100_000))
        _decode(json.dumps(a).encode())  # meta must equal COLUMNS
        b = _query(client, budget, QUERY_B)
        resp = client.get(ARCHIVE_URL, headers={"Range": ARCHIVE_RANGE, "User-Agent": USER_AGENT})
        if resp.status_code != 206:
            raise SystemExit(f"archive range request: HTTP {resp.status_code}, need 206")
        text = zlib.decompressobj(wbits=31).decompress(resp.content).decode("ascii", "replace")
        archive_lines = text.split("\n")[:-1]  # the last line is cut by the range
        archive_lines = [ln for ln in archive_lines if ln.strip()]
        picks = pick_archive_lines(archive_lines)
        d = _query(client, budget, QUERY_D)

    a_rows: list[list[Any]] = a["data"]
    b_rows: list[list[Any]] = b["data"]
    b_picks: list[list[Any]] = []
    per_code: dict[int, int] = {}
    for row in b_rows:
        code = int(row[1])
        if per_code.get(code, 0) < UNSUPPORTED_PER_CODE:
            per_code[code] = per_code.get(code, 0) + 1
            b_picks.append(row)
    trimmed = sorted(a_rows[::EVERY_NTH] + b_picks, key=lambda r: int(r[0]))

    d_by_id = {int(row[0]): row for row in d["data"]}
    pick_ids = [int(line.split(",")[0]) for line in picks]
    missing = [i for i in pick_ids if i not in d_by_id]
    if missing:
        raise SystemExit(f"{len(missing)} picked archive spots are not in wspr.live, e.g. {missing[:5]}")
    matched = sorted((d_by_id[i] for i in pick_ids), key=lambda r: (int(r[1]), int(r[0])))

    calls = [r[RX] for r in a_rows + b_rows] + [r[TX] for r in a_rows + b_rows]
    calls += [ln.split(",")[ARCHIVE_RX] for ln in picks] + [ln.split(",")[ARCHIVE_TX] for ln in picks]
    calls += [r[RX + 1] for r in matched] + [r[TX + 1] for r in matched]
    scrub = Scrubber(calls, seed=SEED)

    trimmed_1 = [scrub_json_row(r, scrub) for r in trimmed]
    matched_1 = [scrub_json_row(r, scrub, offset=1) for r in matched]
    new_ids = {old: new for new, old in enumerate(pick_ids, start=1)}
    picks_1 = [scrub_archive_line(ln, new_ids[int(ln.split(",")[0])], scrub) for ln in picks]
    scrub2, trimmed_s, agree_s, picks_s = digitless_pass(trimmed_1, [r[1:] for r in matched_1], picks_1)

    check_json_verdicts(trimmed, trimmed_s)
    check_json_verdicts([r[1:] for r in matched], agree_s)
    check_archive_verdicts(picks, picks_s)
    written = (
        [r[RX] for r in trimmed_s + agree_s]
        + [r[TX] for r in trimmed_s + agree_s]
        + [ln.split(",")[ARCHIVE_RX] for ln in picks_s]
        + [ln.split(",")[ARCHIVE_TX] for ln in picks_s]
    )
    check_no_real_runs(written, scrub)
    check_no_real_runs(written, scrub2)

    hour = dict(a)
    hour["data"] = trimmed_s
    hour["rows"] = len(trimmed_s)
    hour["rows_before_limit_at_least"] = len(trimmed_s)
    _write_gz(out_dir / "20m-2026-12-22T14.json.gz", json.dumps(hour, separators=(",", ":")))
    _write_gz(out_dir / "agree-archive.csv.gz", "".join(ln + "\n" for ln in picks_s))
    meta = [m for m in d["meta"] if m.get("name") != "id"]
    agree = {"meta": meta, "data": agree_s, "rows": len(agree_s)}
    _write_gz(out_dir / "agree-response.json.gz", json.dumps(agree, separators=(",", ":")))

    codes = {}
    for line in picks:
        codes[line.split(",")[14].strip()] = codes.get(line.split(",")[14].strip(), 0) + 1
    print(f"A: {len(a_rows)} rows; B: {len(b_rows)} rows, picked {len(b_picks)} {per_code}")
    print(f"C: {len(archive_lines)} complete archive lines, picked {len(picks)}; code mix {codes}")
    print(f"D: {len(d['data'])} rows, matched {len(matched)}")
    print(f"hour fixture: {len(trimmed_s)} rows; runs mapped {len(scrub.mapping)} with a digit, "
          f"{len(scrub2.mapping)} without")
    for name in ("20m-2026-12-22T14.json.gz", "agree-response.json.gz"):
        result = extract_wspr_live_response(gzip.decompress((out_dir / name).read_bytes()))
        print(f"{name}: n_lines_read {result.n_lines_read}, n_parsed {result.n_parsed}, "
              f"n_qualifying {result.n_qualifying}, rejections {result.rejection_counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
