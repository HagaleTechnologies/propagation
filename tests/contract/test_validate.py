"""The pure validate(): rules beyond the schema and its contract (PRO-28, AC5, AC6, AC7)."""
from __future__ import annotations

import copy
import json
from datetime import datetime, timezone

import pytest

from propagation.contract import ProblemKind, exit_code, validate
from propagation.contract.problems import MAX_MESSAGE_CHARS, MAX_PROBLEMS


def kinds(problems):
    return [(str(p.kind), p.path) for p in problems]


def test_valid_example_has_no_problems(valid_doc):
    assert validate(valid_doc) == []


def test_column_shorter_than_n_cells(valid_doc):
    valid_doc["columns"]["band"].pop()
    problems = validate(valid_doc)
    assert kinds(problems) == [("column_length", "/columns/band")]
    assert problems[0].message == "column 'band' has 7 elements, n_cells is 8"
    assert str(problems[0]) == (
        "column_length /columns/band: column 'band' has 7 elements, n_cells is 8")


def test_unknown_array_column_must_have_n_cells_elements(valid_doc):
    valid_doc["columns"]["extra"] = [1, 2, 3]
    assert kinds(validate(valid_doc)) == [("column_length", "/columns/extra")]


@pytest.mark.parametrize("column", ["p_open_pct", "snr_db_ft8eq_p50"])
def test_inner_array_needs_one_entry_per_horizon(valid_doc, column):
    valid_doc["columns"][column][3].append(None)
    problems = validate(valid_doc)
    assert kinds(problems) == [("horizon_length", f"/columns/{column}/3")]
    assert problems[0].message == f"{column}[3] has 7 entries, horizons_s has 6"


def test_horizons_must_ascend(valid_doc):
    valid_doc["horizons_s"] = [0, 10800, 3600, 21600, 43200, 86400]
    assert kinds(validate(valid_doc)) == [("horizon_order", "/horizons_s")]


def test_duplicate_cell_is_refused(valid_doc):
    cols = valid_doc["columns"]
    cols["tx_field"][2], cols["rx_field"][2], cols["band"][2] = "FN", "JO", "20m"
    problems = validate(valid_doc)
    assert kinds(problems) == [("duplicate_cell", "/columns/tx_field/2")]
    assert problems[0].message == "cell 2 FN->JO 20m repeats cell 0"


def test_reverse_direction_is_a_different_cell(valid_doc):
    # Cell 0 is FN->JO 20m and cell 1 is JO->FN 20m: directional, so not duplicates.
    cols = valid_doc["columns"]
    assert (cols["tx_field"][0], cols["rx_field"][0], cols["band"][0]) == ("FN", "JO", "20m")
    assert (cols["tx_field"][1], cols["rx_field"][1], cols["band"][1]) == ("JO", "FN", "20m")
    assert validate(valid_doc) == []


@pytest.mark.parametrize("clock", ["21:37:00", "21:45:30", "21:45:00.5"])
def test_valid_from_must_be_on_a_quarter_hour(valid_doc, clock):
    valid_doc["valid_from"] = f"2026-07-06T{clock}Z"
    assert kinds(validate(valid_doc)) == [("valid_from_grid", "/valid_from")]


def test_generated_at_after_valid_until_is_refused(valid_doc):
    valid_doc["generated_at"] = "2026-07-06T22:15:01Z"
    assert kinds(validate(valid_doc)) == [("time_order", "/generated_at")]


def test_generated_at_equal_to_valid_until_passes(valid_doc):
    valid_doc["generated_at"] = valid_doc["valid_until"]
    assert validate(valid_doc) == []


def test_non_utc_offset_is_refused(valid_doc):
    valid_doc["valid_until"] = "2026-07-07T00:15:00+02:00"
    problems = validate(valid_doc)
    assert kinds(problems) == [("time_not_utc", "/valid_until")]
    assert "times must be UTC" in problems[0].message


@pytest.mark.parametrize("field", ["valid_from", "generated_at", "valid_until"])
def test_non_utc_time_at_the_calendar_edge_is_refused_not_raised(valid_doc, field):
    # Converting 9999-12-31T23:45:00-01:00 to UTC overflows; the rule must refuse it, not raise.
    valid_doc[field] = "9999-12-31T23:45:00-01:00"
    found = kinds(validate(valid_doc))
    assert ("time_not_utc", f"/{field}") in found
    assert {k for k, _ in found} <= {"time_not_utc", "time_order"}


def test_staleness_message_survives_an_extreme_now(valid_doc):
    from datetime import timedelta

    now = datetime(9999, 12, 31, 23, 59, tzinfo=timezone(timedelta(hours=-1)))
    problems = validate(valid_doc, now=now)
    assert kinds(problems) == [("stale", "/valid_until")]


@pytest.mark.parametrize(
    "stamp",
    ["2026-07-06T22:15:00Z", "2026-07-06T22:15:00+00:00", "2026-07-06T22:15:00-00:00",
     "2026-07-06t22:15:00z"],
    ids=["Z", "+00:00", "-00:00", "lower-case t and z"],
)
def test_utc_spellings_pass(valid_doc, stamp):
    valid_doc["valid_until"] = stamp
    assert validate(valid_doc) == []


def test_wrong_version_stops_further_checks(valid_doc):
    valid_doc["schema"] = "propagation.prediction-surface.v2"
    valid_doc["columns"]["band"].pop()  # would be a column_length problem
    assert kinds(validate(valid_doc)) == [("wrong_version", "/schema")]


def test_missing_schema_key_is_wrong_version(valid_doc):
    del valid_doc["schema"]
    assert kinds(validate(valid_doc)) == [("wrong_version", "/schema")]


def test_schema_errors_are_reported_with_json_pointer(valid_doc):
    valid_doc["columns"]["p_open_pct"][0][0] = 101
    valid_doc["model"]["version"] = 7
    assert sorted(kinds(validate(valid_doc))) == [
        ("schema", "/columns/p_open_pct/0/0"), ("schema", "/model/version")]


def test_validate_does_not_read_the_clock(examples_dir):
    stale = json.loads((examples_dir / "stale.json").read_text(encoding="utf-8"))
    assert validate(stale) == []
    later = datetime(2026, 7, 6, 21, 40, tzinfo=timezone.utc)
    assert kinds(validate(stale, now=later)) == [("stale", "/valid_until")]
    assert exit_code(validate(stale, now=later)) == 2


def test_validate_does_not_mutate_the_document(valid_doc):
    valid_doc["columns"]["band"].pop()
    before = copy.deepcopy(valid_doc)
    validate(valid_doc, now=datetime(2030, 1, 1, tzinfo=timezone.utc))
    assert valid_doc == before


def test_naive_now_raises_value_error(valid_doc):
    with pytest.raises(ValueError):
        validate(valid_doc, now=datetime(2026, 7, 6, 22, 0))


def test_problems_are_capped_at_20(valid_doc):
    n = 30
    valid_doc["n_cells"] = n
    cols = valid_doc["columns"]
    cols["tx_field"] = ["FN"] * n
    cols["rx_field"] = ["JO"] * n
    cols["band"] = ["20m"] * n
    cols["p_open_pct"] = [[50] * 6 for _ in range(n)]
    cols["snr_db_ft8eq_p50"] = [[0] * 6 for _ in range(n)]
    cols["confidence"] = [1] * n
    problems = validate(valid_doc)
    assert len(problems) == MAX_PROBLEMS
    assert {p.kind for p in problems} == {ProblemKind.DUPLICATE_CELL}
    assert exit_code(problems) == 1


def test_long_messages_are_cut_to_300_characters(valid_doc):
    valid_doc["columns"]["tx_field"] = "X" * 5000  # schema type error quotes the whole value
    problems = validate(valid_doc)
    assert kinds(problems) == [("schema", "/columns/tx_field")]
    assert len(problems[0].message) == MAX_MESSAGE_CHARS
    assert problems[0].message.endswith("...")


def test_unknown_properties_pass(valid_doc):
    valid_doc["surface_id"] = "x"
    valid_doc["model"]["extra"] = {"nested": [1, 2]}
    valid_doc["reference"]["extra"] = True
    valid_doc["columns"]["p_open_pct_p90"] = [[None] * 6 for _ in range(8)]
    valid_doc["columns"]["note"] = "not an array"
    assert validate(valid_doc) == []


def test_non_object_document_is_a_schema_problem():
    assert kinds(validate([1, 2])) == [("schema", "")]


def test_exit_code_mapping():
    assert exit_code([]) == 0
