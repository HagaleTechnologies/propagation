"""PRO-27 AC8 and AC15: per-cell confidence tiers."""
import re
from pathlib import Path

import polars as pl
import pytest

from propagation.models.confidence import DEFAULT_CUT_POINTS, ConfidenceTiers

REPO = Path(__file__).resolve().parents[2]


def _labels(cells: dict[tuple[str, str, str], int]) -> pl.DataFrame:
    rows = {"tx_field": [], "rx_field": [], "band": [], "open": []}
    for (tx, rx, band), n in cells.items():
        rows["tx_field"] += [tx] * n
        rows["rx_field"] += [rx] * n
        rows["band"] += [band] * n
        rows["open"] += [i % 2 for i in range(n)]
    return pl.DataFrame(rows)


def test_tiers_at_cut_points():
    tiers = ConfidenceTiers.from_labels(
        _labels({("AA", "BB", "20m"): 99, ("CC", "DD", "20m"): 100, ("EE", "FF", "20m"): 999, ("GG", "HH", "20m"): 1000})
    )
    cells = pl.DataFrame({"tx_field": ["AA", "CC", "EE", "GG"], "rx_field": ["BB", "DD", "FF", "HH"], "band": ["20m"] * 4})
    out = tiers.assign(cells)
    assert out["confidence"].dtype == pl.Int8
    assert out["confidence"].to_list() == [0, 1, 1, 2]
    assert tiers.tier_counts() == {0: 1, 1: 2, 2: 1}


def test_unseen_cell_and_band_get_tier_zero():
    tiers = ConfidenceTiers.from_labels(_labels({("FN", "DM", "20m"): 1500}))
    cells = pl.DataFrame({"tx_field": ["FN", "PM", "FN"], "rx_field": ["DM", "RF", "DM"], "band": ["20m", "20m", "6m"]})
    assert tiers.assign(cells)["confidence"].to_list() == [2, 0, 0]


def test_assign_keeps_row_order():
    tiers = ConfidenceTiers.from_labels(_labels({("FN", "DM", "20m"): 150, ("JO", "FN", "20m"): 1200}))
    cells = pl.DataFrame(
        {
            "tx_field": ["JO", "XX", "FN", "JO", "FN", "XX"],
            "rx_field": ["FN", "YY", "DM", "FN", "DM", "YY"],
            "band": ["20m"] * 6,
            "row": list(range(6)),
        }
    )
    out = tiers.assign(cells)
    assert out.height == cells.height
    assert out["row"].to_list() == list(range(6))
    assert out["confidence"].to_list() == [2, 0, 1, 2, 1, 0]
    assert out.columns == [*cells.columns, "confidence"]


def test_to_dict_round_trip():
    tiers = ConfidenceTiers.from_labels(_labels({("FN", "DM", "20m"): 150, ("JO", "FN", "10m"): 3}), cut_points=(2, 200))
    again = ConfidenceTiers.from_dict(tiers.to_dict(), list(tiers.cut_points))
    assert again.cut_points == (2, 200)
    assert again.table.equals(tiers.table)
    # sorted by band position, then fields
    assert again.table["band"].to_list() == ["20m", "10m"]


@pytest.mark.parametrize(
    "table, cut_points",
    [
        ({"tx_field": ["FN", "FN"], "rx_field": ["DM", "DM"], "band": ["20m", "20m"], "n_labels": [1, 2]}, (100, 1000)),
        ({"tx_field": ["FN"], "rx_field": ["DM"], "band": ["20m"], "n_labels": [-1]}, (100, 1000)),
        ({"tx_field": ["FN"], "rx_field": ["DM"], "band": ["2m"], "n_labels": [1]}, (100, 1000)),
        ({"tx_field": ["FN"], "rx_field": ["DM"], "band": ["20m"], "n_labels": [1]}, (0, 10)),
        ({"tx_field": ["FN"], "rx_field": ["DM"], "band": ["20m"], "n_labels": [1]}, (10, 10)),
        ({"tx_field": ["FN"], "rx_field": ["DM"], "band": ["20m"], "n_labels": [1]}, (10, 5)),
    ],
    ids=["duplicate", "negative", "unknown-band", "zero-low", "equal", "descending"],
)
def test_rejects_invalid_table(table, cut_points):
    with pytest.raises(ValueError):
        ConfidenceTiers.from_dict(table, cut_points)


def test_spec_documents_default_cut_points():
    text = (REPO / "docs" / "SPEC-contract-notes.md").read_text()
    m = re.search(r"^## Model identity and confidence tiers\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    assert m, "missing '## Model identity and confidence tiers' section"
    section = m.group(1)
    for cut in DEFAULT_CUT_POINTS:
        assert re.search(rf"\b{cut}\b", section), f"cut point {cut} not documented"
    assert "tier 0" in section.lower()
    assert "model.trained_through" in section and "model.version" in section and "model.id" in section
