import datetime as dt

import polars as pl
import pytest

from propagation.models.climatology import ClimatologyModel


def _label_row(hour, open_, tx="FN", rx="DM", band="20m"):
    return {
        "window_start": dt.datetime(2026, 6, 1, hour, 0, tzinfo=dt.timezone.utc),
        "tx_field": tx, "rx_field": rx, "band": band, "open": open_,
    }


def test_fit_computes_per_cell_hourly_rate():
    train = pl.DataFrame([
        _label_row(12, 1), _label_row(12, 1), _label_row(12, 0),
        _label_row(3, 0), _label_row(3, 0),
    ], schema_overrides={"window_start": pl.Datetime("us", "UTC")})
    model = ClimatologyModel().fit(train)
    pred = model.predict(pl.DataFrame(
        [_label_row(12, None, tx="FN", rx="DM")],
        schema_overrides={"window_start": pl.Datetime("us", "UTC"), "open": pl.Int64},
    ))
    assert pred["p_open"][0] == pytest.approx(2 / 3)


def test_predict_falls_back_to_global_rate_for_unseen_cell():
    train = pl.DataFrame([
        _label_row(12, 1), _label_row(12, 0),
    ], schema_overrides={"window_start": pl.Datetime("us", "UTC")})
    model = ClimatologyModel().fit(train)
    pred = model.predict(pl.DataFrame(
        [_label_row(12, None, tx="ZZ", rx="YY")],
        schema_overrides={"window_start": pl.Datetime("us", "UTC"), "open": pl.Int64},
    ))
    assert pred["p_open"][0] == pytest.approx(0.5)  # global train rate


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        ClimatologyModel().predict(pl.DataFrame())


def test_predict_keeps_the_input_row_order():
    # PRO-33: eval pairs predictions with the input by position, so the
    # left join must not reorder rows.
    import random

    rng = random.Random(0)
    rows = [
        _label_row(rng.randrange(24), rng.randrange(2), tx=f"T{rng.randrange(50)}",
                   rx=f"R{rng.randrange(50)}", band=rng.choice(["20m", "15m", "10m"]))
        for _ in range(20_000)
    ]
    frame = pl.DataFrame(rows, schema_overrides={"window_start": pl.Datetime("us", "UTC")})
    model = ClimatologyModel().fit(frame)
    cells = frame.sample(fraction=1.0, shuffle=True, seed=1)
    keys = ["window_start", "tx_field", "rx_field", "band"]
    assert model.predict(cells).select(keys).equals(cells.select(keys))
