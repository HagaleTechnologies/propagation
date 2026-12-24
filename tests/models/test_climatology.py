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


def _counts_of(labels: pl.DataFrame) -> pl.DataFrame:
    return (
        labels.with_columns(pl.col("window_start").dt.hour().alias("hour_of_day"))
        .group_by(["tx_field", "rx_field", "band", "hour_of_day"])
        .agg(
            pl.len().cast(pl.Int64).alias("n"),
            pl.col("open").cast(pl.Int64).sum().alias("n_open"),
        )
    )


def test_from_counts_matches_fit():
    rows = []
    for day in (1, 2):
        for hour in (3, 12, 21):
            for i, (tx, rx, band) in enumerate([("FN", "DM", "20m"), ("JO", "FN", "15m"),
                                                ("EM", "KP", "20m")]):
                for k in range(3):
                    rows.append({
                        "window_start": dt.datetime(2026, 6, day, hour, 15 * k, tzinfo=dt.timezone.utc),
                        "tx_field": tx, "rx_field": rx, "band": band,
                        "open": (day + hour + i + k) % 2,
                    })
    labels = pl.DataFrame(rows, schema_overrides={"window_start": pl.Datetime("us", "UTC")})
    # Counts from each day separately, then concatenated: groups repeat.
    counts = pl.concat([
        _counts_of(labels.filter(pl.col("window_start").dt.day() == d)) for d in (1, 2)
    ])
    fitted = ClimatologyModel().fit(labels)
    built = ClimatologyModel.from_counts(counts)
    query = pl.DataFrame(
        rows[:20] + [
            {"window_start": dt.datetime(2026, 6, 3, 5, 0, tzinfo=dt.timezone.utc),
             "tx_field": "ZZ", "rx_field": "YY", "band": "20m", "open": 0},
            {"window_start": dt.datetime(2026, 6, 3, 7, 0, tzinfo=dt.timezone.utc),
             "tx_field": "FN", "rx_field": "DM", "band": "20m", "open": 0},
        ],
        schema_overrides={"window_start": pl.Datetime("us", "UTC")},
    )
    a = fitted.predict(query)["p_open"].to_list()
    b = built.predict(query)["p_open"].to_list()
    assert len(a) == len(b) == query.height
    for x, y in zip(a, b):
        assert abs(x - y) <= 1e-12
    # The unseen cell gets the global rate.
    assert b[-2] == pytest.approx(float(labels["open"].mean()), abs=1e-12)


def test_from_counts_rejects_empty():
    schema = {"tx_field": pl.Utf8, "rx_field": pl.Utf8, "band": pl.Utf8,
              "hour_of_day": pl.Int8, "n": pl.Int64, "n_open": pl.Int64}
    with pytest.raises(ValueError):
        ClimatologyModel.from_counts(pl.DataFrame(schema=schema))
    zero = pl.DataFrame(
        [{"tx_field": "FN", "rx_field": "DM", "band": "20m", "hour_of_day": 3, "n": 0, "n_open": 0}],
        schema=schema,
    )
    with pytest.raises(ValueError):
        ClimatologyModel.from_counts(zero)
    with pytest.raises(ValueError):
        ClimatologyModel.from_counts(zero.drop("n_open"))
