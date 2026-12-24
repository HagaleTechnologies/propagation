"""Leakage audit for M2's feature matrix (docs/SPEC-labeling.md sec 6,
ARCHITECTURE.md sec 6). Nine properties, each a real failure mode a subtler
bug could reintroduce silently:
1. A source spot inside the Δ_avail=20min buffer is excluded from history features.
2. A source spot just outside the buffer IS included (the boundary is exact, not approximate).
3. The blocked-CV gap for M2's real parameters (horizon=3h, AR lookback=24h) is 48h, the floor.
4. Blocked folds actually honor that computed gap end-to-end.
5. No definitive-Kp or any label column ends up in FEATURE_COLUMNS.
6. `snr_ft8eq_p50` -- the anchor row's OWN mode-normalized SNR, computed by
   build_labels() from the very spots that define its `open` value -- must
   never appear in FEATURE_COLUMNS (a live acceptance run found a LightGBM
   model trained on it hitting ~0 Brier by learning its null-iff-open=0
   pattern instead of any real signal).
7. No feature column's null-vs-not-null pattern is a perfect proxy for
   `open`, guarding against the same failure mode recurring under a
   different column name.
8. Space-weather features use a value only from its period end plus
   Δ_avail = 5 min (docs/DECISIONS/0012-spaceweather-features-join-on-availability-time.md),
   never a centered window, independent of any CV gap consideration (space
   weather is exempt from the gap, SPEC sec 6 rule 1).
9. Changing any space-weather value whose period ends after the prediction
   time never changes a feature.
"""
import random
from datetime import datetime, timedelta, timezone

import polars as pl

from propagation.data.spaceweather import SPACEWEATHER_SCHEMA
from propagation.eval.splits import blocked_cv_gap_hours, blocked_time_series_folds
from propagation.features.history import add_history_features
from propagation.features.matrix import FEATURE_COLUMNS, build_feature_matrix


def _row(hour, minute, n=1, snr=10.0):
    return {
        "window_start": datetime(2026, 6, 1, hour, minute, tzinfo=timezone.utc),
        "tx_field": "FN", "rx_field": "DM", "band": "20m", "n_spots": n, "snr_ft8eq_p50": snr, "open": 1,
    }


def _frame(rows):
    return pl.DataFrame(rows, schema_overrides={"window_start": pl.Datetime("us", "UTC")})


def test_spot_just_inside_availability_buffer_is_excluded():
    # target at 02:00; a source window at 01:41 becomes available at
    # 01:41+20min=02:01, one minute AFTER the target time -> must be excluded.
    history = _frame([_row(1, 41)])
    target = _frame([_row(2, 0, n=0, snr=None)])
    out = add_history_features(history, target)
    assert out["same_cell_n_24h"][0] == 0


def test_spot_just_outside_availability_buffer_is_included():
    # source window at 01:40 becomes available at exactly 02:00 -> included
    # (the buffer boundary is inclusive of "available at or before now").
    history = _frame([_row(1, 40)])
    target = _frame([_row(2, 0, n=0, snr=None)])
    out = add_history_features(history, target)
    assert out["same_cell_n_24h"][0] == 1


def test_asof_features_never_see_data_after_prediction_time_for_nonzero_horizon():
    history = _frame([_row(20, 0, n=5, snr=20.0)])  # source at 20:00
    target = _frame([_row(22, 0, n=0, snr=None)])    # target at 22:00
    out_h0 = add_history_features(history, target, horizon_hours=0.0)
    out_h6 = add_history_features(history, target, horizon_hours=6.0)
    # same_cell_n_24h sums n_spots (5 here), not row count.
    assert out_h0["same_cell_n_24h"][0] == 5  # legitimately visible: prediction_time=22:00
    assert out_h6["same_cell_n_24h"][0] == 0  # NOT visible: prediction_time=16:00, source is after it


def test_m2_blocked_cv_gap_is_the_48h_floor_not_widened():
    # ROADMAP.md M2: horizon up to +3h; ARCHITECTURE.md sec 4 item 5: AR
    # lookback up to 24h. 3 + 24 = 27 < 48 -> floor applies, unchanged from M0/M1.
    gap = blocked_cv_gap_hours(max_horizon_hours=3, max_ar_lookback_hours=24)
    assert gap == 48.0


def test_blocked_folds_honor_the_computed_gap():
    folds = blocked_time_series_folds(
        data_start=datetime(2026, 1, 1, tzinfo=timezone.utc),
        data_end=datetime(2026, 6, 1, tzinfo=timezone.utc),
        train_span=timedelta(days=30),
        eval_span=timedelta(days=15),
        max_horizon_hours=3, max_ar_lookback_hours=24,
    )
    assert len(folds) > 0
    for fold in folds:
        gap = (fold.eval_start - fold.train_end).total_seconds() / 3600
        assert gap >= 48.0


def test_no_label_or_definitive_kp_columns_in_feature_columns():
    forbidden = {"open", "split", "sample_weight", "window_start", "tx_field", "rx_field", "band",
                 "n_monitors", "n_tx_stations", "evidence_tier"}
    assert forbidden.isdisjoint(set(FEATURE_COLUMNS))
    # definitive Kp (propagation.eval.stratify) is a wholly separate module
    # from the training feature (propagation.features.spaceweather's OMNI2
    # Kp) -- confirm the feature columns don't accidentally name anything
    # that reads as the eval-only series.
    assert not any("definitive" in c for c in FEATURE_COLUMNS)


def test_snr_ft8eq_p50_is_not_a_feature():
    # It's the anchor row's own label-defining value (null iff open=0),
    # not a leading indicator -- see module docstring property 6.
    assert "snr_ft8eq_p50" not in FEATURE_COLUMNS


def test_no_feature_column_perfectly_encodes_open_via_nulls():
    # Rows spaced 48h apart, same cell, so no history relation ever finds a
    # neighbor within any lookback window -- history counts stay uniformly
    # 0 and history SNR averages stay uniformly null, so neither pattern
    # coincidentally lines up with `open` in this small fixture. The only
    # column that legitimately correlates 1:1 with `open` via nulls is
    # snr_ft8eq_p50 itself, already excluded from FEATURE_COLUMNS above.
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    labels = pl.DataFrame({
        "window_start": [start + timedelta(hours=48 * i) for i in range(4)],
        "tx_field": ["FN"] * 4, "rx_field": ["DM"] * 4, "band": ["20m"] * 4,
        "open": [1, 0, 1, 0],
        "n_spots": [3, 0, 2, 0],
        "snr_ft8eq_p50": [10.0, None, 8.0, None],
    }, schema_overrides={"window_start": pl.Datetime("us", "UTC")})

    omni_times = [start + timedelta(hours=i) for i in range(24 * 10)]
    omni = pl.DataFrame({
        "time": omni_times, "kp": [3.0] * len(omni_times), "f107": [100.0] * len(omni_times),
        "bz_gsm": [1.0] * len(omni_times), "solar_wind_speed": [400.0] * len(omni_times),
        "dst": [-10.0] * len(omni_times),
    }, schema_overrides={"time": pl.Datetime("us", "UTC")})

    out = build_feature_matrix(labels, full_history=labels, omni=omni)
    is_negative = out["open"] == 0
    for col in FEATURE_COLUMNS:
        is_null = out[col].is_null()
        assert not (is_null == is_negative).all(), (
            f"{col!r} perfectly encodes `open` via its null pattern -- likely leakage"
        )


def test_spaceweather_features_are_trailing_not_centered():
    # A 27-day mean computed with a CENTERED window would include rows after
    # window_start; verify by constructing OMNI data where only a future
    # spike would move the smoothed value, and confirming it doesn't.
    from propagation.features.spaceweather import add_spaceweather_features
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    times = [start + timedelta(hours=i) for i in range(24 * 40)]
    f107 = [10.0] * (24 * 30) + [10000.0] * (24 * 10)  # huge spike starting day 30
    omni = pl.DataFrame({
        "time": times, "kp": [3.0] * len(times), "f107": f107,
        "bz_gsm": [1.0] * len(times), "solar_wind_speed": [400.0] * len(times), "dst": [-10.0] * len(times),
    }, schema_overrides={"time": pl.Datetime("us", "UTC")})
    labels = pl.DataFrame({
        "window_start": [start + timedelta(days=29, hours=23)],  # just before the spike
    }, schema_overrides={"window_start": pl.Datetime("us", "UTC")})
    out = add_spaceweather_features(labels, omni)
    # a trailing 27-day mean at this point sees none of the spike yet
    assert out["f107_smoothed_27d"][0] < 100.0


def _hourly_omni(start, n_hours, kp_fn, f107_fn, speed_fn):
    times = [start + timedelta(hours=i) for i in range(n_hours)]
    rows = [(t, kp_fn(t), f107_fn(t), 1.0, speed_fn(t), -10.0) for t in times]
    return pl.DataFrame(rows, schema=SPACEWEATHER_SCHEMA, orient="row")


def test_spaceweather_value_is_used_from_period_end_plus_delay():
    # Rows are stamped at the START of their period; each value is known at
    # the period END + 5 min, inclusive, and not one minute earlier.
    from propagation.features.spaceweather import add_spaceweather_features
    start = datetime(2024, 2, 29, tzinfo=timezone.utc)
    omni = _hourly_omni(
        start, 72,  # 29 February through 2 March
        kp_fn=lambda t: float(t.day * 10 + t.hour // 3),       # distinct per 3-hour block
        f107_fn=lambda t: float(100 + t.day),                   # distinct per UTC day
        speed_fn=lambda t: float(t.day * 100 + t.hour),         # distinct per hour
    )

    def at(*args):
        labels = pl.DataFrame({"window_start": [datetime(*args, tzinfo=timezone.utc)]},
                              schema_overrides={"window_start": pl.Datetime("us", "UTC")})
        return add_spaceweather_features(labels, omni).row(0, named=True)

    # Hourly mean: the 2 March 11:00 row (mean of 11:00-12:00).
    assert at(2024, 3, 2, 12, 4)["solar_wind_speed_now"] == 210.0
    assert at(2024, 3, 2, 12, 5)["solar_wind_speed_now"] == 211.0
    # Kp: the 2 March 00:00-03:00 block.
    assert at(2024, 3, 2, 3, 4)["kp_now"] == 17.0   # 1 March 21:00-24:00
    assert at(2024, 3, 2, 3, 5)["kp_now"] == 20.0
    # F10.7: 1 March's value, measured during 1 March.
    assert at(2024, 3, 2, 0, 4)["f107_daily"] == 129.0  # 29 February
    assert at(2024, 3, 2, 0, 5)["f107_daily"] == 101.0


_SW = [c for c in FEATURE_COLUMNS if c in {
    "kp_now", "kp_lag3h", "kp_lag6h", "kp_lag12h", "kp_lag24h", "kp_lag48h",
    "f107_daily", "f107_smoothed_27d", "bz_gsm_now", "solar_wind_speed_now", "dst_now",
}]
_KP_VALUES = [0.0, 1 / 3, 2 / 3, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]


def _random_omni(rng, start, n_hours):
    """OMNI-shaped rows stamped at the start of each hour: Kp constant per
    3-hour block (aligned to UTC midnight), F10.7 constant per UTC day."""
    kp_block, f107_day, rows = {}, {}, []
    for i in range(n_hours):
        t = start + timedelta(hours=i)
        kp = kp_block.setdefault((t.date(), t.hour // 3), rng.choice(_KP_VALUES))
        f107 = f107_day.setdefault(t.date(), rng.uniform(65, 250))
        rows.append((t, kp, f107, rng.uniform(-20, 20), rng.uniform(250, 900), rng.uniform(-200, 30)))
    return pl.DataFrame(rows, schema=SPACEWEATHER_SCHEMA, orient="row")


def _mutate_after(omni, t_pred):
    """Change every value whose period ends after `t_pred`. Period ends are
    computed here with plain datetime arithmetic, not by the module under
    test, so a wrong period definition there cannot make this agree."""
    out = []
    for r in omni.iter_rows(named=True):
        t = r["time"]
        if t.replace(hour=t.hour // 3 * 3) + timedelta(hours=3) > t_pred:
            r["kp"] = 9.0 if r["kp"] != 9.0 else 0.0
        if t.replace(hour=0) + timedelta(days=1) > t_pred:
            r["f107"] = 999.0
        if t + timedelta(hours=1) > t_pred:
            for c in ("bz_gsm", "solar_wind_speed", "dst"):
                r[c] = -r[c] + 1234.0
        out.append(r)
    return pl.DataFrame(out, schema=omni.schema)


def test_future_spaceweather_values_never_change_a_feature():
    assert len(_SW) == 11
    rng = random.Random(23)
    base_day = datetime(2024, 1, 1, tzinfo=timezone.utc)
    for case in range(100):
        start = base_day + timedelta(hours=rng.randrange(0, 300 * 24))
        omni = _random_omni(rng, start, 40 * 24)
        horizon = rng.choice([0, 1, 3, 6, 12, 24])
        window_start = start + timedelta(days=30, minutes=15 * rng.randrange(0, 768))
        t_pred = window_start - timedelta(hours=horizon)
        labels = pl.DataFrame({
            "window_start": [window_start], "tx_field": ["FN"], "rx_field": ["DM"], "band": ["20m"],
            "open": [1], "n_spots": [3], "snr_ft8eq_p50": [10.0],
        }, schema_overrides={"window_start": pl.Datetime("us", "UTC")})
        base = build_feature_matrix(labels, labels, omni, horizon_hours=horizon).select(_SW)
        assert base.null_count().sum_horizontal().item() == 0, (case, base)
        mutated = build_feature_matrix(
            labels, labels, _mutate_after(omni, t_pred), horizon_hours=horizon
        ).select(_SW)
        assert base.equals(mutated), (case, window_start, horizon, base, mutated)
