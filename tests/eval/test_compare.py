"""PRO-33: day-level comparison report (src/propagation/eval/compare.py)."""
import csv
import json
import math
import time
import warnings
from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl
import pytest

from propagation.eval.compare import (
    COLUMNS,
    DEFAULT_DRAWS,
    DEFAULT_SEED,
    AdoptionRule,
    aligned_p_open,
    check_adoption_rule,
    combine_summaries,
    compare_models,
    day_draw_counts,
    format_comparison,
    pair_predictions,
    relative_change_interval,
    summarize_pairs,
    write_comparison,
)
from propagation.eval.metrics import brier_score, log_loss_score, pr_auc_score

MODELS = ("climatology", "p533", "gbt")
EPOCH = datetime(2024, 5, 1, tzinfo=timezone.utc)


def make_pairs(n_days, rows_per_day, seed, bands=("20m",), horizon=0.0):
    """Paired predictions with gbt better than p533 and day-to-day variation
    in the open rate, so the day-level interval has width."""
    rng = np.random.default_rng(seed)
    cols = {k: [] for k in ("window_start", "tx_field", "rx_field", "band", "open",
                            "p_gbt", "p_p533", "p_climatology")}
    for band in bands:
        for d in range(n_days):
            rate = float(np.clip(0.3 + 0.15 * rng.standard_normal(), 0.05, 0.9))
            y = (rng.uniform(size=rows_per_day) < rate).astype(int)
            minutes = np.sort(rng.integers(0, 24 * 60, size=rows_per_day))
            for i in range(rows_per_day):
                cols["window_start"].append(EPOCH + timedelta(days=d, minutes=int(minutes[i])))
                cols["tx_field"].append(f"T{i % 7}")
                cols["rx_field"].append(f"R{i}")
                cols["band"].append(band)
            cols["open"].extend(y.tolist())
            cols["p_gbt"].extend(np.clip(0.25 + 0.4 * y + 0.2 * rng.uniform(size=rows_per_day) - 0.1, 0.01, 0.99).tolist())
            cols["p_p533"].extend(np.clip(0.35 + 0.15 * y + 0.4 * rng.uniform(size=rows_per_day) - 0.2, 0.01, 0.99).tolist())
            cols["p_climatology"].extend(np.full(rows_per_day, 0.35).tolist())
    return pl.DataFrame(cols, schema_overrides={"window_start": pl.Datetime("us", "UTC")})


def _summary(pairs, horizon=0.0, weight_col=None):
    p_open = {m: pairs[f"p_{m}"] for m in MODELS}
    return summarize_pairs(
        pair_predictions(pairs, p_open, weight_col=weight_col), list(MODELS),
        horizon_hours=horizon, weight_col=weight_col,
    )


def _row(report, measure, scope="overall", baseline="p533", band="all"):
    return next(r for r in report.rows if r["scope"] == scope and r["measure"] == measure
                and r["baseline"] == baseline and r["band"] == band)


def _quiet(fn, *a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return fn(*a, **kw)


# --- Phase 2: pairing and reduction ------------------------------------------

@pytest.mark.parametrize("case", ["height", "order", "no_p_open"])
def test_aligned_p_open_rejects_misaligned_predictions(case):
    cohort = make_pairs(2, 5, seed=1)
    pred = cohort.with_columns(pl.col("p_gbt").alias("p_open"))
    if case == "height":
        pred = pred.head(9)
    elif case == "order":
        idx = list(range(pred.height))
        idx[0], idx[1] = idx[1], idx[0]
        pred = pred[idx]
    else:
        pred = pred.drop("p_open")
    with pytest.raises(ValueError, match="mymodel"):
        aligned_p_open(cohort, pred, "mymodel")


def test_aligned_p_open_returns_named_float_series():
    cohort = make_pairs(1, 4, seed=1)
    s = aligned_p_open(cohort, cohort.with_columns(pl.col("p_gbt").alias("p_open")), "gbt")
    assert s.name == "p_gbt" and s.dtype == pl.Float64 and s.len() == 4


def test_only_shared_cells_are_scored_and_left_out_count_is_reported(tmp_path):
    pairs = make_pairs(28, 1000 // 28 + 1, seed=2).head(1000)
    pairs = pairs.with_row_index("i").with_columns(
        pl.when(pl.col("i") % 10 == 0).then(None).otherwise(pl.col("p_p533")).alias("p_p533")
    ).drop("i")
    report = _quiet(compare_models, _summary(pairs), seed=3)
    assert report.shared["n_total"] == 1000
    assert report.shared["n_shared"] == 900
    assert report.shared["n_left_out"] == 100
    assert report.shared["left_out_by_model"] == {"climatology": 0, "p533": 100, "gbt": 0}
    kept = pairs.filter(pl.col("p_p533").is_not_null())
    y = kept["open"].cast(pl.Float64).to_numpy()
    brier = _row(report, "brier")
    assert brier["candidate_value"] == pytest.approx(brier_score(y, kept["p_gbt"].to_numpy()), rel=1e-12)
    assert brier["baseline_value"] == pytest.approx(brier_score(y, kept["p_p533"].to_numpy()), rel=1e-12)
    assert brier["n_pairs"] == 900 and brier["n_left_out"] == 100
    text = format_comparison(report)
    assert "900 of 1000" in text
    assert "100 left out" in text
    csv_path, _ = write_comparison(report, tmp_path)
    overall = [r for r in csv.DictReader(csv_path.open()) if r["scope"] == "overall"]
    assert overall and all(r["n_left_out"] == "100" for r in overall)


def test_compare_clips_log_loss_to_report_bounds():
    pairs = pl.DataFrame({
        "window_start": [EPOCH, EPOCH + timedelta(hours=1)],
        "tx_field": ["A", "A"], "rx_field": ["B", "C"], "band": ["20m", "20m"],
        "open": [1, 0], "p_gbt": [0.0, 1.0], "p_p533": [0.5, 0.5], "p_climatology": [0.5, 0.5],
    }, schema_overrides={"window_start": pl.Datetime("us", "UTC")})
    summary = _summary(pairs)
    assert summary.daily["log_loss_gbt"].sum() == pytest.approx(2 * -math.log(0.005), abs=1e-9)
    y = np.array([1.0, 0.0])
    assert log_loss_score(y, np.array([0.0, 1.0])) > 27


def test_weight_column_matches_row_replication():
    pairs = make_pairs(16, 40, seed=4)
    w = np.where(np.arange(pairs.height) % 3 == 0, 2.0, 1.0)
    weighted = pairs.with_columns(pl.Series("w", w))
    twice = pairs.filter(pl.Series(w == 2.0))
    replicated = pl.concat([pairs, twice]).with_columns(pl.lit(1.0).alias("w"))
    rw = _quiet(compare_models, _summary(weighted, weight_col="w"), seed=1)
    rr = _quiet(compare_models, _summary(replicated, weight_col="w"), seed=1)
    for measure in ("brier", "log_loss_clipped"):
        a, b = _row(rw, measure), _row(rr, measure)
        assert a["candidate_value"] == pytest.approx(b["candidate_value"], rel=1e-9)
        assert a["baseline_value"] == pytest.approx(b["baseline_value"], rel=1e-9)
    a = _row(rw, "pr_auc", scope="slice", band="20m")
    b = _row(rr, "pr_auc", scope="slice", band="20m")
    assert a["candidate_value"] == pytest.approx(b["candidate_value"], rel=1e-9)
    assert _row(rw, "pr_auc")["candidate_value"] == pytest.approx(a["candidate_value"])


def test_sample_weight_column_is_ignored_unless_named():
    pairs = make_pairs(16, 40, seed=5)
    heavy = pairs.with_columns(pl.Series("sample_weight", np.arange(pairs.height) % 5 + 1.0))
    r_heavy = _quiet(compare_models, _summary(heavy), seed=1)
    r_plain = _quiet(compare_models, _summary(pairs), seed=1)
    assert r_heavy.weight_col is None
    assert _row(r_heavy, "brier") == _row(r_plain, "brier")


def test_combine_summaries_rejects_duplicate_slices():
    s = _summary(make_pairs(3, 10, seed=6))
    with pytest.raises(ValueError, match="more than one"):
        combine_summaries([s, s])
    s3 = _summary(make_pairs(3, 10, seed=6), horizon=3.0)
    combined = combine_summaries([s, s3])
    assert sorted(combined.slices["horizon_hours"].to_list()) == [0.0, 3.0]


# --- Phase 3: bootstrap ------------------------------------------------------

def test_interval_is_reported_and_reproducible_with_a_fixed_seed():
    summary = _summary(make_pairs(28, 300, seed=7))
    first = compare_models(summary, seed=7)
    second = compare_models(summary, seed=7)
    for measure in ("brier", "log_loss_clipped"):
        r = _row(first, measure)
        assert r["ci_low"] <= r["rel_change"] <= r["ci_high"]
        assert r["ci_low"] < r["ci_high"]
        assert r["n_days"] == 28
    assert first.n_draws == 10000 and first.interval == 0.95
    assert first.rows == second.rows
    other = compare_models(summary, seed=8)
    assert _row(other, "brier")["ci_low"] != _row(first, "brier")["ci_low"]


def test_days_are_the_unit_copied_rows_give_the_same_interval():
    pairs = make_pairs(30, 60, seed=9)
    copied = pl.concat([pairs] * 100)
    a = compare_models(_summary(pairs), seed=11)
    b = compare_models(_summary(copied), seed=11)
    for measure in ("brier", "log_loss_clipped"):
        ra, rb = _row(a, measure), _row(b, measure)
        for key in ("rel_change", "ci_low", "ci_high"):
            assert rb[key] == pytest.approx(ra[key], rel=1e-9)
        assert rb["n_pairs"] == 100 * ra["n_pairs"]
        assert rb["n_days"] == ra["n_days"] == 30


def test_warns_when_fewer_than_14_days():
    summary = _summary(make_pairs(13, 30, seed=12))
    with pytest.warns(UserWarning, match="fewer than 14"):
        report = compare_models(summary, seed=1)
    assert any("fewer than 14" in w for w in report.warnings)
    assert "Warning:" in format_comparison(report)
    assert report.adoption["verdict"] in ("met", "not met")


def test_no_warning_at_14_days():
    summary = _summary(make_pairs(14, 30, seed=12))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report = compare_models(summary, seed=1)
    assert report.warnings == []
    assert report.adoption["verdict"] in ("met", "not met")


def test_report_includes_weighted_pr_auc_per_slice():
    pairs = make_pairs(14, 40, seed=13, bands=("20m", "10m"))
    report = compare_models(_summary(pairs), seed=1)
    for band in ("20m", "10m"):
        sub = pairs.filter(pl.col("band") == band)
        y = sub["open"].to_numpy()
        r = _row(report, "pr_auc", scope="slice", band=band)
        assert r["candidate_value"] == pytest.approx(pr_auc_score(y, sub["p_gbt"].to_numpy()))
        assert r["baseline_value"] == pytest.approx(pr_auc_score(y, sub["p_p533"].to_numpy()))
        assert r["rel_change"] is None and r["ci_low"] is None
    # two slices: no overall PR-AUC row
    assert not [r for r in report.rows if r["scope"] == "overall" and r["measure"] == "pr_auc"]


def test_pr_auc_is_empty_when_a_slice_has_one_class():
    pairs = make_pairs(14, 20, seed=14).with_columns(pl.lit(0).alias("open"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report = compare_models(_summary(pairs), seed=1)
    r = _row(report, "pr_auc", scope="slice", band="20m")
    assert r["candidate_value"] is None and r["baseline_value"] is None


def test_report_for_30_days_and_10000_draws_takes_under_a_second():
    summary = _summary(make_pairs(30, 100, seed=15, bands=("20m", "15m", "10m")))
    start = time.perf_counter()
    compare_models(summary, seed=1, n_draws=10_000)
    assert time.perf_counter() - start < 1.0


def test_interval_keeps_draws_where_the_baseline_has_zero_loss():
    """Codex P1 on PR #98. p533 erred on one day of 28, so about 36% of draws
    give it zero loss. Dropping those draws conditioned the interval on
    drawing that day, and the interval excluded zero."""
    counts = day_draw_counts(28, DEFAULT_SEED, DEFAULT_DRAWS)
    den = np.zeros(28)
    den[5] = 1.0
    assert ((counts @ den) == 0).mean() > 0.3
    # The candidate lost something every day: those draws are unbounded, so
    # the upper end is undefined (NaN), which fails the adoption rule.
    point, lo, hi = relative_change_interval(np.full(28, 0.001), den, counts)
    assert point == pytest.approx(-0.972)
    assert math.isfinite(lo) and lo <= point
    assert math.isnan(hi)
    # Still undefined when the finite draws are huge (p533 nearly perfect).
    den_tiny = den * 1e-15
    assert math.isnan(relative_change_interval(np.ones(28), den_tiny, counts)[2])
    # Neither model lost anything outside day 5: those draws show no change
    # (0), so the interval reaches zero instead of a certain -50%.
    num = np.zeros(28)
    num[5] = 0.5
    point, lo, hi = relative_change_interval(num, den, counts)
    assert point == pytest.approx(-0.5)
    assert lo == pytest.approx(-0.5) and hi == 0.0
    # Without zero-loss draws the bounds are unchanged by the fix.
    rng = np.random.default_rng(3)
    num, den = rng.uniform(0.5, 1.5, 28), rng.uniform(0.5, 1.5, 28)
    rel = (counts @ num) / (counts @ den) - 1.0
    alpha = (1.0 - 0.95) / 2.0
    expected = tuple(float(x) for x in np.percentile(rel, [100 * alpha, 100 * (1 - alpha)]))
    assert relative_change_interval(num, den, counts)[1:] == expected


# --- Phase 4: adoption rule, printed block, files ----------------------------

def _scenario4_pairs():
    """Symmetric forecasts: Brier (1-a)^2 and log loss -ln a whatever the
    open rate. gbt is 6.0% better overall in Brier but 0.03 worse on 10m."""
    rng = np.random.default_rng(42)
    a_p533 = 0.30
    a_gbt = {"10m": 1 - math.sqrt(0.49 + 0.03),
             "20m": 1 - math.sqrt((3 * 0.94 * 0.49 - 0.52) / 2)}
    a_gbt["15m"] = a_gbt["20m"]
    cols = {k: [] for k in ("window_start", "tx_field", "rx_field", "band", "open",
                            "p_gbt", "p_p533", "p_climatology")}
    for band in ("20m", "15m", "10m"):
        for d in range(30):
            n_open = 120 + int(rng.integers(-20, 21))
            y = np.array([1] * n_open + [0] * (300 - n_open))
            for i in range(300):
                cols["window_start"].append(EPOCH + timedelta(days=d, minutes=4 * i))
                cols["tx_field"].append("T")
                cols["rx_field"].append(f"R{i}")
                cols["band"].append(band)
            cols["open"].extend(y.tolist())
            cols["p_gbt"].extend(np.where(y == 1, a_gbt[band], 1 - a_gbt[band]).tolist())
            cols["p_p533"].extend(np.where(y == 1, a_p533, 1 - a_p533).tolist())
            cols["p_climatology"].extend([0.4] * 300)
    return pl.DataFrame(cols, schema_overrides={"window_start": pl.Datetime("us", "UTC")})


def test_adoption_rule_not_met_names_10m():
    report = compare_models(_summary(_scenario4_pairs()), seed=1)
    assert _row(report, "brier")["rel_change"] == pytest.approx(-0.06, abs=1e-6)
    assert _row(report, "log_loss_clipped")["rel_change"] < -0.05
    ten = _row(report, "brier", scope="slice", band="10m")
    assert ten["abs_diff"] == pytest.approx(0.03, abs=1e-9)
    adoption = report.adoption
    assert adoption["verdict"] == "not met"
    assert [s["band"] for s in adoption["failed_slices"]] == ["10m"]
    assert len(adoption["failures"]) == 1 and "10m" in adoption["failures"][0]
    assert adoption["skipped_slices"] == []
    text = format_comparison(report)
    assert "not met" in text and "10m h=0: Brier 0.0300 worse than p533 (limit 0.02)." in text


def _rule_rows(*, rel=(-0.06, -0.06), hi=(-0.02, -0.02), pairs=9000, n_open=3000,
               slice_worse=-0.01, slice_pairs=9000, slices=1):
    n_closed = pairs - n_open
    rows = []
    for (measure, r, h) in (("brier", rel[0], hi[0]), ("log_loss_clipped", rel[1], hi[1])):
        rows.append({
            "scope": "overall", "band": "all", "horizon_hours": "all", "candidate": "gbt",
            "baseline": "p533", "measure": measure, "candidate_value": 0.1, "baseline_value": 0.1,
            "abs_diff": 0.0, "rel_change": r, "ci_low": r - 0.02, "ci_high": h,
            "n_pairs": pairs, "n_open": n_open, "n_closed": n_closed, "n_days": 30,
            "n_left_out": 0, "eligible": pairs >= 5000 and n_open >= 250 and n_closed >= 250,
        })
    for k in range(slices):
        s_closed = slice_pairs - 1000
        rows.append({
            "scope": "slice", "band": ["20m", "15m"][k], "horizon_hours": 0.0, "candidate": "gbt",
            "baseline": "p533", "measure": "brier", "candidate_value": 0.1 + slice_worse,
            "baseline_value": 0.1, "abs_diff": slice_worse, "rel_change": -0.06,
            "ci_low": -0.08, "ci_high": -0.02, "n_pairs": slice_pairs, "n_open": 1000,
            "n_closed": s_closed, "n_days": 30, "n_left_out": 0,
            "eligible": slice_pairs >= 5000 and s_closed >= 250,
        })
    return rows


@pytest.mark.parametrize("kwargs, verdict, expect", [
    ({}, "met", None),
    ({"rel": (-0.049, -0.06)}, "not met", "overall: Brier -4.9% vs p533, needs at least 5.0% better."),
    ({"rel": (-0.05, -0.05)}, "met", None),
    ({"hi": (-0.02, 0.0)}, "not met", "overall: log loss* 95% interval"),
    ({"pairs": 4999}, "not met", "overall: not enough data (pairs 4999"),
    ({"n_open": 249}, "not met", "overall: not enough data"),
    ({"pairs": 3249, "n_open": 3000}, "not met", "overall: not enough data"),
    ({"slice_worse": 0.0201}, "not met", "20m h=0: Brier 0.0201 worse than p533 (limit 0.02)."),
    ({"slice_worse": 0.02}, "met", None),
    ({"slice_pairs": 4999, "slices": 2}, "met", None),
    ({"slice_pairs": 4999}, "not met", "no band and horizon slice has enough data"),
])
def test_check_adoption_rule_thresholds(kwargs, verdict, expect):
    rows = _rule_rows(**kwargs)
    if kwargs == {"slice_pairs": 4999, "slices": 2}:
        rows[-1].update(n_pairs=9000, n_closed=8000, eligible=True)  # 15m stays eligible
    out = check_adoption_rule(rows, candidate="gbt", baseline="p533", rule=AdoptionRule())
    assert out["verdict"] == verdict
    if expect is None:
        assert out["failures"] == []
    else:
        assert any(expect in f for f in out["failures"]), out["failures"]
    if kwargs.get("slice_pairs") == 4999:
        assert out["skipped_slices"] and out["skipped_slices"][0]["band"] == "20m"
        assert out["failed_slices"] == []
    if kwargs.get("slice_worse") == 0.0201:
        assert out["failed_slices"][0]["band"] == "20m"


def test_check_adoption_rule_closed_minimum():
    rows = _rule_rows(pairs=9000, n_open=8751)  # 249 closed
    out = check_adoption_rule(rows, candidate="gbt", baseline="p533", rule=AdoptionRule())
    assert out["verdict"] == "not met"
    assert any("closed 249" in f for f in out["failures"])


@pytest.mark.parametrize("case", ["p533_all_null", "zero_rows"])
def test_no_shared_cells_gives_not_met_without_error(case, tmp_path):
    pairs = make_pairs(3, 10, seed=16)
    if case == "p533_all_null":
        pairs = pairs.with_columns(pl.lit(None, dtype=pl.Float64).alias("p_p533"))
    else:
        pairs = pairs.head(0)
    report = _quiet(compare_models, _summary(pairs), seed=1)
    assert report.adoption["verdict"] == "not met"
    assert "No shared cells" in format_comparison(report)
    csv_path, json_path = write_comparison(report, tmp_path)
    assert csv_path.exists() and json_path.exists()
    assert json.loads(json_path.read_text())["adoption"]["verdict"] == "not met"


def test_write_comparison_is_byte_identical_for_the_same_seed(tmp_path):
    summary = _summary(make_pairs(28, 50, seed=17))
    csv_path, json_path = write_comparison(compare_models(summary, seed=7), tmp_path)
    first = (csv_path.read_bytes(), json_path.read_bytes())
    write_comparison(compare_models(summary, seed=7), tmp_path)
    assert (csv_path.read_bytes(), json_path.read_bytes()) == first
    text = csv_path.read_text()
    assert text.splitlines()[0] == ",".join(COLUMNS)
    assert text.count("scope,band,horizon_hours") == 1
    payload = json.loads(json_path.read_text())
    assert payload["seed"] == 7 and payload["n_draws"] == 10000
    assert payload["log_loss_clip"] == [0.005, 0.995]
