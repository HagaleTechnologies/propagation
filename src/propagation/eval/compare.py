"""Day-level comparison of a candidate model against P.533 (PRO-33).

Rows on the same UTC day are strongly correlated, so a row count overstates
the independent evidence behind a Brier or log-loss gain. This module scores
every model on the cells all of them predicted, reduces those rows to
per-day weighted sums, and bootstraps whole UTC days to put a 95% interval
on the relative change. It also reports weighted PR-AUC per band and
horizon and applies cqdx's adoption rule. Normative record:
docs/DECISIONS/0011-day-level-comparison-and-adoption-rule.md.

The headline report (propagation.eval.report, headline_table.csv) is not
touched: the clipped log loss here is used only in this comparison.
"""
from __future__ import annotations

import csv
import dataclasses
import io
import json
import math
import os
import tempfile
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from propagation.eval.metrics import pr_auc_score
from propagation.features.history import BAND_ORDER

KEY_COLS = ("window_start", "tx_field", "rx_field", "band")
CANDIDATE = "gbt"
BASELINE = "p533"
REFERENCES = ("climatology",)
LOG_LOSS_CLIP = (0.005, 0.995)
DEFAULT_SEED = 20240510
DEFAULT_DRAWS = 10_000
INTERVAL = 0.95
MIN_DAYS = 14
SCHEMA_VERSION = 1
CSV_NAME = "comparison_table.csv"
JSON_NAME = "comparison.json"
COLUMNS = (
    "scope", "band", "horizon_hours", "candidate", "baseline", "measure",
    "candidate_value", "baseline_value", "abs_diff", "rel_change", "ci_low", "ci_high",
    "n_pairs", "n_open", "n_closed", "n_days", "n_left_out", "eligible",
)
# Float noise allowance on the rule's inclusive thresholds (an exact -5% or
# an exact +0.02 must not fail because of the last bit of a subtraction).
_EPS = 1e-12


@dataclass(frozen=True)
class AdoptionRule:
    """cqdx's rule for adopting the model over P.533 (ADR 0011)."""

    min_relative_gain: float = 0.05
    max_brier_worse: float = 0.02
    min_pairs: int = 5_000
    min_open: int = 250
    min_closed: int = 250


DEFAULT_RULE = AdoptionRule()


@dataclass(frozen=True)
class PairSummary:
    """Per-day weighted sums over shared rows, plus per-slice counts and PR-AUC.

    `daily`: one row per (band, horizon_hours, day) with n, n_open, w and,
    per model m, brier_<m> and log_loss_<m> (weighted sums; log loss clipped
    to LOG_LOSS_CLIP). `slices`: one row per (band, horizon_hours) with
    n_total, n_shared, left_out_<m> and pr_auc_<m> (null when the slice has
    no open or no closed shared row)."""

    models: tuple[str, ...]
    weight_col: str | None
    daily: pl.DataFrame
    slices: pl.DataFrame


@dataclass
class ComparisonReport:
    label: str
    candidate: str
    baseline: str
    references: tuple[str, ...]
    seed: int
    n_draws: int
    weight_col: str | None
    shared: dict
    rows: list[dict]
    adoption: dict | None
    warnings: list[str] = field(default_factory=list)
    interval: float = INTERVAL
    unit: str = "utc_day"

    def to_json_dict(self) -> dict:
        return _json_safe({
            "schema_version": SCHEMA_VERSION,
            "label": self.label,
            "candidate": self.candidate,
            "baseline": self.baseline,
            "references": list(self.references),
            "unit": self.unit,
            "seed": self.seed,
            "n_draws": self.n_draws,
            "interval": self.interval,
            "log_loss_clip": list(LOG_LOSS_CLIP),
            "weight_col": self.weight_col,
            "shared": self.shared,
            "rows": self.rows,
            "adoption": self.adoption,
            "warnings": list(self.warnings),
        })


# ---------------------------------------------------------------------------
# Pairing and per-day reduction
# ---------------------------------------------------------------------------

def aligned_p_open(cohort: pl.DataFrame, pred: pl.DataFrame, model_name: str) -> pl.Series:
    """Return `pred`'s p_open as a Float64 Series named p_<model_name>, after
    checking that `pred` has the evaluation frame's height and the same key
    columns in the same order. Pairing is by position, so a reordered or
    filtered prediction frame must fail loudly instead of mispairing."""
    keys = list(KEY_COLS)
    if "p_open" not in pred.columns:
        raise ValueError(f"{model_name}: prediction frame has no p_open column")
    if pred.height != cohort.height:
        raise ValueError(
            f"{model_name}: prediction frame has {pred.height} rows, "
            f"the evaluation frame has {cohort.height}"
        )
    missing = [k for k in keys if k not in pred.columns or k not in cohort.columns]
    if missing:
        raise ValueError(f"{model_name}: key columns {missing} missing from the frames")
    if not pred.select(keys).equals(cohort.select(keys)):
        raise ValueError(
            f"{model_name}: prediction keys {keys} differ from the evaluation frame's "
            f"(different rows or row order)"
        )
    return pred["p_open"].cast(pl.Float64).alias(f"p_{model_name}")


def pair_predictions(
    cohort: pl.DataFrame,
    p_open: Mapping[str, pl.Series],
    *,
    weight_col: str | None = None,
) -> pl.DataFrame:
    """Columns window_start, band, open, [weight_col], p_<model>... in the
    evaluation frame's row order."""
    cols = ["window_start", "band", "open"] + ([weight_col] if weight_col else [])
    base = cohort.select(cols)
    series = []
    for name, s in p_open.items():
        if s.len() != cohort.height:
            raise ValueError(
                f"{name}: p_open has {s.len()} rows, the evaluation frame has {cohort.height}"
            )
        series.append(s.cast(pl.Float64).alias(f"p_{name}"))
    return base.with_columns(series)


def _utc_day(col: str, dtype: pl.DataType) -> pl.Expr:
    expr = pl.col(col)
    tz = getattr(dtype, "time_zone", None)
    if tz is not None and tz != "UTC":
        expr = expr.dt.convert_time_zone("UTC")
    return expr.dt.date().alias("day")


def _clipped_log_loss(p: pl.Expr, y: pl.Expr) -> pl.Expr:
    lo, hi = LOG_LOSS_CLIP
    pc = p.clip(lo, hi)
    return -(y * pc.log() + (1.0 - y) * (1.0 - pc).log())


def summarize_pairs(
    pairs: pl.DataFrame,
    models: Sequence[str],
    *,
    horizon_hours: float,
    weight_col: str | None = None,
) -> PairSummary:
    """Reduce paired predictions to per-day weighted sums over shared rows
    (rows where every model has a non-null, non-NaN p_open)."""
    models = tuple(models)
    pcols = [f"p_{m}" for m in models]
    weight = pl.col(weight_col).cast(pl.Float64) if weight_col else pl.lit(1.0)
    work = pairs.select(
        pl.col("band").cast(pl.Utf8),
        _utc_day("window_start", pairs.schema["window_start"]),
        pl.col("open").cast(pl.Float64).alias("y"),
        weight.alias("w"),
        *[pl.col(c).cast(pl.Float64).fill_nan(None) for c in pcols],
    )
    shared_mask = pl.all_horizontal([pl.col(c).is_not_null() for c in pcols]) if pcols else pl.lit(True)
    work = work.with_columns(shared_mask.alias("_shared"))

    slices = (
        work.group_by("band")
        .agg(
            pl.len().cast(pl.Int64).alias("n_total"),
            pl.col("_shared").sum().cast(pl.Int64).alias("n_shared"),
            *[pl.col(f"p_{m}").is_null().sum().cast(pl.Int64).alias(f"left_out_{m}") for m in models],
        )
        .with_columns(pl.lit(float(horizon_hours)).alias("horizon_hours"))
    )

    shared = work.filter(pl.col("_shared"))
    daily = (
        shared.group_by(["band", "day"])
        .agg(
            pl.len().cast(pl.Int64).alias("n"),
            pl.col("y").sum().round().cast(pl.Int64).alias("n_open"),
            pl.col("w").sum().alias("w"),
            *[(pl.col("w") * (pl.col(f"p_{m}") - pl.col("y")) ** 2).sum().alias(f"brier_{m}")
              for m in models],
            *[(pl.col("w") * _clipped_log_loss(pl.col(f"p_{m}"), pl.col("y"))).sum()
              .alias(f"log_loss_{m}") for m in models],
        )
        .with_columns(pl.lit(float(horizon_hours)).alias("horizon_hours"))
    )

    pr_rows = []
    for band in slices["band"].to_list():
        sub = shared.filter(pl.col("band") == band)
        y = sub["y"].to_numpy()
        w = sub["w"].to_numpy()
        has_both = bool(((y == 1) & (w > 0)).any()) and bool(((y == 0) & (w > 0)).any())
        row = {"band": band}
        for m in models:
            row[f"pr_auc_{m}"] = (
                pr_auc_score(y, sub[f"p_{m}"].to_numpy(), sample_weight=w) if has_both else None
            )
        pr_rows.append(row)
    pr_schema = {"band": pl.Utf8, **{f"pr_auc_{m}": pl.Float64 for m in models}}
    pr = pl.DataFrame(pr_rows, schema=pr_schema)
    slices = slices.join(pr, on="band", how="left")

    daily_order = ["band", "horizon_hours", "day", "n", "n_open", "w"] + \
        [f"brier_{m}" for m in models] + [f"log_loss_{m}" for m in models]
    slice_order = ["band", "horizon_hours", "n_total", "n_shared"] + \
        [f"left_out_{m}" for m in models] + [f"pr_auc_{m}" for m in models]
    daily = daily.select(daily_order).with_columns(
        pl.col("day").cast(pl.Date), pl.col("w").cast(pl.Float64),
        *[pl.col(f"brier_{m}").cast(pl.Float64) for m in models],
        *[pl.col(f"log_loss_{m}").cast(pl.Float64) for m in models],
    ).sort(["band", "day"])
    slices = slices.select(slice_order).sort("band")
    return PairSummary(models=models, weight_col=weight_col, daily=daily, slices=slices)


def combine_summaries(summaries: Sequence[PairSummary]) -> PairSummary:
    """Concatenate summaries from separate band groups or horizons. Each
    (band, horizon_hours) slice may appear once: PR-AUC cannot be merged."""
    if not summaries:
        raise ValueError("combine_summaries needs at least one summary")
    first = summaries[0]
    for s in summaries[1:]:
        if s.models != first.models:
            raise ValueError(f"model lists differ: {first.models} vs {s.models}")
        if s.weight_col != first.weight_col:
            raise ValueError(f"weight columns differ: {first.weight_col!r} vs {s.weight_col!r}")
    slices = pl.concat([s.slices for s in summaries], how="vertical")
    dup = slices.group_by(["band", "horizon_hours"]).len().filter(pl.col("len") > 1)
    if dup.height:
        raise ValueError(f"slices appear in more than one summary: {dup.rows()}")
    daily = pl.concat([s.daily for s in summaries], how="vertical")
    return PairSummary(models=first.models, weight_col=first.weight_col, daily=daily, slices=slices)


# ---------------------------------------------------------------------------
# Day-level bootstrap
# ---------------------------------------------------------------------------

def day_draw_counts(n_days: int, seed: int, n_draws: int) -> np.ndarray:
    """(n_draws, n_days) matrix of how often each day is drawn when n_days
    days are drawn with replacement; equal to resampling days directly."""
    if n_days == 0:
        return np.zeros((n_draws, 0), dtype=np.float64)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n_days, np.full(n_days, 1.0 / n_days), size=n_draws)
    return counts.astype(np.float64)


def relative_change_interval(
    num_by_day: np.ndarray,
    den_by_day: np.ndarray,
    counts: np.ndarray,
    level: float = INTERVAL,
) -> tuple[float, float, float]:
    """(point, ci_low, ci_high) of sum(num)/sum(den) - 1 with a percentile
    bootstrap over days. Three NaNs when there are no days or sum(den) is 0.

    Every draw counts. A draw whose days give the baseline zero loss is +inf
    when the candidate lost anything and 0 when neither did; dropping it
    would condition the interval on drawing a day the baseline erred on. A
    bound that falls among the +inf draws is NaN (undefined)."""
    num = np.asarray(num_by_day, dtype=np.float64)
    den = np.asarray(den_by_day, dtype=np.float64)
    nan3 = (math.nan, math.nan, math.nan)
    if num.size == 0 or den.sum() == 0:
        return nan3
    point = float(num.sum() / den.sum() - 1.0)
    num_d = counts @ num
    den_d = counts @ den
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = num_d / den_d - 1.0
    rel[(den_d == 0) & (num_d == 0)] = 0.0
    finite = np.isfinite(rel)
    if not finite.any():
        return (point, math.nan, math.nan)
    # +inf draws sort last. The same percentile over a 0/1 mask of them is
    # above 0 exactly when a bound interpolates into that block (decided by
    # rank, not by value); stand in for +inf with the largest finite draw so
    # the other bounds stay exact.
    alpha = (1.0 - level) / 2.0
    q = [100.0 * alpha, 100.0 * (1.0 - alpha)]
    filled = np.where(finite, rel, rel[finite].max())
    bounds = np.percentile(filled, q)
    unbounded = np.percentile((~finite).astype(np.float64), q) > 0
    return (point, *(math.nan if u else float(b) for b, u in zip(bounds, unbounded)))


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _num(x) -> float | None:
    if x is None:
        return None
    x = float(x)
    return None if math.isnan(x) else x


def _band_key(band: str) -> int:
    return BAND_ORDER.index(band) if band in BAND_ORDER else len(BAND_ORDER)


def _fmt_h(h) -> str:
    return f"{float(h):g}"


def _scope_name(scope: str, band, horizon_hours) -> str:
    return "overall" if scope == "overall" else f"{band} h={_fmt_h(horizon_hours)}"


def compare_models(
    summary: PairSummary,
    *,
    candidate: str = CANDIDATE,
    baseline: str = BASELINE,
    references: Sequence[str] = REFERENCES,
    seed: int = DEFAULT_SEED,
    n_draws: int = DEFAULT_DRAWS,
    rule: AdoptionRule | None = DEFAULT_RULE,
    label: str = "overall",
) -> ComparisonReport:
    for name in (candidate, baseline):
        if name not in summary.models:
            raise ValueError(f"model {name!r} is not in the summary ({summary.models})")
    refs = tuple(r for r in references if r in summary.models and r not in (candidate, baseline))
    elig_rule = rule if rule is not None else DEFAULT_RULE
    models = summary.models
    daily = summary.daily
    slices = summary.slices

    n_total = int(slices["n_total"].sum()) if slices.height else 0
    n_shared = int(slices["n_shared"].sum()) if slices.height else 0
    shared = {
        "n_total": n_total,
        "n_shared": n_shared,
        "n_left_out": n_total - n_shared,
        "left_out_by_model": {
            m: (int(slices[f"left_out_{m}"].sum()) if slices.height else 0) for m in models
        },
    }

    slice_keys = sorted(
        ((r["band"], float(r["horizon_hours"])) for r in slices.select("band", "horizon_hours").iter_rows(named=True)),
        key=lambda k: (k[1], _band_key(k[0])),
    )
    slice_info = {(r["band"], float(r["horizon_hours"])): r for r in slices.iter_rows(named=True)}
    sum_cols = ["n", "n_open", "w"] + [f"brier_{m}" for m in models] + [f"log_loss_{m}" for m in models]

    scopes: list[tuple[str, object, object, pl.DataFrame, int, dict | None]] = []
    overall_daily = daily.group_by("day").agg([pl.col(c).sum() for c in sum_cols]).sort("day")
    scopes.append(("overall", "all", "all", overall_daily, n_total - n_shared, None))
    for band, h in slice_keys:
        info = slice_info[(band, h)]
        sd = daily.filter((pl.col("band") == band) & (pl.col("horizon_hours") == h)).sort("day")
        scopes.append(("slice", band, h, sd, int(info["n_total"]) - int(info["n_shared"]), info))
    single_slice = slice_info[slice_keys[0]] if len(slice_keys) == 1 else None

    rows: list[dict] = []
    warn_msgs: list[str] = []
    pairs = [(candidate, baseline)] + [(candidate, r) for r in refs]
    for scope, band, h, sd, n_left_out, info in scopes:
        n_days = sd.height
        n_pairs = int(sd["n"].sum()) if n_days else 0
        n_open = int(sd["n_open"].sum()) if n_days else 0
        n_closed = n_pairs - n_open
        eligible = (
            n_pairs >= elig_rule.min_pairs and n_open >= elig_rule.min_open
            and n_closed >= elig_rule.min_closed
        )
        if n_days < MIN_DAYS:
            warn_msgs.append(
                f"{label} {_scope_name(scope, band, h)}: only {n_days} UTC days "
                f"(fewer than {MIN_DAYS}). The interval is unreliable."
            )
        counts = day_draw_counts(n_days, seed, n_draws)
        w_sum = float(sd["w"].sum()) if n_days else 0.0
        common = {
            "n_pairs": n_pairs, "n_open": n_open, "n_closed": n_closed, "n_days": n_days,
            "n_left_out": n_left_out, "eligible": eligible,
        }
        pr_info = info if scope == "slice" else single_slice
        for cand, base in pairs:
            for measure, prefix in (("brier", "brier"), ("log_loss_clipped", "log_loss")):
                num = sd[f"{prefix}_{cand}"].to_numpy() if n_days else np.zeros(0)
                den = sd[f"{prefix}_{base}"].to_numpy() if n_days else np.zeros(0)
                cv = float(num.sum() / w_sum) if w_sum > 0 else None
                bv = float(den.sum() / w_sum) if w_sum > 0 else None
                point, lo, hi = relative_change_interval(num, den, counts)
                rows.append({
                    "scope": scope, "band": band, "horizon_hours": h,
                    "candidate": cand, "baseline": base, "measure": measure,
                    "candidate_value": cv, "baseline_value": bv,
                    "abs_diff": (cv - bv) if cv is not None and bv is not None else None,
                    "rel_change": _num(point), "ci_low": _num(lo), "ci_high": _num(hi),
                    **common,
                })
            if pr_info is not None:
                cv = _num(pr_info[f"pr_auc_{cand}"])
                bv = _num(pr_info[f"pr_auc_{base}"])
                rows.append({
                    "scope": scope, "band": band, "horizon_hours": h,
                    "candidate": cand, "baseline": base, "measure": "pr_auc",
                    "candidate_value": cv, "baseline_value": bv,
                    "abs_diff": (cv - bv) if cv is not None and bv is not None else None,
                    "rel_change": None, "ci_low": None, "ci_high": None,
                    **common,
                })

    if warn_msgs:
        warnings.warn("\n".join(warn_msgs), UserWarning, stacklevel=2)
    adoption = (
        check_adoption_rule(rows, candidate=candidate, baseline=baseline, rule=rule)
        if rule is not None else None
    )
    return ComparisonReport(
        label=label, candidate=candidate, baseline=baseline, references=refs,
        seed=seed, n_draws=n_draws, weight_col=summary.weight_col, shared=shared,
        rows=rows, adoption=adoption, warnings=warn_msgs,
    )


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:+.1f}%"


def check_adoption_rule(
    rows: Sequence[dict], *, candidate: str, baseline: str, rule: AdoptionRule,
) -> dict:
    """Apply cqdx's adoption rule (ADR 0011) to comparison rows. `met` only
    when the overall scope is eligible, is at least min_relative_gain better
    in Brier and clipped log loss with each 95% interval's upper end below
    zero, no eligible band/horizon slice is more than max_brier_worse worse
    in Brier, and at least one slice is eligible. A missing value fails."""
    failures: list[str] = []
    failed_slices: list[dict] = []
    skipped_slices: list[dict] = []

    def pick(scope: str, measure: str) -> list[dict]:
        return [r for r in rows if r["scope"] == scope and r["measure"] == measure
                and r["candidate"] == candidate and r["baseline"] == baseline]

    overall = {m: (pick("overall", m) or [None])[0] for m in ("brier", "log_loss_clipped")}
    ob = overall["brier"]
    if ob is None:
        failures.append(f"overall: no comparison rows for {candidate} vs {baseline}.")
    else:
        if not ob["eligible"]:
            failures.append(
                f"overall: not enough data (pairs {ob['n_pairs']}, open {ob['n_open']}, "
                f"closed {ob['n_closed']}; needs {rule.min_pairs}, {rule.min_open}, "
                f"{rule.min_closed})."
            )
        for measure, name in (("brier", "Brier"), ("log_loss_clipped", "log loss*")):
            r = overall[measure]
            rel = r["rel_change"] if r else None
            if rel is None or rel > -rule.min_relative_gain + _EPS:
                failures.append(
                    f"overall: {name} {_pct(rel)} vs {baseline}, needs at least "
                    f"{rule.min_relative_gain * 100:.1f}% better."
                )
            lo = r["ci_low"] if r else None
            hi = r["ci_high"] if r else None
            if hi is None or hi >= 0:
                failures.append(
                    f"overall: {name} 95% interval [{_pct(lo)}, {_pct(hi)}] does not exclude zero."
                )

    n_eligible = 0
    for r in pick("slice", "brier"):
        if not r["eligible"]:
            skipped_slices.append({
                "band": r["band"], "horizon_hours": r["horizon_hours"],
                "n_pairs": r["n_pairs"], "n_open": r["n_open"], "n_closed": r["n_closed"],
            })
            continue
        n_eligible += 1
        worse = r["abs_diff"]
        if worse is None or worse > rule.max_brier_worse + _EPS:
            shown = "n/a" if worse is None else f"{worse:.4f}"
            failures.append(
                f"{r['band']} h={_fmt_h(r['horizon_hours'])}: Brier {shown} worse than "
                f"{baseline} (limit {rule.max_brier_worse:g})."
            )
            failed_slices.append({
                "band": r["band"], "horizon_hours": r["horizon_hours"], "brier_worse_by": worse,
            })
    if n_eligible == 0:
        failures.append(
            f"no band and horizon slice has enough data to check the "
            f"{rule.max_brier_worse:g} Brier limit."
        )
    return {
        "verdict": "met" if not failures else "not met",
        "failures": failures,
        "failed_slices": failed_slices,
        "skipped_slices": skipped_slices,
        "rule": dataclasses.asdict(rule),
    }


def _ci(r: dict | None) -> str:
    if r is None:
        return "n/a"
    return f"{_pct(r['rel_change'])} [{_pct(r['ci_low'])}, {_pct(r['ci_high'])}]"


def _v(x: float | None, digits: int) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


def format_comparison(report: ComparisonReport) -> str:
    """The printed comparison block (ADR 0011)."""
    c, b = report.candidate, report.baseline
    refs = ", ".join(report.references)
    lines = [
        f"Comparison: {c} vs {b}" + (f" (reference: {refs})" if refs else "")
        + f". Unit: UTC day. {report.n_draws} draws, seed {report.seed}, "
        f"{report.interval * 100:g}% interval.",
    ]
    sh = report.shared
    by_model = ", ".join(f"{m} {n}" for m, n in sh["left_out_by_model"].items() if n)
    lines.append(
        f"Shared cells: {sh['n_shared']} of {sh['n_total']} scored by every model. "
        f"{sh['n_left_out']} left out" + (f" ({by_model})." if by_model else ".")
    )
    if sh["n_shared"] == 0:
        lines.append("No shared cells: every row lacks a prediction from at least one model.")

    def get(scope, band, h, cand, base, measure):
        for r in report.rows:
            if (r["scope"], r["band"], r["horizon_hours"], r["candidate"], r["baseline"],
                    r["measure"]) == (scope, band, h, cand, base, measure):
                return r
        return None

    lines.append(
        f"{'slice':<12} {'pairs':>9} {'open':>8} {'closed':>8} {'days':>5}  "
        f"{'Brier ' + c + '/' + b:<16} {'rel Brier [95% CI]':<25} "
        f"{'rel log loss* [95% CI]':<25} PR-AUC {c}/{b}"
    )
    seen = []
    for r in report.rows:
        key = (r["scope"], r["band"], r["horizon_hours"])
        if r["candidate"] == c and r["baseline"] == b and r["measure"] == "brier" and key not in seen:
            seen.append(key)
    for scope, band, h in seen:
        br = get(scope, band, h, c, b, "brier")
        ll = get(scope, band, h, c, b, "log_loss_clipped")
        pr = get(scope, band, h, c, b, "pr_auc")
        pr_txt = "-"
        if pr is not None and pr["candidate_value"] is not None and pr["baseline_value"] is not None:
            pr_txt = f"{pr['candidate_value']:.3f}/{pr['baseline_value']:.3f}"
        lines.append(
            f"{_scope_name(scope, band, h):<12} {br['n_pairs']:>9} {br['n_open']:>8} "
            f"{br['n_closed']:>8} {br['n_days']:>5}  "
            f"{_v(br['candidate_value'], 4) + '/' + _v(br['baseline_value'], 4):<16} "
            f"{_ci(br):<25} {_ci(ll):<25} {pr_txt}"
        )
    for ref in report.references:
        br = get("overall", "all", "all", c, ref, "brier")
        ll = get("overall", "all", "all", c, ref, "log_loss_clipped")
        lines.append(f"Reference {c} vs {ref}, overall: Brier {_ci(br)}, log loss* {_ci(ll)}.")
    lo, hi = LOG_LOSS_CLIP
    lines.append(
        f"* Log loss here is clipped to [{lo:g}, {hi:g}]. headline_table.csv keeps its own log loss."
    )
    skipped = [
        r for r in report.rows
        if r["scope"] == "slice" and r["candidate"] == c and r["baseline"] == b
        and r["measure"] == "brier" and not r["eligible"]
    ]
    if skipped:
        rule = (report.adoption or {}).get("rule") or dataclasses.asdict(DEFAULT_RULE)
        lines.append(
            f"Skipped (fewer than {rule['min_pairs']} pairs, {rule['min_open']} open or "
            f"{rule['min_closed']} closed): " + "; ".join(
                f"{r['band']} h={_fmt_h(r['horizon_hours'])} (pairs {r['n_pairs']}, "
                f"open {r['n_open']}, closed {r['n_closed']})" for r in skipped
            ) + "."
        )
    for msg in report.warnings:
        lines.append(f"Warning: {msg}")
    if report.adoption is None:
        lines.append("Adoption rule: checked on the overall slice only.")
    else:
        lines.append(f"Adoption rule ({c} vs {b}): {report.adoption['verdict']}.")
        for f in report.adoption["failures"]:
            lines.append(f"  - {f}")
    return "\n".join(lines)


def _json_safe(obj):
    if isinstance(obj, float):
        return None if math.isnan(obj) or math.isinf(obj) else obj
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def _csv_cell(key: str, value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if key == "horizon_hours" and isinstance(value, float):
        return _fmt_h(value)
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.6f}"
    return str(value)


def _atomic_write(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def write_comparison(report: ComparisonReport, out_dir: Path) -> tuple[Path, Path]:
    """Write comparison_table.csv and comparison.json into out_dir,
    overwriting earlier files (unlike headline_table.csv, which appends)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(COLUMNS)
    for r in report.rows:
        writer.writerow([_csv_cell(k, r.get(k)) for k in COLUMNS])
    csv_path = out_dir / CSV_NAME
    json_path = out_dir / JSON_NAME
    _atomic_write(csv_path, buf.getvalue())
    _atomic_write(json_path, json.dumps(report.to_json_dict(), indent=2, allow_nan=False) + "\n")
    return csv_path, json_path
