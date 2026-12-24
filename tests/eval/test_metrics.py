import numpy as np
import pytest

from propagation.eval.metrics import brier_score, log_loss_score, reliability_bins, pr_auc_score


def test_brier_score_perfect_predictions():
    y_true = np.array([1.0, 0.0, 1.0, 0.0])
    y_prob = np.array([1.0, 0.0, 1.0, 0.0])
    assert brier_score(y_true, y_prob) == pytest.approx(0.0)


def test_brier_score_known_value():
    y_true = np.array([1.0, 0.0])
    y_prob = np.array([0.8, 0.3])
    expected = ((0.8 - 1.0) ** 2 + (0.3 - 0.0) ** 2) / 2
    assert brier_score(y_true, y_prob) == pytest.approx(expected)


def test_log_loss_perfect_predictions_near_zero():
    y_true = np.array([1.0, 0.0])
    y_prob = np.array([0.999999999999, 1e-12])
    assert log_loss_score(y_true, y_prob) < 1e-6


def test_log_loss_known_value():
    y_true = np.array([1.0])
    y_prob = np.array([0.5])
    assert log_loss_score(y_true, y_prob) == pytest.approx(-np.log(0.5))


def test_reliability_bins_shape_and_calibration():
    y_true = np.array([1, 1, 0, 0, 1, 0, 1, 0, 1, 0], dtype=float)
    y_prob = np.array([0.9, 0.9, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.5, 0.5], dtype=float)
    bins = reliability_bins(y_true, y_prob, n_bins=10)
    assert len(bins) == 10
    high_bin = [b for b in bins if b["n"] and b["lo"] >= 0.8][0]
    assert high_bin["observed_rate"] == pytest.approx(0.5)


def test_pr_auc_perfect_classifier_scores_1():
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9])
    assert pr_auc_score(y_true, y_prob) == pytest.approx(1.0)


def test_pr_auc_random_classifier_scores_near_base_rate():
    rng = np.random.default_rng(0)
    y_true = (rng.uniform(size=5000) < 0.3).astype(float)
    y_prob = rng.uniform(size=5000)  # uninformative
    assert pr_auc_score(y_true, y_prob) == pytest.approx(0.3, abs=0.05)


def _pr_auc_fixture(n=400, seed=3):
    rng = np.random.default_rng(seed)
    y_true = (rng.uniform(size=n) < 0.35).astype(float)
    y_prob = np.clip(0.5 * y_true + rng.uniform(size=n) * 0.7, 0.0, 1.0)
    return y_true, y_prob


def test_pr_auc_unit_weights_equal_unweighted():
    y_true, y_prob = _pr_auc_fixture()
    assert pr_auc_score(y_true, y_prob, sample_weight=np.ones(len(y_true))) == pytest.approx(
        pr_auc_score(y_true, y_prob), rel=1e-12
    )


def test_pr_auc_integer_weights_equal_row_replication():
    y_true, y_prob = _pr_auc_fixture()
    weights = np.resize(np.array([1, 3, 2, 1]), len(y_true))
    weighted = pr_auc_score(y_true, y_prob, sample_weight=weights.astype(float))
    replicated = pr_auc_score(np.repeat(y_true, weights), np.repeat(y_prob, weights))
    assert weighted == pytest.approx(replicated, rel=1e-12)


def test_pr_auc_zero_weight_equals_dropping_the_row():
    y_true, y_prob = _pr_auc_fixture()
    weights = np.ones(len(y_true))
    weights[7] = 0.0
    dropped = pr_auc_score(np.delete(y_true, 7), np.delete(y_prob, 7))
    assert pr_auc_score(y_true, y_prob, sample_weight=weights) == pytest.approx(dropped, rel=1e-12)
