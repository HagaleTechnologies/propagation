import numpy as np

from sklearn.metrics import average_precision_score


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(np.mean((y_prob - y_true) ** 2))


def log_loss_score(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(y_prob, eps, 1 - eps)
    return float(-np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p)))


def reliability_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> list[dict]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(y_prob, edges[1:-1], right=True), 0, n_bins - 1)
    bins = []
    for b in range(n_bins):
        mask = bin_idx == b
        n = int(mask.sum())
        bins.append({
            "bin": b,
            "lo": float(edges[b]),
            "hi": float(edges[b + 1]),
            "n": n,
            "mean_predicted": float(y_prob[mask].mean()) if n else None,
            "observed_rate": float(y_true[mask].mean()) if n else None,
        })
    return bins


def pr_auc_score(
    y_true: np.ndarray, y_prob: np.ndarray, sample_weight: np.ndarray | None = None,
) -> float:
    """Average precision; `sample_weight` weighs rows the same way a
    row-replicated array would (integer weight k == k copies of the row)."""
    return float(average_precision_score(y_true, y_prob, sample_weight=sample_weight))
