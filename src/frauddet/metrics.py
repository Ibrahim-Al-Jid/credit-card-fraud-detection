"""Evaluation for rare-event detection: PR-AUC, alert-budget recall and money saved."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def recall_at_alert_rate(y, score, rate: float) -> float:
    """Share of all frauds caught if analysts review only the top `rate` of transactions."""
    k = max(1, int(round(len(y) * rate)))
    top = np.argsort(-score, kind="stable")[:k]
    return float(np.asarray(y)[top].sum() / max(np.sum(y), 1))


def precision_at_alert_rate(y, score, rate: float) -> float:
    k = max(1, int(round(len(y) * rate)))
    top = np.argsort(-score, kind="stable")[:k]
    return float(np.asarray(y)[top].mean())


def recall_at_precision(y, score, min_precision: float) -> float:
    """Highest recall reachable while keeping precision at or above `min_precision`."""
    p, r, _ = precision_recall_curve(y, score)
    ok = p >= min_precision
    return float(r[ok].max()) if ok.any() else 0.0


def net_savings(y, amount, flagged, review_cost: float) -> float:
    """Money saved by acting on `flagged`: fraud amount stopped, minus the cost of reviewing every flag.

    Reviewing a genuine transaction costs `review_cost`; stopping a fraud saves its full amount.
    Doing nothing saves 0.
    """
    y, amount, flagged = np.asarray(y).astype(bool), np.asarray(amount), np.asarray(flagged).astype(bool)
    return float(amount[y & flagged].sum() - review_cost * flagged.sum())


def best_cost_threshold(y, amount, score, review_cost: float) -> tuple[float, float]:
    """Score threshold with the highest net savings. Returns (threshold, savings)."""
    order = np.argsort(-score, kind="stable")
    ys, am = np.asarray(y).astype(bool)[order], np.asarray(amount)[order]
    gain = np.where(ys, am, 0.0) - review_cost
    cum = np.cumsum(gain)
    k = int(np.argmax(cum))
    if cum[k] <= 0:
        return float("inf"), 0.0
    return float(np.asarray(score)[order][k]), float(cum[k])


def summarize(y, score) -> dict:
    return {
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "recall@0.1%": recall_at_alert_rate(y, score, 0.001),
        "recall@0.5%": recall_at_alert_rate(y, score, 0.005),
        "precision@0.5%": precision_at_alert_rate(y, score, 0.005),
        "recall@precision>=0.8": recall_at_precision(y, score, 0.8),
    }


def bootstrap_ci(y, score, fn, n_boot: int = 500, seed: int = 0) -> tuple[float, float]:
    """95% CI of fn(y, score) by resampling transactions. Skips draws with no fraud."""
    y, score = np.asarray(y), np.asarray(score)
    rng = np.random.default_rng(seed)
    vals = []
    while len(vals) < n_boot:
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        vals.append(fn(y[idx], score[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_bootstrap_diff(y, score_a, score_b, fn, n_boot: int = 500, seed: int = 0) -> tuple[float, float, float]:
    """fn(a) - fn(b) on the same resampled transactions. Returns (observed diff, CI low, CI high)."""
    y, a, b = np.asarray(y), np.asarray(score_a), np.asarray(score_b)
    rng = np.random.default_rng(seed)
    diffs = []
    while len(diffs) < n_boot:
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        diffs.append(fn(y[idx], a[idx]) - fn(y[idx], b[idx]))
    return float(fn(y, a) - fn(y, b)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
