import numpy as np
import pandas as pd
import pytest

from frauddet.data import chronological_split, make_features
from frauddet.metrics import (best_cost_threshold, net_savings, paired_bootstrap_diff,
                              precision_at_alert_rate, recall_at_alert_rate, recall_at_precision, summarize)
from frauddet.models import IsolationForestDetector, LogisticDetector, PCAReconstruction


def toy(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    cols = {f"V{i}": rng.normal(size=n) for i in range(1, 29)}
    y = (rng.random(n) < 0.02).astype(int)
    for i in range(1, 7):  # fraud is shifted on six features
        cols[f"V{i}"] = cols[f"V{i}"] + 4 * y
    df = pd.DataFrame(cols)
    df["Amount"] = rng.gamma(2, 40, n)
    df["Time"] = np.sort(rng.uniform(0, 172800, n))
    df["Class"] = y
    return df


def test_split_is_chronological_and_complete():
    df = toy()
    s = chronological_split(df)
    assert len(s.train) + len(s.val) + len(s.test) == len(df)
    assert s.train["Time"].max() <= s.val["Time"].min()
    assert s.val["Time"].max() <= s.test["Time"].min()
    assert len(s.train) == int(len(df) * 0.6)


def test_features_exclude_raw_time_and_are_finite():
    X = make_features(toy())
    assert "Time" not in X.columns and "Amount" not in X.columns
    assert np.isfinite(X.to_numpy()).all()
    assert X.shape[1] == 28 + 3


def test_alert_rate_metrics_by_hand():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    assert recall_at_alert_rate(y, s, 0.2) == 0.5  # top 2 contains one of two frauds
    assert precision_at_alert_rate(y, s, 0.3) == pytest.approx(2 / 3)
    assert recall_at_precision(y, s, 0.99) == 0.5  # only the first item has precision 1


def test_net_savings_and_best_threshold():
    y = np.array([1, 0, 1, 0])
    amount = np.array([100.0, 50.0, 3.0, 20.0])
    assert net_savings(y, amount, np.array([1, 1, 0, 0]), review_cost=5) == 100 - 10
    score = np.array([0.9, 0.8, 0.7, 0.1])
    thr, sav = best_cost_threshold(y, amount, score, review_cost=5)
    assert thr == 0.9 and sav == 95.0  # flagging the 3.0 fraud (cost 5) would lose money


def test_best_threshold_flags_nothing_when_unprofitable():
    thr, sav = best_cost_threshold(np.array([0, 0]), np.array([10.0, 10.0]), np.array([0.5, 0.4]), 5.0)
    assert thr == float("inf") and sav == 0.0


def test_supervised_and_unsupervised_detectors_find_shifted_fraud():
    df = toy()
    X, y = make_features(df), df["Class"].to_numpy()
    for model, needs_y in ((LogisticDetector(), True), (PCAReconstruction(5), True), (IsolationForestDetector(50), False)):
        m = model.fit(X, y) if needs_y else model.fit(X)
        s = summarize(y, m.score(X))
        assert s["roc_auc"] > 0.8, model.name


def test_paired_bootstrap_detects_better_model():
    rng = np.random.default_rng(0)
    y = (rng.random(4000) < 0.05).astype(int)
    good = y + rng.normal(0, 0.3, 4000)
    bad = rng.normal(size=4000)
    from sklearn.metrics import average_precision_score
    d, lo, hi = paired_bootstrap_diff(y, good, bad, average_precision_score, n_boot=100)
    assert lo > 0 and d > 0
