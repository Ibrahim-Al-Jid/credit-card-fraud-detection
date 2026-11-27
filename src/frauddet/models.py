"""Detectors. All return a score where higher means more suspicious."""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class IsolationForestDetector:
    """Unsupervised: fitted on all training transactions without looking at the labels."""

    name = "IsolationForest"

    def __init__(self, n_estimators: int = 300, seed: int = 0):
        self.model = make_pipeline(
            StandardScaler(), IsolationForest(n_estimators=n_estimators, random_state=seed, n_jobs=-1))

    def fit(self, X, y=None):
        self.model.fit(X)
        return self

    def score(self, X) -> np.ndarray:
        return -self.model.score_samples(X)


class PCAReconstruction:
    """Semi-supervised: learn what normal looks like (PCA fitted on genuine transactions only),
    then score by how badly a transaction is reconstructed from the main components."""

    name = "PCA-reconstruction"

    def __init__(self, n_components: int = 10):
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=n_components, random_state=0)

    def fit(self, X, y):
        Z = self.scaler.fit_transform(X[np.asarray(y) == 0])
        self.pca.fit(Z)
        return self

    def score(self, X) -> np.ndarray:
        Z = self.scaler.transform(X)
        R = self.pca.inverse_transform(self.pca.transform(Z))
        return ((Z - R) ** 2).sum(axis=1)


class LogisticDetector:
    name = "LogisticRegression"

    def __init__(self, C: float = 0.1):
        self.model = make_pipeline(
            StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=2000))

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def score(self, X) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]


class LightGBMDetector:
    name = "LightGBM"

    def __init__(self, **params):
        import lightgbm as lgb

        defaults = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                        scale_pos_weight=1.0, random_state=0, n_jobs=-1, verbose=-1)
        defaults.update(params)
        self.model = lgb.LGBMClassifier(**defaults)

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def score(self, X) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]
