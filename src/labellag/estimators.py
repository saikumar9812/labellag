from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import cross_val_predict


def _correct(proba: np.ndarray, y: np.ndarray, threshold: float) -> np.ndarray:
    return ((np.asarray(proba) >= threshold).astype(int) == np.asarray(y)).astype(float)


def _confidence(proba: np.ndarray) -> np.ndarray:
    proba = np.asarray(proba)
    return np.maximum(proba, 1.0 - proba)


class ConstantBaseline:
    name = "constant"

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def fit(self, X_ref, y_ref, proba_ref) -> "ConstantBaseline":
        self.accuracy_ = float(_correct(proba_ref, y_ref, self.threshold).mean())
        return self

    def estimate(self, X_cur, proba_cur) -> float:
        return self.accuracy_


class CBPE:
    name = "cbpe"

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def fit(self, X_ref, y_ref, proba_ref) -> "CBPE":
        self.calibrator_ = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self.calibrator_.fit(np.asarray(proba_ref), np.asarray(y_ref))
        return self

    def estimate(self, X_cur, proba_cur) -> float:
        p = self.calibrator_.predict(np.asarray(proba_cur))
        predicted_positive = np.asarray(proba_cur) >= self.threshold
        return float(np.mean(np.where(predicted_positive, p, 1.0 - p)))


class ATC:
    """Average Thresholded Confidence (Garg et al., ICLR 2022)."""

    name = "atc"

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def fit(self, X_ref, y_ref, proba_ref) -> "ATC":
        accuracy = _correct(proba_ref, y_ref, self.threshold).mean()
        self.t_ = float(np.quantile(_confidence(proba_ref), 1.0 - accuracy))
        return self

    def estimate(self, X_cur, proba_cur) -> float:
        return float(np.mean(_confidence(proba_cur) > self.t_))


class ImportanceWeighting:
    name = "importance"

    def __init__(
        self,
        threshold: float = 0.5,
        max_rows: int = 20000,
        clip: float = 50.0,
        random_state: int | None = None,
    ):
        self.threshold = threshold
        self.max_rows = max_rows
        self.clip = clip
        self.random_state = random_state

    def _subsample(self, rng, n: int) -> np.ndarray:
        return np.sort(rng.choice(n, size=min(n, self.max_rows), replace=False))

    def fit(self, X_ref, y_ref, proba_ref) -> "ImportanceWeighting":
        rng = np.random.default_rng(self.random_state)
        idx = self._subsample(rng, len(y_ref))
        self.X_ref_ = np.asarray(X_ref, dtype=float)[idx]
        self.correct_ref_ = _correct(np.asarray(proba_ref)[idx], np.asarray(y_ref)[idx], self.threshold)
        return self

    def estimate(self, X_cur, proba_cur) -> float:
        rng = np.random.default_rng(self.random_state)
        X_cur = np.asarray(X_cur, dtype=float)
        X_cur = X_cur[self._subsample(rng, len(X_cur))]
        n_ref, n_cur = len(self.X_ref_), len(X_cur)
        X = np.vstack([self.X_ref_, X_cur])
        domain = np.r_[np.zeros(n_ref), np.ones(n_cur)]
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=self.random_state)
        p = cross_val_predict(clf, X, domain, cv=5, method="predict_proba")[:n_ref, 1]
        p = np.clip(p, 1e-4, 1 - 1e-4)
        w = np.clip(p / (1.0 - p) * (n_ref / n_cur), 0.0, self.clip)
        return float(np.sum(w * self.correct_ref_) / np.sum(w))
