from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict


def psi(reference, current, bins: int = 10, eps: float = 1e-4) -> float:
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.histogram(reference, edges)[0] / len(reference) + eps
    cur_share = np.histogram(current, edges)[0] / len(current) + eps
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def domain_classifier_auc(X_ref, X_cur, max_rows: int = 20000, random_state: int | None = None) -> float:
    """Cross-validated AUC of a classifier separating reference from current rows (0.5 = no drift)."""
    rng = np.random.default_rng(random_state)
    X_ref, X_cur = np.asarray(X_ref, dtype=float), np.asarray(X_cur, dtype=float)
    X_ref = X_ref[rng.choice(len(X_ref), size=min(len(X_ref), max_rows), replace=False)]
    X_cur = X_cur[rng.choice(len(X_cur), size=min(len(X_cur), max_rows), replace=False)]
    X = np.vstack([X_ref, X_cur])
    domain = np.r_[np.zeros(len(X_ref)), np.ones(len(X_cur))]
    clf = HistGradientBoostingClassifier(max_iter=100, random_state=random_state)
    p = cross_val_predict(clf, X, domain, cv=5, method="predict_proba")[:, 1]
    return float(roc_auc_score(domain, p))
