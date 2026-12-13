import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from labellag import ATC, CBPE, ConstantBaseline, ImportanceWeighting
from labellag.drift import domain_classifier_auc, psi


def _sample(rng, n, loc=(0.0, 0.0), scale=1.0):
    X = rng.normal(loc=loc, scale=scale, size=(n, 2))
    logits = 2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.5
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-logits))).astype(int)
    return X, y


@pytest.fixture(scope="module")
def setup():
    rng = np.random.default_rng(7)
    X_tr, y_tr = _sample(rng, 20000)
    model = LogisticRegression().fit(X_tr, y_tr)
    X_ref, y_ref = _sample(rng, 20000)
    # current traffic concentrates near the decision boundary, so true accuracy drops
    X_cur, y_cur = _sample(rng, 20000, loc=(-0.25, 0.0), scale=0.5)
    p_ref = model.predict_proba(X_ref)[:, 1]
    p_cur = model.predict_proba(X_cur)[:, 1]
    actual = float(np.mean((p_cur >= 0.5) == y_cur))
    return X_ref, y_ref, p_ref, X_cur, p_cur, actual


def test_shift_changes_accuracy(setup):
    X_ref, y_ref, p_ref, _, _, actual = setup
    ref_acc = float(np.mean((p_ref >= 0.5) == y_ref))
    assert abs(ref_acc - actual) > 0.04


@pytest.mark.parametrize("estimator", [CBPE(), ImportanceWeighting(random_state=0)])
def test_estimators_track_covariate_shift(setup, estimator):
    X_ref, y_ref, p_ref, X_cur, p_cur, actual = setup
    estimate = estimator.fit(X_ref, y_ref, p_ref).estimate(X_cur, p_cur)
    assert abs(estimate - actual) < 0.02


def test_atc_detects_drop_but_overshoots(setup):
    X_ref, y_ref, p_ref, X_cur, p_cur, actual = setup
    ref_acc = float(np.mean((p_ref >= 0.5) == y_ref))
    estimate = ATC().fit(X_ref, y_ref, p_ref).estimate(X_cur, p_cur)
    assert estimate < actual < ref_acc


def test_constant_baseline_misses_shift(setup):
    X_ref, y_ref, p_ref, X_cur, p_cur, actual = setup
    estimate = ConstantBaseline().fit(X_ref, y_ref, p_ref).estimate(X_cur, p_cur)
    assert abs(estimate - actual) > 0.04


def test_psi_detects_shift():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=10000)
    assert psi(ref, rng.normal(size=10000)) < 0.02
    assert psi(ref, rng.normal(loc=1.0, size=10000)) > 0.2


def test_domain_auc_detects_shift():
    rng = np.random.default_rng(2)
    ref = rng.normal(size=(4000, 2))
    assert domain_classifier_auc(ref, rng.normal(size=(4000, 2)), random_state=0) < 0.56
    assert domain_classifier_auc(ref, rng.normal(loc=1.0, size=(4000, 2)), random_state=0) > 0.75


def test_multiclass_estimators_track_covariate_shift():
    rng = np.random.default_rng(11)
    W = np.array([[2.0, -1.0], [-1.5, 2.0], [-0.5, -1.0]])

    def draw(n, loc=(0.0, 0.0), scale=1.0):
        X = rng.normal(loc=loc, scale=scale, size=(n, 2))
        logits = X @ W.T
        P = np.exp(logits - logits.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        y = np.array([rng.choice(3, p=row) for row in P])
        return X, y

    X_tr, y_tr = draw(20000)
    model = LogisticRegression().fit(X_tr, y_tr)
    X_ref, y_ref = draw(20000)
    X_cur, y_cur = draw(20000, loc=(0.3, 0.3), scale=0.5)
    P_ref, P_cur = model.predict_proba(X_ref), model.predict_proba(X_cur)
    actual = float(np.mean(P_cur.argmax(1) == y_cur))
    ref_acc = float(np.mean(P_ref.argmax(1) == y_ref))
    assert abs(ref_acc - actual) > 0.04
    for est in (CBPE(), ImportanceWeighting(random_state=0)):
        assert abs(est.fit(X_ref, y_ref, P_ref).estimate(X_cur, P_cur) - actual) < 0.02
