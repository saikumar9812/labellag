from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import FEATURES, load_month, periods  # noqa: E402

from labellag import ATC, CBPE, ConstantBaseline, ImportanceWeighting
from labellag.drift import domain_classifier_auc, psi

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
TRAIN = periods("2019-01", "2019-03")
REFERENCE = periods("2019-04", "2019-06")
PRODUCTION = periods("2019-07", "2021-12")
ROWS_PER_MONTH = 30000


def stack(months: list[str], rows: int) -> tuple[pd.DataFrame, np.ndarray]:
    parts = [load_month(m, max_rows=rows, seed=i) for i, m in enumerate(months)]
    return pd.concat([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def main() -> None:
    X_train, y_train = stack(TRAIN, ROWS_PER_MONTH * 2)
    X_ref, y_ref = stack(REFERENCE, ROWS_PER_MONTH)
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(X_train, y_train)
    p_ref = model.predict_proba(X_ref)[:, 1]
    estimators = [ConstantBaseline(), CBPE(), ATC(), ImportanceWeighting(random_state=0)]
    for est in estimators:
        est.fit(X_ref.to_numpy(), y_ref, p_ref)

    rows = []
    for month in PRODUCTION:
        X, y = load_month(month, max_rows=ROWS_PER_MONTH)
        p = model.predict_proba(X)[:, 1]
        row = {"month": month, "n": len(y), "actual": float(np.mean((p >= 0.5) == y))}
        row |= {est.name: est.estimate(X.to_numpy(), p) for est in estimators}
        row["domain_auc"] = domain_classifier_auc(X_ref.to_numpy(), X.to_numpy(), random_state=0)
        row["max_psi"] = max(psi(X_ref[f].fillna(-1), X[f].fillna(-1)) for f in FEATURES)
        rows.append(row)
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}, flush=True)

    RESULTS_DIR.mkdir(exist_ok=True)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "backtest_nyc_green_taxi.csv", index=False)
    mae = {e.name: float((out[e.name] - out["actual"]).abs().mean()) for e in estimators}
    print("MAE vs actual accuracy:", {k: round(v, 4) for k, v in mae.items()})


if __name__ == "__main__":
    main()
