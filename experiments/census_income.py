from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from folktables import ACSDataSource, ACSIncome
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

from labellag import ATC, CBPE, ConstantBaseline, ImportanceWeighting
from labellag.drift import domain_classifier_auc

ROOT = Path(__file__).resolve().parents[1]
DATA, RESULTS = ROOT / "data" / "census", ROOT / "results"
SOURCE = "CA"
TARGETS = ["TX", "NY", "FL", "IL", "PA", "OH", "GA", "MI", "WA", "AZ", "MA", "CO", "MS", "WV", "SD"]
MAX_ROWS = 40000


def load(state: str, source: ACSDataSource):
    X, y, _ = ACSIncome.df_to_numpy(source.get_data(states=[state], download=True))
    if len(y) > MAX_ROWS:
        idx = np.random.default_rng(0).choice(len(y), MAX_ROWS, replace=False)
        X, y = X[idx], y[idx]
    return X.astype(float), y.astype(int)


def main() -> None:
    source = ACSDataSource(survey_year="2018", horizon="1-Year", survey="person", root_dir=str(DATA))
    X_ca, y_ca = load(SOURCE, source)
    X_tr, X_ref, y_tr, y_ref = train_test_split(X_ca, y_ca, test_size=0.4, random_state=0, stratify=y_ca)
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(X_tr, y_tr)
    p_ref = model.predict_proba(X_ref)[:, 1]
    ests = [e.fit(X_ref, y_ref, p_ref) for e in (ConstantBaseline(), CBPE(), ATC(), ImportanceWeighting(random_state=0))]
    rows = []
    for state in TARGETS:
        X, y = load(state, source)
        p = model.predict_proba(X)[:, 1]
        row = {"state": state, "people": len(y), "actual": float(np.mean((p >= 0.5) == y))}
        row.update({e.name: e.estimate(X, p) for e in ests})
        row["domain_auc"] = domain_classifier_auc(X_ref, X, random_state=0)
        rows.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "census_income_states.csv", index=False)
    print("MAE vs actual (points):", {m: round((df[m] - df["actual"]).abs().mean() * 100, 2) for m in ("constant", "cbpe", "atc", "importance")})
    print("actual accuracy range:", round(df["actual"].min(), 4), "-", round(df["actual"].max(), 4))


if __name__ == "__main__":
    main()
