from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent / "nyc_green_taxi"))
from data import load_month, periods  # noqa: E402

from labellag import ATC, CBPE, ConstantBaseline, ImportanceWeighting  # noqa: E402
from labellag.drift import domain_classifier_auc  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
TRAIN, REFERENCE, PRODUCTION = periods("2019-01", "2019-03"), periods("2019-04", "2019-06"), periods("2019-07", "2021-12")
ROWS = 30000
REGIMES = {"all": ("2019-07", "2021-12"), "before_shock": ("2019-07", "2020-02"), "shock_2020": ("2020-03", "2020-06"), "recovery": ("2020-07", "2021-12")}
MODELS = {
    "gradient_boosting": lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0),
    "logistic_regression": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000)),
    "random_forest": lambda: make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(n_estimators=200, max_depth=14, min_samples_leaf=20, n_jobs=-1, random_state=0)),
}
SETTINGS = [
    ("nyc_green", "green", "binary", list(MODELS)),
    ("nyc_yellow", "yellow", "binary", list(MODELS)),
    ("nyc_green", "green", "multiclass", ["gradient_boosting"]),
]


def stack(fleet: str, target: str, months: list[str], rows: int):
    parts = [load_month(m, max_rows=rows, seed=i, fleet=fleet, target=target) for i, m in enumerate(months)]
    return pd.concat([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def scores(model, X, target):
    proba = model.predict_proba(X)
    return proba[:, 1] if target == "binary" else proba


def main() -> None:
    rows = []
    for dataset, fleet, target, model_names in SETTINGS:
        t0 = time.time()
        X_tr, y_tr = stack(fleet, target, TRAIN, ROWS * 2)
        X_ref, y_ref = stack(fleet, target, REFERENCE, ROWS)
        prod = {m: load_month(m, max_rows=ROWS, fleet=fleet, target=target) for m in PRODUCTION}
        fitted = {}
        for name in model_names:
            model = MODELS[name]().fit(X_tr, y_tr)
            p_ref = scores(model, X_ref, target)
            ests = [ConstantBaseline(), CBPE(), ATC(), ImportanceWeighting(random_state=0)]
            fitted[name] = (model, [e.fit(X_ref.to_numpy(), y_ref, p_ref) for e in ests])
        weighter = fitted[model_names[0]][1][3]
        for month, (X, y) in prod.items():
            weights = weighter.density_weights(X.to_numpy())
            auc = domain_classifier_auc(X_ref.to_numpy(), X.to_numpy(), random_state=0)
            for name, (model, ests) in fitted.items():
                p = scores(model, X, target)
                pred = (p >= 0.5).astype(int) if target == "binary" else p.argmax(1)
                row = {"dataset": dataset, "task": target, "model": name, "month": month, "actual": float(np.mean(pred == y)), "domain_auc": auc}
                for e in ests:
                    row[e.name] = e.estimate_from_weights(weights) if e.name == "importance" else e.estimate(X.to_numpy(), p)
                rows.append(row)
        print(f"{dataset}/{target}: {len(model_names)} models x {len(PRODUCTION)} months in {time.time() - t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "robustness.csv", index=False)
    summary = []
    for (dataset, task, model), g in df.groupby(["dataset", "task", "model"], sort=False):
        for regime, (a, b) in REGIMES.items():
            part = g[(g["month"] >= a) & (g["month"] <= b)]
            summary.append({"dataset": dataset, "task": task, "model": model, "regime": regime, **{m: round((part[m] - part["actual"]).abs().mean() * 100, 2) for m in ("constant", "cbpe", "atc", "importance")}})
    out = pd.DataFrame(summary)
    out.to_csv(RESULTS / "robustness_summary.csv", index=False)
    print(out[out["regime"] == "all"].to_string(index=False))


if __name__ == "__main__":
    main()
