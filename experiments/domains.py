from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier

from labellag import ATC, CBPE, ConstantBaseline, ImportanceWeighting
from labellag.drift import domain_classifier_auc

ROOT = Path(__file__).resolve().parents[1]
CACHE, RESULTS = ROOT / "data" / "openml", ROOT / "results"


def electricity():
    df = fetch_openml(name="electricity", version=1, as_frame=True, data_home=str(CACHE), parser="auto").frame.reset_index(drop=True)
    y = (df["class"].astype(str) == "UP").astype(int).to_numpy()
    X = df.drop(columns=["class", "date"]).astype(float)
    blocks = np.array_split(np.arange(len(df)), 33)
    return X, y, [b for b in blocks], [f"block {i + 1:02d}" for i in range(33)]


def bike_sharing():
    df = fetch_openml(name="Bike_Sharing_Demand", version=2, as_frame=True, data_home=str(CACHE), parser="auto").frame.reset_index(drop=True)
    target = "count" if "count" in df else df.columns[-1]
    month_id = (df["year"].astype(int) * 12 + df["month"].astype(int)).to_numpy()
    first = month_id.min()
    threshold = df.loc[month_id < first + 3, target].median()
    y = (df[target] > threshold).astype(int).to_numpy()
    X = df.drop(columns=[target]).apply(lambda c: c.astype("category").cat.codes if c.dtype.name in ("category", "object") else c).astype(float)
    groups = [np.where(month_id == m)[0] for m in sorted(set(month_id))]
    return X, y, groups, [f"month {i + 1:02d}" for i in range(len(groups))]


def backtest(name, X, y, groups, labels):
    train = np.concatenate(groups[:3])
    ref = np.concatenate(groups[3:6])
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(X.iloc[train], y[train])
    p_ref = model.predict_proba(X.iloc[ref])[:, 1]
    ests = [e.fit(X.iloc[ref].to_numpy(), y[ref], p_ref) for e in (ConstantBaseline(), CBPE(), ATC(), ImportanceWeighting(random_state=0))]
    rows = []
    for g, label in zip(groups[6:], labels[6:]):
        p = model.predict_proba(X.iloc[g])[:, 1]
        row = {"domain": name, "period": label, "n": len(g), "actual": float(np.mean((p >= 0.5) == y[g]))}
        row.update({e.name: e.estimate(X.iloc[g].to_numpy(), p) for e in ests})
        row["domain_auc"] = domain_classifier_auc(X.iloc[ref].to_numpy(), X.iloc[g].to_numpy(), random_state=0)
        rows.append(row)
    return rows


def main() -> None:
    rows = []
    for name, loader in (("electricity_nsw", electricity), ("bike_sharing_dc", bike_sharing)):
        rows += backtest(name, *loader())
        print(f"done {name}", flush=True)
    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "domains.csv", index=False)
    summary = df.groupby("domain").apply(lambda g: pd.Series({m: round((g[m] - g["actual"]).abs().mean() * 100, 2) for m in ("constant", "cbpe", "atc", "importance")} | {"periods": len(g), "actual_range": f"{g['actual'].min():.3f}-{g['actual'].max():.3f}"}), include_groups=False)
    summary.to_csv(RESULTS / "domains_summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
