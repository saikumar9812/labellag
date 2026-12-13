from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent / "nyc_green_taxi"))
from data import load_month, periods  # noqa: E402

from labellag import ATC, CBPE, ImportanceWeighting  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
SLO = 0.70
LABEL_LAG_DAYS = 30


def load_with_dates(month: str):
    import pyarrow.parquet as pq

    from data import download

    raw = pq.read_table(download(month), columns=["lpep_pickup_datetime"]).to_pandas()
    X, y = load_month(month)
    return X, y, pd.to_datetime(raw.loc[X.index, "lpep_pickup_datetime"]).to_numpy()


def main() -> None:
    def stack(months, rows):
        parts = [load_month(m, max_rows=rows, seed=i) for i, m in enumerate(months)]
        return pd.concat([p[0] for p in parts]), np.concatenate([p[1] for p in parts])

    X_tr, y_tr = stack(periods("2019-01", "2019-03"), 60000)
    X_ref, y_ref = stack(periods("2019-04", "2019-06"), 30000)
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(X_tr, y_tr)
    p_ref = model.predict_proba(X_ref)[:, 1]
    ests = [e.fit(X_ref.to_numpy(), y_ref, p_ref) for e in (CBPE(), ATC(), ImportanceWeighting(random_state=0))]

    weekly, monthly = [], []
    for month in periods("2020-01", "2020-06"):
        X, y, ts = load_with_dates(month)
        p = model.predict_proba(X)[:, 1]
        monthly.append({"month": month, "actual": float(np.mean((p >= 0.5) == y)), "labels_available": (pd.Period(month).end_time + pd.Timedelta(days=LABEL_LAG_DAYS)).date()})
        week_end = pd.to_datetime(ts).to_period("W-SUN").end_time.date
        for wk in sorted(set(week_end)):
            m = week_end == wk
            if m.sum() < 500:
                continue
            Xw, pw = X.to_numpy()[m], p[m]
            weekly.append({"week_ending": wk, "n": int(m.sum()), "actual": float(np.mean((pw >= 0.5) == y[m])), **{e.name: e.estimate(Xw, pw) for e in ests}})

    w, mo = pd.DataFrame(weekly).sort_values("week_ending"), pd.DataFrame(monthly)
    RESULTS.mkdir(exist_ok=True)
    w.to_csv(RESULTS / "lead_time_weekly.csv", index=False)
    first_label = mo[mo["actual"] < SLO].iloc[0]
    print(f"labelled view: first month below {SLO:.0%} = {first_label['month']} ({first_label['actual']:.3f}); labels available {first_label['labels_available']}")
    for name in ("atc", "importance", "cbpe"):
        hit = w[w[name] < SLO]
        if hit.empty:
            print(f"{name}: never below {SLO:.0%} in Jan-Jun 2020")
            continue
        wk = hit.iloc[0]["week_ending"]
        print(f"{name}: first week estimated below {SLO:.0%} = week ending {wk} (est {hit.iloc[0][name]:.3f}, actual {hit.iloc[0]['actual']:.3f}) -> {(pd.Timestamp(first_label['labels_available']) - pd.Timestamp(wk)).days} days before the labels")


if __name__ == "__main__":
    main()
