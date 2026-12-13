from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "nyc_green_taxi"))
from data import load_month  # noqa: E402
from run_backtest import PRODUCTION, REFERENCE, ROWS_PER_MONTH, TRAIN, stack  # noqa: E402

OUT = ROOT / "build" / "aws_inputs"
LABELLED_RECENT = ["2021-07", "2021-08", "2021-09"]


def main() -> None:
    X_train, y_train = stack(TRAIN, ROWS_PER_MONTH * 2)
    X_ref, y_ref = stack(REFERENCE, ROWS_PER_MONTH)
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(X_train, y_train)

    (OUT / "reference").mkdir(parents=True, exist_ok=True)
    (OUT / "production").mkdir(parents=True, exist_ok=True)
    ref = X_ref.assign(label=y_ref, proba=model.predict_proba(X_ref)[:, 1])
    ref.to_csv(OUT / "reference" / "reference.csv.gz", index=False)

    for month in PRODUCTION:
        X, _ = load_month(month, max_rows=ROWS_PER_MONTH)
        X.assign(proba=model.predict_proba(X)[:, 1]).to_csv(OUT / "production" / f"{month}.csv.gz", index=False)
    (OUTPUT_RETRAIN := OUT / "retrain").mkdir(parents=True, exist_ok=True)
    recent = [load_month(m, max_rows=ROWS_PER_MONTH) for m in LABELLED_RECENT]
    pd.concat([X.assign(label=y) for X, y in recent]).to_csv(OUTPUT_RETRAIN / "train.csv.gz", index=False)
    size_mb = sum(p.stat().st_size for p in OUT.rglob("*.csv.gz")) / 1e6
    print(f"wrote {len(PRODUCTION)} unlabeled production months + reference to {OUT} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
