from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

BASE_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/green_tripdata_{period}.parquet"
RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
FEATURES = [
    "pickup_hour",
    "pickup_dow",
    "trip_distance",
    "duration_min",
    "fare_amount",
    "passenger_count",
    "PULocationID",
    "DOLocationID",
    "RatecodeID",
    "trip_type",
    "congestion_surcharge",
]


def periods(start: str, end: str) -> list[str]:
    return [p.strftime("%Y-%m") for p in pd.period_range(start, end, freq="M")]


def download(period: str) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / f"green_tripdata_{period}.parquet"
    if not path.exists():
        urllib.request.urlretrieve(BASE_URL.format(period=period), path)
    return path


def load_month(period: str, max_rows: int | None = None, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_parquet(download(period))
    pickup = pd.to_datetime(df["lpep_pickup_datetime"])
    dropoff = pd.to_datetime(df["lpep_dropoff_datetime"])
    df = df.assign(
        pickup_hour=pickup.dt.hour,
        pickup_dow=pickup.dt.dayofweek,
        duration_min=(dropoff - pickup).dt.total_seconds() / 60.0,
    )
    if "congestion_surcharge" not in df:
        df["congestion_surcharge"] = np.nan
    in_month = pickup.dt.strftime("%Y-%m") == period
    paid_by_card = df["payment_type"] == 1
    sane = df["fare_amount"].between(2.5, 250) & df["duration_min"].between(1, 180) & (df["trip_distance"] > 0)
    df = df[in_month & paid_by_card & sane]
    if max_rows is not None and len(df) > max_rows:
        df = df.sample(max_rows, random_state=seed)
    X = df[FEATURES].astype(float)
    y = (df["tip_amount"] >= 0.2 * df["fare_amount"]).astype(int).to_numpy()
    return X, y
