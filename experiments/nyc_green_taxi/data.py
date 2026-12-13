from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

BASE_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/{fleet}_tripdata_{period}.parquet"
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW_DIRS = {"green": DATA_DIR / "raw", "yellow": DATA_DIR / "raw_yellow"}
PICKUP = {"green": "lpep_pickup_datetime", "yellow": "tpep_pickup_datetime"}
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


def download(period: str, fleet: str = "green") -> Path:
    RAW_DIRS[fleet].mkdir(parents=True, exist_ok=True)
    path = RAW_DIRS[fleet] / f"{fleet}_tripdata_{period}.parquet"
    if not path.exists():
        urllib.request.urlretrieve(BASE_URL.format(fleet=fleet, period=period), path)
    return path


def load_month(period: str, max_rows: int | None = None, seed: int = 0, fleet: str = "green", target: str = "binary") -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_parquet(download(period, fleet))
    pickup = pd.to_datetime(df[PICKUP[fleet]])
    dropoff = pd.to_datetime(df[PICKUP[fleet].replace("pickup", "dropoff")])
    df = df.assign(
        pickup_hour=pickup.dt.hour,
        pickup_dow=pickup.dt.dayofweek,
        duration_min=(dropoff - pickup).dt.total_seconds() / 60.0,
    )
    for col in ("congestion_surcharge", "trip_type"):
        if col not in df:
            df[col] = np.nan
    in_month = pickup.dt.strftime("%Y-%m") == period
    paid_by_card = df["payment_type"] == 1
    sane = df["fare_amount"].between(2.5, 250) & df["duration_min"].between(1, 180) & (df["trip_distance"] > 0)
    df = df[in_month & paid_by_card & sane]
    if max_rows is not None and len(df) > max_rows:
        df = df.sample(max_rows, random_state=seed)
    X = df[FEATURES].astype(float)
    ratio = df["tip_amount"] / df["fare_amount"]
    y = (ratio >= 0.2).astype(int).to_numpy() if target == "binary" else np.digitize(ratio, [1e-9, 0.2])
    return X, y
