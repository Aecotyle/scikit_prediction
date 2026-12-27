"""Data loading and cleaning for the freight-rate pipeline.

Time complexity: all operations are single-pass vectorized pandas/numpy,
i.e. O(N) in the number of rows. Space: O(N) for the in-memory frames.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"

WEIGHT_MAX = 50_000.0  # clip implausible/negative weights (min observed: -47,500)
TARGET_CLIP_Q = 0.995  # clip per-mile target upper tail (heavy outliers, pm up to ~14)


def load_train(path: Path | None = None) -> pd.DataFrame:
    """Load labeled development data, parse dates, add per-mile target."""
    df = pd.read_csv(path or DATA_DIR / "train_test.csv", parse_dates=["date"])
    df["per_mile"] = df["posted_rate"] / df["distance"]
    return df


def load_scored(path: Path | None = None) -> pd.DataFrame:
    """Load the 12,000 validation loads (features only, no target)."""
    return pd.read_csv(path or DATA_DIR / "validation.csv", parse_dates=["date"])


def load_december(path: Path | None = None) -> pd.DataFrame:
    """Load the 31 fixed December chart inputs."""
    return pd.read_csv(path or DATA_DIR / "december_chart_inputs.csv", parse_dates=["date"])


def city_coordinate_map(train: pd.DataFrame) -> pd.DataFrame:
    """Map each city to its (unique) lat/lon observed in training data.

    Returns columns [city, lat, lon]. Each city has exactly one coordinate
    pair in this dataset (verified in EDA). O(N) scan + O(U log U) dedup.
    """
    pickups = train[["pickup", "pickup_lat", "pickup_lon"]].rename(
        columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
    )
    deliveries = train[["delivery", "delivery_lat", "delivery_lon"]].rename(
        columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
    )
    cities = pd.concat([pickups, deliveries]).drop_duplicates("city")
    return cities.reset_index(drop=True)


def fill_missing(df: pd.DataFrame, medians: dict[str, float]) -> pd.DataFrame:
    """Impute missing numeric features with training medians. O(N) vectorized."""
    out = df.copy()
    for col, med in medians.items():
        if col in out.columns:
            out[col] = out[col].fillna(med)
    return out


def clean_frame(df: pd.DataFrame, medians: dict[str, float]) -> pd.DataFrame:
    """Apply the same deterministic cleaning used at training time."""
    df = fill_missing(df, medians)
    df["weight"] = df["weight"].clip(0.0, WEIGHT_MAX)
    return df


def clip_target(y: np.ndarray) -> tuple[np.ndarray, float]:
    """Winsorize the per-mile target at [0, q99.5]; returns (y, upper_clip)."""
    upper = float(np.quantile(y, TARGET_CLIP_Q))
    return np.clip(y, 0.0, upper), upper
