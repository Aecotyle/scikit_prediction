"""Feature engineering.

All features are O(N) vectorized operations; equipment one-hot encoding is
O(N * E) with E = 3 equipment types. No pairwise/N^2 operations anywhere.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EQUIPMENT_TYPES = ["Dry Van", "Flatbed", "Reefer"]


YEAR_PERIOD = 365.25
WEEK_PERIOD = 7.0
ANNUAL_HARMONICS = 3   # sin/cos pairs over day-of-year
WEEKLY_HARMONICS = 2    # sin/cos pairs over day-of-week


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build the model feature matrix from a cleaned frame.

    Requires columns: distance, weight, market_index, quote_signal, date,
    pickup_lat/lon, delivery_lat/lon, equipment.

    Temporal features are cyclic (Fourier) plus day-of-week one-hots rather
    than raw month/day-of-year: raw integer calendar features make tree
    splits clamp unseen future months (Nov/Dec) onto the October boundary
    leaf, whereas sin/cos terms vary smoothly across the year boundary.
    All terms are O(N).
    """
    f = pd.DataFrame(index=df.index)
    f["distance"] = df["distance"]
    f["log_dist"] = np.log(df["distance"].clip(lower=1.0))
    f["weight"] = df["weight"]
    f["market_index"] = df["market_index"]
    f["quote_signal"] = df["quote_signal"]

    dow = df["date"].dt.dayofweek.astype(float)
    doy = df["date"].dt.dayofyear.astype(float)
    for k in range(1, ANNUAL_HARMONICS + 1):
        f[f"ann_sin{k}"] = np.sin(2 * np.pi * k * doy / YEAR_PERIOD)
        f[f"ann_cos{k}"] = np.cos(2 * np.pi * k * doy / YEAR_PERIOD)
    for k in range(1, WEEKLY_HARMONICS + 1):
        f[f"wk_sin{k}"] = np.sin(2 * np.pi * k * dow / WEEK_PERIOD)
        f[f"wk_cos{k}"] = np.cos(2 * np.pi * k * dow / WEEK_PERIOD)
    for i in range(7):
        f[f"dow{i}"] = (dow == i).astype(float)

    f["pickup_lat"] = df["pickup_lat"]
    f["pickup_lon"] = df["pickup_lon"]
    f["delivery_lat"] = df["delivery_lat"]
    f["delivery_lon"] = df["delivery_lon"]

    for eq in EQUIPMENT_TYPES:
        f[f"eq_{eq.replace(' ', '_')}"] = (df["equipment"] == eq).astype(float)
    return f


def prepare_december(df: pd.DataFrame, coords: pd.DataFrame,
                     medians: dict[str, float], market_fill: float,
                     quote_fill: float,
                     signal_by_date: pd.DataFrame | None = None) -> pd.DataFrame:
    """Enrich the sparse December inputs with coordinates and imputed signals.

    The December file intentionally omits coordinates, market_index and
    quote_signal; we join city coordinates from the training data and impute
    the two signals. When ``signal_by_date`` (a frame indexed by date with
    market_index/quote_signal columns, e.g. per-date means observed for the
    same December dates) is provided, each row gets its own date's signal
    values so predictions vary day to day; missing dates fall back to the
    trailing-window means stored in the bundle.
    """
    out = df.copy()
    city = coords.set_index("city")[["lat", "lon"]]
    for role, city_col, lat_col, lon_col in (
        ("pickup", "pickup", "pickup_lat", "pickup_lon"),
        ("delivery", "delivery", "delivery_lat", "delivery_lon"),
    ):
        mapped = out[city_col].map(city["lat"]), out[city_col].map(city["lon"])
        out[lat_col], out[lon_col] = mapped

    out["market_index"] = market_fill
    out["quote_signal"] = quote_fill
    if signal_by_date is not None:
        sig = signal_by_date.reindex(pd.DatetimeIndex(out["date"]))
        out["market_index"] = sig["market_index"].fillna(market_fill).to_numpy()
        out["quote_signal"] = sig["quote_signal"].fillna(quote_fill).to_numpy()
    out["weight"] = out["weight"].clip(0.0, 50_000.0)
    out = out.dropna(subset=["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"])
    return out


def trailing_signal_means(train: pd.DataFrame, months: int = 3) -> tuple[float, float]:
    """Mean market_index / quote_signal over the last `months` of training data.

    Used to impute the signals absent from the December inputs; O(N) scan.
    """
    cutoff = train["date"].max() - pd.Timedelta(days=months * 31)
    tail = train[train["date"] >= cutoff]
    return float(tail["market_index"].mean()), float(tail["quote_signal"].mean())
