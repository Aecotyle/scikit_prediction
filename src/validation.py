"""Leak-free temporal validation split and regression metrics.

The development data spans 2025-01-01..2025-10-31 and the hidden
validation set spans 2025-11-01..2025-12-31, so the honest split is
temporal: hold out the most recent month(s) of training data.

Time complexity: O(N log N) for the sort, O(N) for metric reductions.
Space: O(N) for the boolean masks / prediction vectors.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

HOLDOUT_MONTHS = [10]  # hold out October 2025 as internal validation


def time_split(df: pd.DataFrame, holdout_months: list[int] | None = None
               ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by calendar month: train on earlier months, validate on the tail.

    This mirrors the real task (predict Nov-Dec from Jan-Oct) and prevents
    any future information from leaking into training features or targets.
    """
    months = holdout_months or HOLDOUT_MONTHS
    mask = df["date"].dt.month.isin(months)
    return df[~mask].copy(), df[mask].copy()


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """MAE / RMSE / MAPE / R^2 on the dollar rate. O(N)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1.0))) * 100.0)
    r2 = float(r2_score(y_true, y_pred))
    return {"mae": mae, "rmse": rmse, "mape_pct": mape, "r2": r2}


def per_mile_to_rate(pm_pred: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """Convert clipped per-mile predictions back to dollar rates. O(N)."""
    return np.clip(pm_pred, 0.05, None) * np.asarray(distance, dtype=float)
