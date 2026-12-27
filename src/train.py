"""Train the freight-rate model and persist the prediction bundle.

Usage:  python -m src.train

Pipeline (all stages documented with Big-O in README.md):
  1. load + clean train data                     O(N)
  2. temporal holdout evaluation (leak-free)     O(N log N) sort + O(N) metrics
  3. refit on all training rows                  O(T * N log N), T = trees
  4. save bundle {model, feature cols, medians, coords, fills, clip}
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .data import (ARTIFACTS_DIR, WEIGHT_MAX, city_coordinate_map, clean_frame,
                   clip_target, load_train)
from .features import build_features, trailing_signal_means
from .model import make_model, save_bundle
from .validation import per_mile_to_rate, regression_metrics, time_split

REQUIRED_NUMERIC = ["distance", "weight", "market_index", "quote_signal"]


def compute_medians(train: pd.DataFrame) -> dict[str, float]:
    """Training medians used to impute missing values everywhere. O(N)."""
    return {c: float(train[c].median()) for c in REQUIRED_NUMERIC}


def fit_predict_per_mile(model, X: pd.DataFrame, distance: np.ndarray) -> np.ndarray:
    pm = model.predict(X)
    return per_mile_to_rate(pm, distance)


def main() -> None:
    train_raw = load_train()
    medians = compute_medians(train_raw)
    train = clean_frame(train_raw, medians)
    y_all, clip_hi = clip_target(train["per_mile"].to_numpy())

    # --- leak-free holdout evaluation: train Jan-Sep, validate on October ---
    dev_tr_raw, dev_va_raw = time_split(train_raw)
    dev_tr = clean_frame(dev_tr_raw, medians)
    dev_va = clean_frame(dev_va_raw, medians)
    dev_y, _ = clip_target(dev_tr["per_mile"].to_numpy())

    Xtr = build_features(dev_tr)
    Xva = build_features(dev_va)
    dev_model = make_model()
    dev_model.fit(Xtr, dev_y)
    va_pred = fit_predict_per_mile(dev_model, Xva, dev_va["distance"].to_numpy())
    metrics = regression_metrics(dev_va["posted_rate"].to_numpy(), va_pred)

    # --- final model on all 48k rows ---
    X = build_features(train)
    final_model = make_model()
    final_model.fit(X, y_all)

    market_fill, quote_fill = trailing_signal_means(train_raw)
    bundle = {
        "model": final_model,
        "feature_columns": list(X.columns),
        "medians": medians,
        "coords": city_coordinate_map(train_raw),
        "market_fill": market_fill,
        "quote_fill": quote_fill,
        "target_clip_hi": clip_hi,
        "weight_max": WEIGHT_MAX,
    }
    save_bundle(bundle)

    report = {
        "holdout_months": [10],
        "holdout_rows": int(len(dev_va)),
        "train_rows_total": int(len(train)),
        "n_iter": int(final_model.n_iter_),
        "target_clip_hi_per_mile": clip_hi,
        "market_fill_december": market_fill,
        "quote_fill_december": quote_fill,
        "metrics_on_october_holdout": metrics,
    }
    out = ARTIFACTS_DIR / "training_report.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"Saved bundle -> {ARTIFACTS_DIR / 'model_bundle.pkl'}")
    print(f"Saved metrics -> {out}")


if __name__ == "__main__":
    main()
