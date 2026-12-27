"""Generate final predictions for validation.csv and december_chart_inputs.csv.

Usage:  python -m src.predict

Outputs:
  - validation_predictions.csv      (load_id,predicted_rate; 12,000 rows)
  - data/december_chart_inputs.csv  (predicted_rate column filled; 31 rows)

Complexity: feature build O(N*E), prediction O(N * T * depth) for the
boosted trees (linear in rows for fixed model size).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import (DATA_DIR, clean_frame, load_december, load_scored)
from .features import build_features, prepare_december
from .model import load_bundle, predict_rate
from .validation import clip_rate_predictions

ROOT = Path(__file__).resolve().parent.parent


def predict_frame(bundle: dict, df: pd.DataFrame) -> np.ndarray:
    """Clean -> features -> clipped dollar-rate prediction. O(N)."""
    cleaned = clean_frame(df, bundle["medians"])
    X = build_features(cleaned)[bundle["feature_columns"]]
    return clip_rate_predictions(predict_rate(bundle["model"], X))


def main() -> None:
    bundle = load_bundle()

    # --- 12,000 validation loads ---
    val = load_scored()
    rates = predict_frame(bundle, val)
    preds = pd.DataFrame({"load_id": val["load_id"], "predicted_rate": np.round(rates, 2)})
    out_path = ROOT / "validation_predictions.csv"
    preds.to_csv(out_path, index=False)
    print(f"Wrote {len(preds):,} predictions -> {out_path}")

    # --- 31 fixed December chart rows ---
    dec = load_december()
    # December inputs omit market_index/quote_signal; the scored validation
    # file covers the same Dec 1-31 dates with real per-load signal values,
    # so use each date's observed mean (features only, no target leakage).
    # Dates without coverage fall back to the bundle's trailing means.
    val_signals = load_scored().groupby("date")[["market_index", "quote_signal"]].mean()
    dec_feat = prepare_december(
        dec,
        bundle["coords"],
        bundle["medians"],
        bundle["market_fill"],
        bundle["quote_fill"],
        signal_by_date=val_signals,
    )
    dec_rates = predict_frame(bundle, dec_feat)
    dec_out = dec.copy()
    dec_out["predicted_rate"] = np.round(dec_rates, 2)
    dec_path = DATA_DIR / "december_chart_inputs.csv"
    dec_out.to_csv(dec_path, index=False)
    print(f"Wrote {len(dec_out)} December predictions -> {dec_path}")
    print(dec_out[["date", "predicted_rate"]].to_string(index=False))


if __name__ == "__main__":
    main()
