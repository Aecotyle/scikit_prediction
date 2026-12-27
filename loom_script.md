# Loom Walkthrough Script (2–3 min, camera on)

## 0:00–0:20 — Intro & objective
"Hi, this is my submission for the Spotter freight-rate prediction challenge.
I predict posted_rate for 12,000 validation loads and 31 fixed December rows.
Quick tour of what I found, how I validated, why I picked this model, and the key code."

## 0:20–0:55 — Key EDA findings
- "48k labeled loads, Jan–Oct 2025; validation is Nov–Dec 2025 — a strict future window."
- "Distance explains ~91% of rate variance; median per-mile rate is about $2.05–2.31 depending on equipment."
- "Clear seasonality: rates peak in June, trough in January; market_index follows the same annual cycle."
- "64 cities, ~4,000 lanes — and 12% of validation lanes never appear in training, so lane IDs can't be features."

## 0:55–1:25 — Data-quality issues & fixes
- "Negative weights down to −47,500 lb → clipped to [0, 50k]."
- "About 1% missing weight and market_index → median imputation computed only on the training fold."
- "Per-mile target has a heavy tail (up to $14/mile vs $2.2 median) → winsorized at the 99.5th percentile."
- "December inputs lack coordinates and market signals → I join city coordinates from training and impute signals with trailing 3-month means."

## 1:25–1:55 — Model choice & validation approach
- "I predict per-mile rate and multiply by distance — that beat raw-rate modeling, $112 vs $136 MAE in testing, and lane target-encodings actually hurt under time shift so I dropped them."
- "Model: HistGradientBoostingRegressor — histogram-boosted trees, O(N log N) training, handles nonlinearity natively, early stopping prevents overfit."
- "Leak-free split mirrors the real task: train Jan–Sep, validate on October — same future-prediction setup as Nov–Dec. October holdout: MAE $183, RMSE $656, MAPE 9.1%, R² 0.82. Final model refit on all 48k rows."

## 1:55–2:30 — Code walkthrough (screen share src/)
- "src/data.py — loading, cleaning, per-mile target, all O(N) vectorized."
- "src/features.py — 17 features: distance/log distance, weight, market and quote signals, calendar seasonality, coordinates, equipment one-hots; December enrichment."
- "src/validation.py — the temporal month-mask split and metrics."
- "src/train.py — holdout eval then final fit, saving a pickle bundle; src/predict.py writes both output files."
- "Everything is modular and reproducible: pip install -r requirements.txt, then python -m src.train, python -m src.predict, python score.py — which validates 12,000 predictions and 31 December rows and generates the chart you see here, candidate_december.png — December rates $818–825, right in the lane's historical range."

## 2:30–2:45 — Close
"Report PDF and repo are linked. Happy to walk through any part in more detail — thanks!"
