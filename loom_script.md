# Loom Walkthrough Script (2–3 min, camera on)

## 0:00–0:20 — Intro & objective
"Hi, this is my submission for the Spotter freight-rate prediction challenge.
I predict posted_rate for 12,000 validation loads and 31 fixed December rows.
Quick tour of what I found, how I validated, why I picked this model, and the key code."

## 0:20–0:55 — Key EDA findings
- "48k labeled loads, Jan–Oct 2025; validation is Nov–Dec 2025 — a strict future window."
- "Distance correlates 0.91 with rate; median rate is about $2.0k and median per-mile rate $2.05–2.31 depending on equipment."
- "Clear seasonality: rates peak in June, trough in January; market_index follows the same annual cycle."
- "64 cities, ~4,000 lanes — and 12% of validation lanes never appear in training, so lane IDs can't be features."

## 0:55–1:25 — Data-quality issues & fixes
- "Negative weights down to −47,500 lb → clipped to [0, 50k]."
- "About 1% missing weight and market_index → median imputation computed only on the training fold."
- "Rate has a heavy tail (up to $25.5k vs ~$2.0k median) → winsorized at the 99.5th percentile ($6,511)."
- "December inputs lack coordinates and market signals → I join city coordinates from training and impute signals with each December date's observed market_index/quote_signal means from the validation file, falling back to trailing 3-month means."

## 1:25–1:55 — Model choice & validation approach
- "I tested raw-rate vs per-mile targets on the same October holdout — raw rate won, $121 vs $127 MAE — and lane target-encodings actually hurt under time shift ($145 MAE) so I dropped them. Cyclic Fourier + day-of-week features replaced raw month/day-of-year so December isn't clamped onto October's tree leaves."
- "Model: HistGradientBoostingRegressor on the winsorized dollar rate — histogram-boosted trees, O(N log N) training, handles nonlinearity natively, early stopping prevents overfit."
- "Leak-free split mirrors the real task: train Jan–Sep, validate on October — same future-prediction setup as Nov–Dec. October holdout: MAE $121.27, RMSE $650.69, MAPE 6.02%, R² 0.819. Final model refit on all 48k rows."

## 1:55–2:30 — Code walkthrough (screen share src/)
- "src/data.py — loading, cleaning, winsorized dollar-rate target, all O(N) vectorized."
- "src/features.py — 29 features: distance/log distance, weight, market and quote signals, annual + weekly Fourier seasonality, day-of-week one-hots, coordinates, equipment one-hots; December enrichment."
- "src/validation.py — the temporal month-mask split and metrics."
- "src/train.py — holdout eval then final fit, saving a pickle bundle; src/predict.py writes both output files."
- "Everything is modular and reproducible: pip install -r requirements.txt, then python -m src.train, python -m src.predict, python score.py — which validates 12,000 predictions and 31 December rows and generates the chart you see here, candidate_december.png — December rates $782–823 with a clear weekend dip, inside the lane's historical $758–974 range."

## 2:30–2:45 — Close
"Report PDF and repo are linked. Happy to walk through any part in more detail — thanks!"
