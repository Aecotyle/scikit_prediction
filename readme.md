# Freight Rate Prediction Challenge — Spotter MLE Assessment

Predicts freight `posted_rate` for 12,000 validation loads plus 31 fixed
December chart rows. See `assessment.txt`, `readme.md`, and
`spotter_freight_rate_report.pdf` for details.

## Approach (summary)

- **Target:** dollar `posted_rate`, winsorized at the 99.5th percentile
  ($6,511), predicted directly with `HistGradientBoostingRegressor`.
  On the same October holdout, raw-rate beat per-mile modeling
  ($121.27 vs $126.62 MAE); lane-level target encodings hurt under
  temporal shift ($145.44 MAE) and were dropped.
- **Temporal features:** raw `month`/`dayofyear` make tree splits clamp
  unseen Nov/Dec dates onto the October boundary leaf, so the model uses
  cyclic Fourier terms (3 annual + 2 weekly harmonics) plus day-of-week
  one-hots — smooth across the year boundary and O(N) to build.
- **Leak-free split:** the hidden validation covers Nov–Dec 2025 while
  training ends Oct 31, so the internal split is temporal — train Jan–Sep,
  validate on October. All imputation medians, clip bounds, and city
  coordinates are computed on the training fold only. The shipped model is
  refit on all 48,000 rows.
- **Data-quality fixes:** clip impossible weights (min −47,500 lb) to
  [0, 50,000]; median-impute ~1% missing `weight`/`market_index`; the sparse
  December file gets city coordinates via a train-data lookup and
  market/quote signals via each December date's observed per-date means in
  `validation.csv`, falling back to 3-month trailing means.

## Repository layout

```
src/
  data.py        loading, cleaning, coordinate map, target clipping   O(N)
  features.py    feature matrix + December enrichment                  O(N)
  validation.py  temporal split + regression metrics                   O(N log N)
  model.py       HGB factory + prediction bundle (pickle)              O(T·N log N)
  train.py       CLI: holdout eval + final fit + save bundle
  predict.py     CLI: write validation_predictions.csv + fill December
  report.py      CLI: emit artifacts/metrics_summary.txt
scripts/
  make_report.py builds spotter_freight_rate_report.pdf (needs reportlab)
data/            train_test.csv, validation.csv, december_chart_inputs.csv
artifacts/       model_bundle.pkl, training_report.json (generated)
```

## Run

```bash
python -m pip install -r requirements.txt
python run.py              # one-command entrypoint: runs all stages below
# individual stages (also run by run.py):
python -m src.train       # ~10 s; writes artifacts/model_bundle.pkl + training_report.json
python -m src.predict     # writes validation_predictions.csv + fills data/december_chart_inputs.csv
python -m src.report      # optional: prints metrics summary
python score.py --predictions validation_predictions.csv \
    --december-predictions data/december_chart_inputs.csv
python scripts/make_report.py   # rebuild the PDF report
```

`score.py` validates both files and writes `scorer_results/candidate_december.png`.

## Big-O complexity per stage

| Stage | Time | Space |
|---|---|---|
| Load + clean + clip target | O(N) | O(N) |
| Feature engineering (29 cols) | O(N) | O(N·F) |
| Temporal split + metrics | O(N log N) sort / O(N) metrics | O(N) |
| HGB train (T trees, early stop) | O(T·N log N) — histogram binning O(N) once | O(N·bins) |
| Predict 12k + 31 rows | O(N·T·depth) | O(N) |

No O(N²) pairwise operations anywhere; all aggregations are single-pass
vectorized pandas/NumPy.

## Validation metrics (October 2025 holdout, 4,853 loads)

MAE $121.27 · RMSE $650.69 · MAPE 6.02% · R² 0.819
(see `artifacts/training_report.json`)
