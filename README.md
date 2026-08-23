# Freight Rate Prediction — Spotter ML Engineer Assessment

Predicts freight `posted_rate` from load characteristics (lane, distance, equipment, weight, date, market signals).

## Repo structure
```
data/                            # provided input data
src/train.py                     # trains both models, saves artifacts.joblib + metrics.json
src/predict.py                   # generates validation_predictions.csv and fills december_chart_inputs.csv
score.py                         # provided scorer (unmodified)
requirements.txt                 # all dependencies (training + scoring)
validation_predictions.csv       # final submission file
scorer_results/candidate_december.png  # chart produced by score.py
metrics.json                     # holdout metrics for both models
```

## How to run
```bash
pip install -r requirements.txt
python src/train.py      # trains Model A (full-feature) and Model B (reduced-feature)
python src/predict.py    # writes validation_predictions.csv, fills data/december_chart_inputs.csv
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

## Approach summary
See `report.docx` for full detail. In short:

- **Two models** were trained because `december_chart_inputs.csv` doesn't include `market_index`, `quote_signal`, or lat/lon — fields available everywhere else. Model A (full features) predicts `validation.csv`; Model B (reduced features, matching what December actually provides) predicts December.
- **Data quality fixes**: ~0.6% of rows had negative `weight` (sign-flip errors, corrected with `abs()`); small amounts of missing `weight`/`market_index` (median-imputed).
- **Validation split**: time-based (last 20% of dates held out), not random — this is a forecasting problem, so training only on the past and validating on the future avoids leakage and mirrors real deployment.
- **Model**: LightGBM gradient boosting, with target-encoded lane/pickup/delivery (fit on train split only) plus distance, haversine distance, equipment, weight, and date features.
- **Holdout performance**: Model A — MAE ≈ $171, MAPE ≈ 7.3%, R² ≈ 0.81. Model B — MAE ≈ $182, MAPE ≈ 7.5%, R² ≈ 0.81.
