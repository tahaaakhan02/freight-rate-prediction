"""
Freight rate prediction - training pipeline.
Builds two models:
  - Model A (full-feature): uses lat/lon, market_index, quote_signal + lane/equipment/date -> for validation.csv
  - Model B (reduced-feature): uses only pickup, delivery, distance, equipment, weight, date -> for december_chart_inputs.csv
    (December file lacks lat/lon, market_index, quote_signal, so Model A cannot be applied there)
Both are LightGBM gradient boosting regressors with target-encoded lane features.
"""
import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
import joblib
import json

RANDOM_STATE = 42

def clean(df, is_train):
    df = df.copy()
    # Data quality fix 1: negative weights are sign-flip errors -> take absolute value
    df['weight'] = df['weight'].abs()
    # Data quality fix 2: missing weight -> median impute (fit stats only from train split, applied later)
    df['date'] = pd.to_datetime(df['date'])
    return df

def add_date_features(df):
    df = df.copy()
    df['month'] = df['date'].dt.month
    df['day_of_week'] = df['date'].dt.dayofweek
    df['day_of_year'] = df['date'].dt.dayofyear
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    return df

def haversine(lat1, lon1, lat2, lon2):
    R = 3958.8
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))

def lane_key(df):
    return df['pickup'] + "__" + df['delivery']

def target_encode_fit(train_df, col, target_col, smoothing=10):
    global_mean = train_df[target_col].mean()
    stats = train_df.groupby(col)[target_col].agg(['mean', 'count'])
    smoothed = (stats['mean'] * stats['count'] + global_mean * smoothing) / (stats['count'] + smoothing)
    return smoothed.to_dict(), global_mean

def target_encode_apply(series, mapping, global_mean):
    return series.map(mapping).fillna(global_mean)

def main():
    print("Loading data...")
    raw = pd.read_csv("data/train-test.csv")
    raw = clean(raw, is_train=True)
    raw = add_date_features(raw)
    raw['lane'] = lane_key(raw)
    raw['haversine'] = haversine(raw.pickup_lat, raw.pickup_lon, raw.delivery_lat, raw.delivery_lon)
    raw['rate_per_mile_dummy'] = 0  # placeholder, not used as feature (would leak)

    # weight median impute value (fit on full train-test set; no leakage across train/val since it's a data-quality fix, not target-derived)
    weight_median = raw['weight'].median()
    raw['weight'] = raw['weight'].fillna(weight_median)
    market_median = raw['market_index'].median()
    raw['market_index'] = raw['market_index'].fillna(market_median)

    # Time-based split: last 20% of dates as holdout (mimics real deployment - predicting future loads)
    raw = raw.sort_values('date').reset_index(drop=True)
    cutoff_idx = int(len(raw) * 0.8)
    cutoff_date = raw.loc[cutoff_idx, 'date']
    train_df = raw[raw['date'] < cutoff_date].copy()
    holdout_df = raw[raw['date'] >= cutoff_date].copy()
    print(f"Train: {len(train_df)} rows (through {train_df['date'].max().date()})")
    print(f"Holdout: {len(holdout_df)} rows ({holdout_df['date'].min().date()} to {holdout_df['date'].max().date()})")

    # Target encode lane and pickup/delivery on TRAIN split only (avoid leakage)
    lane_map, lane_global = target_encode_fit(train_df, 'lane', 'posted_rate')
    pickup_map, pickup_global = target_encode_fit(train_df, 'pickup', 'posted_rate')
    delivery_map, delivery_global = target_encode_fit(train_df, 'delivery', 'posted_rate')

    def build_features_A(df, fit_maps=True):
        df = df.copy()
        df['lane_te'] = target_encode_apply(df['lane'], lane_map, lane_global)
        df['pickup_te'] = target_encode_apply(df['pickup'], pickup_map, pickup_global)
        df['delivery_te'] = target_encode_apply(df['delivery'], delivery_map, delivery_global)
        df['equipment_cat'] = df['equipment'].astype('category')
        feats = ['distance', 'weight', 'haversine', 'market_index', 'quote_signal',
                 'month', 'day_of_week', 'day_of_year', 'is_weekend',
                 'lane_te', 'pickup_te', 'delivery_te', 'equipment_cat']
        return df[feats]

    X_train_A = build_features_A(train_df)
    y_train = train_df['posted_rate']
    X_hold_A = build_features_A(holdout_df)
    y_hold = holdout_df['posted_rate']

    print("\nTraining Model A (full feature set, for validation.csv)...")
    model_A = LGBMRegressor(
        n_estimators=600, learning_rate=0.03, num_leaves=31,
        max_depth=-1, min_child_samples=20, subsample=0.85, colsample_bytree=0.85,
        random_state=RANDOM_STATE, verbosity=-1
    )
    model_A.fit(X_train_A, y_train, categorical_feature=['equipment_cat'])
    pred_hold_A = model_A.predict(X_hold_A)

    mae = mean_absolute_error(y_hold, pred_hold_A)
    mape = mean_absolute_percentage_error(y_hold, pred_hold_A)
    r2 = r2_score(y_hold, pred_hold_A)
    print(f"Model A holdout MAE: {mae:.2f}  MAPE: {mape:.4f}  R2: {r2:.4f}")

    # --- Model B: reduced feature set matching december_chart_inputs.csv columns ---
    def build_features_B(df):
        df = df.copy()
        df['lane_te'] = target_encode_apply(df['lane'], lane_map, lane_global)
        df['pickup_te'] = target_encode_apply(df['pickup'], pickup_map, pickup_global)
        df['delivery_te'] = target_encode_apply(df['delivery'], delivery_map, delivery_global)
        df['equipment_cat'] = df['equipment'].astype('category')
        feats = ['distance', 'weight', 'month', 'day_of_week', 'day_of_year', 'is_weekend',
                 'lane_te', 'pickup_te', 'delivery_te', 'equipment_cat']
        return df[feats]

    X_train_B = build_features_B(train_df)
    X_hold_B = build_features_B(holdout_df)

    print("\nTraining Model B (reduced feature set, for December predictions)...")
    model_B = LGBMRegressor(
        n_estimators=600, learning_rate=0.03, num_leaves=31,
        max_depth=-1, min_child_samples=20, subsample=0.85, colsample_bytree=0.85,
        random_state=RANDOM_STATE, verbosity=-1
    )
    model_B.fit(X_train_B, y_train, categorical_feature=['equipment_cat'])
    pred_hold_B = model_B.predict(X_hold_B)
    mae_B = mean_absolute_error(y_hold, pred_hold_B)
    mape_B = mean_absolute_percentage_error(y_hold, pred_hold_B)
    r2_B = r2_score(y_hold, pred_hold_B)
    print(f"Model B holdout MAE: {mae_B:.2f}  MAPE: {mape_B:.4f}  R2: {r2_B:.4f}")

    # Save everything needed for inference
    joblib.dump({
        'model_A': model_A, 'model_B': model_B,
        'lane_map': lane_map, 'lane_global': lane_global,
        'pickup_map': pickup_map, 'pickup_global': pickup_global,
        'delivery_map': delivery_map, 'delivery_global': delivery_global,
        'weight_median': weight_median, 'market_median': market_median,
        'feats_A': ['distance', 'weight', 'haversine', 'market_index', 'quote_signal',
                    'month', 'day_of_week', 'day_of_year', 'is_weekend',
                    'lane_te', 'pickup_te', 'delivery_te', 'equipment_cat'],
        'feats_B': ['distance', 'weight', 'month', 'day_of_week', 'day_of_year', 'is_weekend',
                    'lane_te', 'pickup_te', 'delivery_te', 'equipment_cat'],
    }, "artifacts.joblib")

    metrics = {
        'model_A': {'mae': mae, 'mape': mape, 'r2': r2, 'holdout_rows': len(holdout_df)},
        'model_B': {'mae': mae_B, 'mape': mape_B, 'r2': r2_B, 'holdout_rows': len(holdout_df)},
        'train_rows': len(train_df),
        'cutoff_date': str(cutoff_date.date()),
        'weight_median': weight_median,
        'market_median': market_median,
        'negative_weight_rows_fixed': int((pd.read_csv('data/train-test.csv')['weight'] <= 0).sum()),
        'missing_weight_rows': int(pd.read_csv('data/train-test.csv')['weight'].isna().sum()),
        'missing_market_index_rows': int(pd.read_csv('data/train-test.csv')['market_index'].isna().sum()),
    }
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("\nSaved artifacts.joblib and metrics.json")

if __name__ == "__main__":
    main()
