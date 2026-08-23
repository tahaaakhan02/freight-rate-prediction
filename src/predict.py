"""
Generates:
  - validation_predictions.csv  (load_id, predicted_rate) using Model A (full features)
  - data/december_chart_inputs.csv filled predicted_rate column using Model B (reduced features)
"""
import pandas as pd
import numpy as np
import joblib

def haversine(lat1, lon1, lat2, lon2):
    R = 3958.8
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))

def add_date_features(df):
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    df['month'] = df['date'].dt.month
    df['day_of_week'] = df['date'].dt.dayofweek
    df['day_of_year'] = df['date'].dt.dayofyear
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    return df

def target_encode_apply(series, mapping, global_mean):
    return series.map(mapping).fillna(global_mean)

def main():
    art = joblib.load("artifacts.joblib")

    # ---------- validation.csv -> validation_predictions.csv ----------
    val = pd.read_csv("data/validation.csv")
    val['weight'] = val['weight'].abs()
    val['weight'] = val['weight'].fillna(art['weight_median'])
    val['market_index'] = val['market_index'].fillna(art['market_median'])
    val = add_date_features(val)
    val['lane'] = val['pickup'] + "__" + val['delivery']
    val['haversine'] = haversine(val.pickup_lat, val.pickup_lon, val.delivery_lat, val.delivery_lon)
    val['lane_te'] = target_encode_apply(val['lane'], art['lane_map'], art['lane_global'])
    val['pickup_te'] = target_encode_apply(val['pickup'], art['pickup_map'], art['pickup_global'])
    val['delivery_te'] = target_encode_apply(val['delivery'], art['delivery_map'], art['delivery_global'])
    val['equipment_cat'] = val['equipment'].astype('category')

    X_val = val[art['feats_A']]
    val['predicted_rate'] = art['model_A'].predict(X_val)
    val['predicted_rate'] = val['predicted_rate'].clip(lower=1)  # guard against non-positive scorer check

    out = val[['load_id', 'predicted_rate']].copy()
    out.to_csv("validation_predictions.csv", index=False)
    print(f"Wrote validation_predictions.csv ({len(out)} rows)")
    print(out.head())

    # ---------- december_chart_inputs.csv ----------
    dec = pd.read_csv("data/december_chart_inputs.csv")
    dec['weight'] = dec['weight'].abs()
    dec = add_date_features(dec)
    dec['lane'] = dec['pickup'] + "__" + dec['delivery']
    dec['lane_te'] = target_encode_apply(dec['lane'], art['lane_map'], art['lane_global'])
    dec['pickup_te'] = target_encode_apply(dec['pickup'], art['pickup_map'], art['pickup_global'])
    dec['delivery_te'] = target_encode_apply(dec['delivery'], art['delivery_map'], art['delivery_global'])
    dec['equipment_cat'] = dec['equipment'].astype('category')

    X_dec = dec[art['feats_B']]
    dec_pred = art['model_B'].predict(X_dec)
    dec_pred = np.clip(dec_pred, 1, None)

    dec_out = pd.read_csv("data/december_chart_inputs.csv")  # reload to preserve original column order/format
    dec_out['predicted_rate'] = dec_pred
    dec_out.to_csv("data/december_chart_inputs.csv", index=False)
    print(f"\nFilled predicted_rate in data/december_chart_inputs.csv ({len(dec_out)} rows)")
    print(dec_out.head())

if __name__ == "__main__":
    main()
