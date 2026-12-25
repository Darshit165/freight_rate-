import joblib
import numpy as np
import pandas as pd

# ==============================================================================
# INFERENCE PIPELINE (prediction.py)
# Loads the serialized 50/50 tuned LightGBM + XGBoost ensemble saved by main.py,
# engineers identical features on cleaned validation & December datasets, and
# exports schema-compliant prediction CSVs without retraining.
# ==============================================================================

# 1. Load serialized model bundle & cleaned inference datasets
bundle = joblib.load("artifacte/freight_rate_tuned_ensemble.joblib")
lgb_model = bundle["lgb_model"]
xgb_model = bundle["xgb_model"]
cat_cols = bundle["cat_cols"]
feature_cols = bundle["feature_cols"]
cat_categories = bundle["cat_categories"]
dec_daily_qs = bundle["dec_daily_qs"]
fallback_qs = bundle["fallback_qs"]

val_clean = pd.read_csv("artifacte/val_clean.csv")
dec_clean = pd.read_csv("artifacte/december_clean.csv")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    dt = pd.to_datetime(out["date"])

    # Backfill quote_signal if absent (for december_clean.csv)
    if "quote_signal" not in out.columns:
        out["quote_signal"] = out["date"].map(dec_daily_qs).fillna(fallback_qs)

    # 1. Temporal features
    out["dow"] = dt.dt.dayofweek
    out["month"] = dt.dt.month
    out["day"] = dt.dt.day
    out["is_weekend"] = out["dow"].isin([5, 6]).astype(int)
    out["dow_sin"] = np.sin(2 * np.pi * out["dow"] / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * out["dow"] / 7.0)

    # 2. Non-linear distance & quote_signal features
    out["log_distance"] = np.log1p(out["distance"])
    out["inv_distance"] = 1.0 / out["distance"]
    out["quote_dev_from_2"] = np.abs(out["quote_signal"] - 2.0)
    out["market_x_quote"] = out["market_index"] * out["quote_signal"]
    out["is_heavy_load"] = (out["weight"] >= 40000).astype(int)

    # 3. Geospatial & route geometry features
    lat1, lon1 = np.radians(out["pickup_lat"]), np.radians(out["pickup_lon"])
    lat2, lon2 = np.radians(out["delivery_lat"]), np.radians(out["delivery_lon"])
    dlat, dlon = lat2 - lat1, lon2 - lon1

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    haversine_miles = 3958.8 * 2 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

    out["haversine_miles"] = haversine_miles
    out["circuity_ratio"] = out["distance"] / np.maximum(haversine_miles, 1.0)
    out["delta_lat"] = out["delivery_lat"] - out["pickup_lat"]
    out["delta_lon"] = out["delivery_lon"] - out["pickup_lon"]
    out["lane"] = out["pickup"].astype(str) + "_" + out["delivery"].astype(str)

    return out


# 2. Engineer features & align categorical dtypes with training categories
val_feat = add_features(val_clean)
dec_feat = add_features(dec_clean)

X_val_sub = val_feat[feature_cols].copy()
X_dec_sub = dec_feat[feature_cols].copy()

for c in cat_cols:
    X_val_sub[c] = pd.Categorical(X_val_sub[c], categories=cat_categories[c])
    X_dec_sub[c] = pd.Categorical(X_dec_sub[c], categories=cat_categories[c])

# 3. Predict rate_per_mile using saved 50/50 tuned ensemble & convert to total dollars ($)
val_rpm_pred = 0.5 * lgb_model.predict(X_val_sub) + 0.5 * xgb_model.predict(X_val_sub)
val_rate_pred = (val_rpm_pred * val_feat["distance"]).round(2)

dec_rpm_pred = 0.5 * lgb_model.predict(X_dec_sub) + 0.5 * xgb_model.predict(X_dec_sub)
dec_rate_pred = (dec_rpm_pred * dec_feat["distance"]).round(2)

# 4. Export final submission CSVs
val_submission = pd.DataFrame({
    "load_id": val_feat["load_id"],
    "predicted_rate": val_rate_pred,
})
val_submission.to_csv("artifacte/validation_predictions.csv", index=False)

dec_submission = pd.read_csv("data/december-chart-inputs.csv")
dec_submission["predicted_rate"] = dec_rate_pred.values
dec_submission.to_csv("artifacte/december_predictions.csv", index=False)

print("Loaded artifacte/freight_rate_tuned_ensemble.joblib successfully.")
print(f"Saved artifacte/validation_predictions.csv: {val_submission.shape} | Nulls: {val_submission.isnull().sum().sum()}")
print(f"Saved artifacte/december_predictions.csv:   {dec_submission.shape} | Nulls: {dec_submission.isnull().sum().sum()}")