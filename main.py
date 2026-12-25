import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score,root_mean_squared_error, mean_absolute_error
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

#LOAD & CLEAN TRAINING DATA (data/train-test.csv)
# Reason: Raw freight records contain sign-flipped negative weights, missing
# weights, missing daily market_index values, and extreme $/mile outliers
# (<$0.80 or >$5.00/mi) that distort squared-error tree splits.

train = pd.read_csv('data/train-test.csv')
train_clean=train.copy()
# Parse calendar date and extract day of week (0=Monday, 6=Sunday)
train_clean["date_dt"] = pd.to_datetime(train_clean["date"])
train_clean["dow"] = train_clean["date_dt"].dt.dayofweek

#Flag negative weights (292 rows) before taking .abs() to fix sign flips
train_clean["is_neg_weight"] = (train_clean["weight"] < 0).astype(int)
train_clean["weight"] = train_clean["weight"].abs()

#Flag missing weights (300 rows) & impute using equipment-specific training medians
train_clean["weight_missing"] = train_clean["weight"].isna().astype(int)
equip_medians = train_clean.groupby("equipment")["weight"].median()
train_clean["weight"] = train_clean["weight"].fillna(
    train_clean["equipment"].map(equip_medians)
)
#Flag missing market_index (374 rows) & impute using exact calendar-date median
train_clean["market_index_missing"] = train_clean["market_index"].isna().astype(int)
same_date_median = train_clean.groupby("date")["market_index"].transform("median")
train_clean["market_index"] = train_clean["market_index"].fillna(same_date_median)
# Save day-of-week medians from train as fallback for validation/December rows
train_clean["dow"] = pd.to_datetime(train_clean["date"]).dt.dayofweek
dow_medians = train_clean.groupby("dow")["market_index"].median()
#Normalize target to rate_per_mile ($/mi) & filter extreme outliers (<$0.80 or >$5.00/mi)
# Reason: distance correlates at r=0.98 with posted_rate; normalizing target isolates
# equipment, weight, lane, and market effects.
rpm = train_clean["posted_rate"] / train_clean["distance"]
train_clean["rate_per_mile"] = rpm
train_clean = train_clean[
    (train_clean["rate_per_mile"] >= 0.80) & (train_clean["rate_per_mile"] <= 5.00)
].reset_index(drop=True)

assert train_clean.isnull().sum().sum() == 0
train_clean.to_csv(r"D:\project\frighte rate assesment\artifacte\train_clean.csv", index=False)
print("Saved train_clean.csv successfully!")

#CLEAN VALIDATION DATA (data/validation.csv)
# Reason: Apply identical sign-flip fixes and leakage-free imputations using
# statistics learned strictly from train_clean.

val = pd.read_csv(r"D:\project\frighte rate assesment\data\validation.csv")
print(val.head())
val_clean = val.copy()
print(val_clean.shape)
print(val_clean.isnull().sum())
print(val_clean['load_id'].duplicated().sum())
print(val_clean.describe())
print(val_clean.info())
print("\nNegative weights count:", (val_clean["weight"] < 0).sum())

#Date Features & Negative / Missing weight Repair
#Parse date and extract day of week (0=Monday, 6=Sunday)
val_clean["date_dt"] = pd.to_datetime(val_clean["date"])
val_clean["dow"] = val_clean["date_dt"].dt.dayofweek

#Save flags (1 = negative or missing, 0 = normal) BEFORE modifying weight
val_clean["is_neg_weight"] = (val_clean["weight"] < 0).astype(int)
val_clean["weight_missing"] = val_clean["weight"].isna().astype(int)

#Fix the 145 sign-flipped negative weights using .abs()
val_clean["weight"] = val_clean["weight"].abs()
# Fill the 165 missing weights using equipment medians learned from TRAIN
equip_medians = train_clean.groupby("equipment")["weight"].median()
val_clean["weight"] = val_clean["weight"].fillna(
    val_clean["equipment"].map(equip_medians)
)
print("Negative weights left in val:", (val_clean["weight"] < 0).sum())
print("Missing weights left in val:", val_clean["weight"].isna().sum())
#Impute Missing market_index (249 Nulls)
#Save missingness flag (1 = missing, 0 = present)
val_clean["market_index_missing"] = val_clean["market_index"].isna().astype(int)
# Fill using same-date median within validation (daily market reading)
same_date_median_val = val_clean.groupby("date")["market_index"].transform("median")
val_clean["market_index"] = val_clean["market_index"].fillna(same_date_median_val)
#Fallback: if any full date had no readings, fill using TRAIN day-of-week medians
dow_medians = train_clean.groupby("dow")["market_index"].median()
val_clean["market_index"] = val_clean["market_index"].fillna(
    val_clean["dow"].map(dow_medians)
)
print("Missing market_index left in val:", val_clean["market_index"].isna().sum())
print("Total remaining nulls in val_clean:", val_clean.isnull().sum().sum())
print("Final val_clean shape:", val_clean.shape)
val_clean.to_csv(r"D:\project\frighte rate assesment\artifacte\val_clean.csv", index=False)
print("Saved val_clean.csv successfully!")

#CLEAN DECEMBER CHART INPUTS (data/december-chart-inputs.csv)
# Reason: december-chart-inputs.csv holds 31 fixed-lane rows (Lexington -> Fort Wayne)
# without lat/lon, market_index, or quote_signal. We backfill coordinates from
# train_clean and daily market readings from matching December validation dates.
dec = pd.read_csv("data/december-chart-inputs.csv")
print(dec.head())

dec_clean = dec.copy()
print(dec_clean.shape)
print(dec_clean.isnull().sum())
print(dec_clean.describe())
print(dec_clean.info())
#Backfill Coordinates, Date Features, Weight Flags & Daily
#Parse date and extract day of week (0=Monday, 6=Sunday)
dec_clean["date_dt"] = pd.to_datetime(dec_clean["date"])
dec_clean["dow"] = dec_clean["date_dt"].dt.dayofweek
#Map exact coordinates for Lexington and Fort Wayne from train_clean
pickup_coords = train_clean.groupby("pickup")[["pickup_lat", "pickup_lon"]].first().to_dict(orient="index")
delivery_coords = train_clean.groupby("delivery")[["delivery_lat", "delivery_lon"]].first().to_dict(orient="index")
dec_clean["pickup_lat"] = dec_clean["pickup"].map(lambda c: pickup_coords[c]["pickup_lat"])
dec_clean["pickup_lon"] = dec_clean["pickup"].map(lambda c: pickup_coords[c]["pickup_lon"])
dec_clean["delivery_lat"] = dec_clean["delivery"].map(lambda c: delivery_coords[c]["delivery_lat"])
dec_clean["delivery_lon"] = dec_clean["delivery"].map(lambda c: delivery_coords[c]["delivery_lon"])

#Add weight cleaning columns to match train_clean & val_clean schema
dec_clean["is_neg_weight"] = (dec_clean["weight"] < 0).astype(int)
dec_clean["weight_missing"] = dec_clean["weight"].isna().astype(int)
dec_clean["weight"] = dec_clean["weight"].abs()

# Fill daily market_index using the matching December 2025 dates from val_clean
dec_daily_mi = val_clean.groupby("date")["market_index"].median()
dec_clean["market_index_missing"] = 1
dec_clean["market_index"] = dec_clean["date"].map(dec_daily_mi)

# Fallback just in case any date were missing
dow_medians = train_clean.groupby("dow")["market_index"].median()
dec_clean["market_index"] = dec_clean["market_index"].fillna(dec_clean["dow"].map(dow_medians))

print(dec_clean[["date", "pickup", "delivery", "pickup_lat", "delivery_lat", "market_index"]].head(5))

print(dec_clean.head())
#Verify Zero Nulls & Save
# Drop the empty predicted_rate placeholder column before saving features
dec_clean = dec_clean.drop(columns=["predicted_rate"], errors="ignore")
print("Remaining nulls in dec_clean:", dec_clean.isnull().sum().sum())
print("Final dec_clean shape:", dec_clean.shape)
assert len(dec_clean) == 31, "December chart must have exactly 31 rows!"
dec_clean.to_csv(r"D:\project\frighte rate assesment\artifacte\december_clean.csv", index=False)
print("Saved december_clean.csv successfully!")

#EDA
#Single-Feature Distributions (Numeric Columns)
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

num_features = ["distance", "weight", "market_index", "quote_signal"]

for col in num_features:
    plt.figure(figsize=(6, 3.2))
    sns.histplot(train_clean[col], bins=35, kde=True, color="steelblue")
    plt.title(f"Univariate Distribution: {col}")
    plt.xlabel(col)
    plt.tight_layout()
    plt.show()
    break
#Single-Feature Counts (Categorical & Time Columns)
# 1. Equipment counts
print("Equipment value counts:\n", train_clean["equipment"].value_counts())

plt.figure(figsize=(5, 3))
sns.countplot(data=train_clean, x="equipment", color="teal")
plt.title("Univariate Count: equipment")
plt.tight_layout()
plt.show()

# 2. Day of week counts (0=Mon to 6=Sun)
print("\nDay of week counts:\n", train_clean["dow"].value_counts().sort_index())

plt.figure(figsize=(6, 3))
sns.countplot(data=train_clean, x="dow", color="slateblue")
plt.title("Univariate Count: dow (0=Mon, 6=Sun)")
plt.tight_layout()
plt.show()

#Bivariate EDA
#Categorical & Calendar Features vs. rate_per_mile
# 1. Equipment vs rate_per_mile
print("--- Equipment vs Rate per Mile ---")
print(train_clean.groupby("equipment")["rate_per_mile"].agg(["count", "mean", "median"]).round(3))

plt.figure(figsize=(6, 3.2))
sns.boxplot(data=train_clean, x="equipment", y="rate_per_mile", palette="Set2")
plt.title("Bivariate: Equipment vs Rate per Mile")
plt.tight_layout()
plt.show()

# 2. Day of Week vs rate_per_mile (0=Mon to 6=Sun)
print("\n--- Day of Week vs Rate per Mile ---")
print(train_clean.groupby("dow")["rate_per_mile"].agg(["count", "mean", "median"]).round(3))

plt.figure(figsize=(6, 3.2))
sns.barplot(data=train_clean, x="dow", y="rate_per_mile", estimator="mean", errorbar=None, color="teal")
plt.ylim(1.9, 2.35)
plt.title("Bivariate: Day of Week vs Avg Rate per Mile")
plt.tight_layout()
plt.show()

#Numeric Features vs. rate_per_mile
for col in ["distance", "weight", "market_index", "quote_signal"]:
    plt.figure(figsize=(6, 3.2))
    sns.regplot(
        data=train_clean, x=col, y="rate_per_mile",
        scatter_kws={"alpha": 0.15, "s": 10},
        line_kws={"color": "crimson", "linewidth": 2}
    )
    plt.title(f"Bivariate: {col} vs rate_per_mile")
    plt.tight_layout()
    plt.show()
    break

#Multivariate EDA

# 1. Numeric correlation matrix
num_cols = ["distance", "weight", "market_index", "quote_signal", "dow", "posted_rate", "rate_per_mile"]
corr = train_clean[num_cols].corr()

plt.figure(figsize=(7, 5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Multivariate: Correlation Heatmap")
plt.tight_layout()
plt.show()

# Precompute daily December median quote_signal from val_clean for dec_clean
dec_daily_qs = val_clean.groupby("date")["quote_signal"].median()

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    dt = pd.to_datetime(out["date"])

    # Backfill quote_signal if absent (for december_clean.csv)
    if "quote_signal" not in out.columns:
        out["quote_signal"] = out["date"].map(dec_daily_qs).fillna(val_clean["quote_signal"].median())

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

train_feat = add_features(train_clean)
val_feat = add_features(val_clean)
dec_feat = add_features(dec_clean)

print("train_feat:", train_feat.shape, "| Nulls:", train_feat.isnull().sum().sum())
print("val_feat:  ", val_feat.shape,   "| Nulls:", val_feat.isnull().sum().sum())
print("dec_feat:  ", dec_feat.shape,   "| Nulls:", dec_feat.isnull().sum().sum())


# Select model input features (exclude IDs, raw date string, and target columns)
cat_cols = ["equipment", "pickup", "delivery", "lane"]
num_cols = [
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "distance", "log_distance", "inv_distance",
    "weight", "is_heavy_load", "is_neg_weight", "weight_missing",
    "market_index", "market_index_missing", "quote_signal", "quote_dev_from_2", "market_x_quote",
    "dow", "month", "day", "is_weekend", "dow_sin", "dow_cos",
    "haversine_miles", "circuity_ratio", "delta_lat", "delta_lon"
]
feature_cols = cat_cols + num_cols
print(feature_cols)

#Temporal split: Train = Jan–Aug 2025 | Local Valid = Sep–Oct 2025
train_mask = train_feat["date"] < "2025-09-01"
valid_mask = train_feat["date"] >= "2025-09-01"

X_tr, y_tr_rpm = train_feat.loc[train_mask, feature_cols], train_feat.loc[train_mask, "rate_per_mile"]
X_va, y_va_rpm = train_feat.loc[valid_mask, feature_cols], train_feat.loc[valid_mask, "rate_per_mile"]
y_va_dollars = train_feat.loc[valid_mask, "posted_rate"]
dist_va = train_feat.loc[valid_mask, "distance"]

print(f"Temporal Train rows (Jan–Aug): {len(X_tr):,}")
print(f"Temporal Valid rows (Sep–Oct): {len(X_va):,}")

# Baseline Model: Ridge Regression (predicts rate_per_mile, then multiplies by distance)
from sklearn.linear_model import Ridge
preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ("num", StandardScaler(), num_cols)
])

ridge_pipe = Pipeline([
    ("prep", preprocessor),
    ("model", Ridge(alpha=10.0))
])

ridge_pipe.fit(X_tr, y_tr_rpm)
pred_va_dollars_ridge = ridge_pipe.predict(X_va) * dist_va

print(f"\n[Baseline - Ridge] Val RMSE: ${root_mean_squared_error(y_va_dollars, pred_va_dollars_ridge):.2f} | "
      f"Val MAE: ${mean_absolute_error(y_va_dollars, pred_va_dollars_ridge):.2f}")

#train model with lightgbt and xg boost
import lightgbm as lgb
import xgboost as xgb
from sklearn.metrics import root_mean_squared_error, mean_absolute_error

# Prepare copies with categorical columns marked as 'category' dtype
X_tr_tree = X_tr.copy()
X_va_tree = X_va.copy()
for c in cat_cols:
    X_tr_tree[c] = X_tr_tree[c].astype("category")
    # Align validation categories to match the training categories
    X_va_tree[c] = pd.Categorical(
        X_va_tree[c],
        categories=X_tr_tree[c].cat.categories
    )

# 1. Train LightGBM
lgb_model = lgb.LGBMRegressor(
    n_estimators=1000,
    learning_rate=0.05,
    num_leaves=63,
    subsample_for_bin=50000,
    random_state=42
)
lgb_model.fit(
    X_tr_tree, y_tr_rpm,
    eval_set=[(X_va_tree, y_va_rpm)],
    callbacks=[lgb.early_stopping(50, verbose=False)]
)
pred_lgb_dollars = lgb_model.predict(X_va_tree) * dist_va

# 2. Train XGBoost
xgb_model = xgb.XGBRegressor(
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=6,
    tree_method="hist",
    enable_categorical=True,
    early_stopping_rounds=50,
    random_state=42
)
xgb_model.fit(
    X_tr_tree, y_tr_rpm,
    eval_set=[(X_va_tree, y_va_rpm)],
    verbose=False
)
pred_xgb_dollars = xgb_model.predict(X_va_tree) * dist_va

#Compare validation scores in actual dollars ($)
print(f"[LightGBM] Val RMSE: ${root_mean_squared_error(y_va_dollars, pred_lgb_dollars):.2f} | "
      f"Val MAE: ${mean_absolute_error(y_va_dollars, pred_lgb_dollars):.2f}")
print(f"[XGBoost]  Val RMSE: ${root_mean_squared_error(y_va_dollars, pred_xgb_dollars):.2f} | "
      f"Val MAE: ${mean_absolute_error(y_va_dollars, pred_xgb_dollars):.2f}")

#Remove 'month' so tree models generalize smoothly across unseen future months (Sep-Oct & Nov-Dec)
num_cols_clean = [c for c in num_cols if c != "month"]
cat_cols_clean = ["equipment", "pickup", "delivery"]  # drop high-cardinality 'lane' to stop bin overfitting
feat_clean = cat_cols_clean + num_cols_clean

X_tr_c = train_feat.loc[train_mask, feat_clean].copy()
X_va_c = train_feat.loc[valid_mask, feat_clean].copy()
for c in cat_cols_clean:
    X_tr_c[c] = X_tr_c[c].astype("category")
    X_va_c[c] = X_va_c[c].astype("category")

dist_tr = train_feat.loc[train_mask, "distance"]

# 2. Tuned LightGBM (weighted by distance so splits minimize dollar error)
lgb_tuned = lgb.LGBMRegressor(
    n_estimators=1500,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=40,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    verbose=-1
)
lgb_tuned.fit(
    X_tr_c, y_tr_rpm,
    sample_weight=dist_tr,
    eval_set=[(X_va_c, y_va_rpm)],
    eval_sample_weight=[dist_va],
    callbacks=[lgb.early_stopping(50, verbose=False)]
)
pred_lgb = lgb_tuned.predict(X_va_c) * dist_va

# 3. Tuned XGBoost
xgb_tuned = xgb.XGBRegressor(
    n_estimators=1500,
    learning_rate=0.03,
    max_depth=5,
    min_child_weight=30,
    subsample=0.8,
    colsample_bytree=0.8,
    enable_categorical=True,
    early_stopping_rounds=50,
    random_state=42
)
xgb_tuned.fit(
    X_tr_c, y_tr_rpm,
    sample_weight=dist_tr,
    eval_set=[(X_va_c, y_va_rpm)],
    sample_weight_eval_set=[dist_va],
    verbose=False
)
pred_xgb = xgb_tuned.predict(X_va_c) * dist_va

# 4. 50/50 Ensemble Blend
pred_blend = 0.5 * pred_lgb + 0.5 * pred_xgb

print(f"[Tuned LightGBM] Val RMSE: ${root_mean_squared_error(y_va_dollars, pred_lgb):.2f} | Val MAE: ${mean_absolute_error(y_va_dollars, pred_lgb):.2f}")
print(f"[Tuned XGBoost]  Val RMSE: ${root_mean_squared_error(y_va_dollars, pred_xgb):.2f} | Val MAE: ${mean_absolute_error(y_va_dollars, pred_xgb):.2f}")
print(f"[LGB + XGB Blend] Val RMSE: ${root_mean_squared_error(y_va_dollars, pred_blend):.2f} | Val MAE: ${mean_absolute_error(y_va_dollars, pred_blend):.2f}")

#fine tunned with randomized search cv
#Sort Jan–Aug training data chronologically so TimeSeriesSplit respects time order
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
train_sorted = train_feat.loc[train_mask].sort_values("date")
X_tr_cv = train_sorted[feature_cols].copy()
y_tr_cv = train_sorted["rate_per_mile"]

X_va_cv = train_feat.loc[valid_mask, feature_cols].copy()
for c in cat_cols:
    X_tr_cv[c] = X_tr_cv[c].astype("category")
    # Align validation categories to match training categories exactly
    X_va_cv[c] = pd.Categorical(
        X_va_cv[c],
        categories=X_tr_cv[c].cat.categories
    )

tscv = TimeSeriesSplit(n_splits=4)

# 2. Tune LightGBM with RandomizedSearchCV
lgb_param_grid = {
    "n_estimators": [300, 500, 800],
    "learning_rate": [0.02, 0.03, 0.05],
    "num_leaves": [31, 63, 95],
    "min_child_samples": [20, 40, 60],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.7, 0.85, 1.0],
    "reg_alpha": [0.0, 0.5, 2.0],
    "reg_lambda": [0.0, 1.0, 5.0],
}

lgb_search = RandomizedSearchCV(
    estimator=lgb.LGBMRegressor(random_state=42, verbose=-1),
    param_distributions=lgb_param_grid,
    n_iter=12,
    scoring="neg_root_mean_squared_error",
    cv=tscv,
    random_state=42,
    n_jobs=-1
)
lgb_search.fit(X_tr_cv, y_tr_cv)
best_lgb = lgb_search.best_estimator_
pred_lgb_tuned = best_lgb.predict(X_va_cv) * dist_va

# 3. Tune XGBoost with RandomizedSearchCV
xgb_param_grid = {
    "n_estimators": [300, 500, 800],
    "learning_rate": [0.02, 0.03, 0.05],
    "max_depth": [4, 6, 8],
    "min_child_weight": [10, 25, 50],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.7, 0.85, 1.0],
    "reg_alpha": [0.0, 0.5, 2.0],
    "reg_lambda": [1.0, 3.0, 10.0],
}

xgb_search = RandomizedSearchCV(
    estimator=xgb.XGBRegressor(enable_categorical=True, random_state=42, n_jobs=-1),
    param_distributions=xgb_param_grid,
    n_iter=12,
    scoring="neg_root_mean_squared_error",
    cv=tscv,
    random_state=42,
    n_jobs=1
)
xgb_search.fit(X_tr_cv, y_tr_cv)
best_xgb = xgb_search.best_estimator_
pred_xgb_tuned = best_xgb.predict(X_va_cv) * dist_va

# 4. Evaluate on held-out Sep–Oct 2025 validation set
pred_blend_tuned = 0.5 * pred_lgb_tuned + 0.5 * pred_xgb_tuned

print("Best LightGBM params:", lgb_search.best_params_)
print("Best XGBoost params: ", xgb_search.best_params_)
print(f"\n[Tuned LightGBM]  Val RMSE: ${root_mean_squared_error(y_va_dollars, pred_lgb_tuned):.2f} | Val MAE: ${mean_absolute_error(y_va_dollars, pred_lgb_tuned):.2f}")
print(f"[Tuned XGBoost]   Val RMSE: ${root_mean_squared_error(y_va_dollars, pred_xgb_tuned):.2f} | Val MAE: ${mean_absolute_error(y_va_dollars, pred_xgb_tuned):.2f}")
print(f"[Tuned 50/50 Mix] Val RMSE: ${root_mean_squared_error(y_va_dollars, pred_blend_tuned):.2f} | Val MAE: ${mean_absolute_error(y_va_dollars, pred_blend_tuned):.2f}")

#save model 
import joblib

# ==============================================================================
# STEP 4: SAVE FINAL TUNED ENSEMBLE (best_lgb + best_xgb) FOR INFERENCE
# Reason: Serialize the exact best_estimator_ models from RandomizedSearchCV along
# with feature schema and categorical levels so prediction.py can run standalone
# inference without retraining.
# ==============================================================================
cat_categories = {c: X_tr_cv[c].cat.categories for c in cat_cols}

model_bundle = {
    "lgb_model": best_lgb,
    "xgb_model": best_xgb,
    "cat_cols": cat_cols,
    "num_cols": num_cols,
    "feature_cols": feature_cols,
    "cat_categories": cat_categories,
    "dec_daily_qs": dec_daily_qs,
    "fallback_qs": float(val_clean["quote_signal"].median()),
}

joblib.dump(model_bundle, r"D:\project\frighte rate assesment\artifacte\freight_rate_tuned_ensemble.joblib")
print("\nSaved final tuned 50/50 ensemble to artefacte/freight_rate_tuned_ensemble.joblib")