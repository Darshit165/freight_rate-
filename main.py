import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score,root_mean_squared_error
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

