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



