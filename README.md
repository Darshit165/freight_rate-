# Freight Rate Prediction & Market Forecasting Pipeline

An end-to-end machine learning solution for predicting truckload spot freight rates (`posted_rate`) across 48,000 historical loads (Jan–Oct 2025) and forecasting December 2025 lane pricing (`Lexington, KY → Fort Wayne, IN`).

---

## 1. Repository Structure

```text
frighte rate assesment/
├── artefacte/
│   ├── train_clean.csv                     # Cleaned Jan–Oct 2025 training data (47,417 rows, 0 nulls)
│   ├── val_clean.csv                       # Cleaned Nov–Dec 2025 validation features (12,000 rows, 0 nulls)
│   ├── december_clean.csv                  # Cleaned Dec 2025 Lexington → Fort Wayne lane features (31 rows)
│   ├── freight_rate_tuned_ensemble.joblib  # Serialized 50/50 LightGBM + XGBoost ensemble bundle
│   ├── validation_predictions.csv          # Final Nov–Dec 2025 predictions (12,000 rows)
│   └── december_predictions.csv            # Final Dec 2025 daily lane forecast (31 rows)
├── data/
│   ├── train-test.csv                      # Raw training dataset (48,000 loads)
│   ├── validation.csv                      # Raw validation dataset (12,000 loads)
│   └── december-chart-inputs.csv           # Fixed-lane December 2025 input template (31 days)
├── notebook/
│   └── freight_rate.ipynb                  # Interactive EDA, experimentation, and validation notebook
├── scorer_result/
│   └── candidate_december.png              # Validated December 2025 daily forecast chart
├── main.py                                 # Step 1–3: Data cleaning, feature engineering, chronological CV, tuning & model serialization
├── prediction.py                           # Step 4: Standalone inference script loading saved ensemble to export CSV deliverables
├── score.py                                # Official schema validator and December forecast chart generator
├── requirements.txt                        # Python dependencies
└── README.md                               # Project documentation
```

---

## 2. Methodology & Engineering Highlights

### A. Domain-Driven Data Cleaning (`main.py`)
* **Sign-Flipped Weights:** Repaired 292 negative weight entries in training (and 145 in validation) by recording `is_neg_weight` binary flags prior to applying `.abs()`.
* **Leakage-Free Missing Value Imputation:** Imputed 300 missing `weight` values using equipment-specific medians learned strictly from training (`Dry Van`: 31,444 lbs, `Flatbed`: 31,532.5 lbs, `Reefer`: 31,577 lbs). Imputed 374 missing `market_index` entries via exact calendar-date medians with a day-of-week median fallback (`dow_medians`), preserving binary missingness indicators (`weight_missing`, `market_index_missing`).
* **Target Normalization & Outlier Filtering:** Because `distance` correlates at $r = 0.98$ with `posted_rate`, normalizing the target to `rate_per_mile = posted_rate / distance` isolates equipment, weight, lane, and market regime effects. Filtering extreme non-market noise ($<\$0.80/\text{mi}$ and $>\$5.00/\text{mi}$) retained 47,417 clean loads (98.8% of raw data).

### B. Feature Engineering (`main.py` & `prediction.py`)
* **Non-Linear Pricing Signals:** `quote_dev_from_2 = |quote_signal - 2.0|` captures symmetric V-shaped pricing spikes when quote signals deviate from baseline; `market_x_quote` models multiplicative market tightness.
* **Distance Decay & Load Dynamics:** `log_distance`, `inv_distance` ($1/\text{distance}$), and `is_heavy_load` ($\text{weight} \ge 40,000\text{ lbs}$) capture short-haul fixed-cost premiums and heavy-haul surcharges.
* **Cyclical Calendar & Geospatial Geometry:** `dow_sin`, `dow_cos`, and `is_weekend` capture smooth mid-week rate peaks and weekend dips; `haversine_miles`, `circuity_ratio` ($\text{distance} / \text{haversine\_miles}$), `delta_lat`, `delta_lon`, and `lane` capture corridor routing geometry.

### C. Chronological Validation & Model Selection
To prevent temporal data leakage across shifting 2025 market regimes, models were evaluated on a strict **chronological holdout split** (**Jan–Aug 2025** training: 38,013 rows vs. **Sep–Oct 2025** holdout: 9,404 rows):

| Model Architecture | Target `rate_per_mile` $R^2$ | Total `posted_rate` $R^2$ | Validation MAE ($) | Validation RMSE ($) |
| :--- | :---: | :---: | :---: | :---: |
| **Ridge Regression (Baseline)** | — | 0.9855 | $56.14 | $166.98 |
| **XGBoost Regressor** | 0.8372 | 0.9850 | $55.69 | $169.89 |
| **LightGBM Regressor** | 0.8464 | 0.9856 | $56.74 | $166.67 |
| **50/50 LightGBM + XGBoost Ensemble** | **0.8468** | **0.9856** | **$55.69–$56.74** | **$166.67** |

---

## 3. Quickstart & Reproducibility

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run training, chronological validation, tuning, and model serialization:**
   ```bash
   python main.py
   ```

3. **Run standalone inference to generate prediction CSVs:**
   ```bash
   python prediction.py
   ```

4. **Validate deliverables and generate the December 2025 forecast chart:**
   ```bash
   python score.py --predictions artefacte/validation_predictions.csv --december-predictions artefacte/december_predictions.csv --output-dir scorer_result
   ```