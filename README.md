# California Property Close Price Prediction

Predicts the final sale price (`ClosePrice`) of a California single-family home from its characteristics, using CRMLS "Sold" listing data. The best model is a tuned XGBoost regressor with **test R² = 0.873**, a median error of **8.5%**, and **82% of homes predicted within 20%** of the real price. A small Streamlit app lets you type in a home's size and get an estimate.

---

## 1. Dataset

- **Source:** CRMLS (California Regional Multiple Listing Service) closed-sale records, provided by IDX Exchange. The monthly files are named `CRMLSSold<YYYYMM>.csv` and live in the `raw/California` folder on the project's FTP server (access details are in the task document, not in this repo). The raw files are never modified; work is done on copies.
- **Coverage:** 33 monthly files, January 2024 – September 2026 (736,473 rows, 84 columns).
- **Filter:** only `PropertyType = Residential` and `PropertySubType = SingleFamilyResidence`, which leaves 371,215 rows.
- **Target:** `ClosePrice`.
- **School district boundaries (Week 6):** *California School District Areas 2024-25* from data.ca.gov (GeoJSON). Place the file at `school_districts/california_school_district_areas_2024-25.geojson` in Drive. The Week 6–8 notebooks try to download it automatically if it is missing.

## 2. Preprocessing

All steps are in `02_preprocessing.ipynb` (cleaning and split) and `04b_feature_engineering.ipynb` (new features).

**Cleaning**
- Values that cannot be real are set to missing: `ClosePrice` ≤ $10k or > $20M, `LivingArea` ≤ 100 or > 15,000 sq ft, bedrooms/bathrooms ≤ 0 or > 12, `LotSizeSquareFeet` ≤ 100 or > 1,000,000, `YearBuilt` < 1800 or > 2026.
- Rows with no valid `ClosePrice` are dropped (267 rows, 0.1%), leaving 370,948.
- Missing `LivingArea`, `BedroomsTotal`, `BathroomsTotalInteger`, `LotSizeSquareFeet` and `YearBuilt` are filled with the median (0.1%–2.1% of rows per column). Missing `City` and `PostalCode` become `"Unknown"`.

**Train/test split (time-based)**
- Test set = the most recent month (**September 2026, 11,178 homes**).
- Training set = the 24 months immediately before it (**265,372 homes**).
- The window length was chosen by testing X = 1, 2, 3, 6, 9, 12, 18 and 24 months. Test MAE barely moved (about $515k–$520k) and 24 months was lowest, so 24 was used. This is a weak preference, not a sharp optimum.

**Encoding and scaling**
- `City` and `PostalCode` are frequency-encoded (share of training sales). Numeric columns are standardized in Weeks 3–5. From Week 6 on, only Linear Regression uses scaled inputs; tree models are unaffected by scaling and use the raw values.
- All statistics (medians, frequencies, encodings, scaler) are learned from the training window only, to avoid leaking test information.

**Engineered features (Week 6)** — final set of 21 columns:

| Group | Features |
|---|---|
| Original (7) | `LivingArea`, `BedroomsTotal`, `BathroomsTotalInteger`, `LotSizeSquareFeet`, `YearBuilt`, `City_freq`, `PostalCode_freq` |
| Ratios and age | `bed_bath_ratio`, `property_age`, `sqft_per_bedroom`, `lot_to_living`, `total_rooms` |
| School district | Each home's coordinates are spatially joined to the district polygons (99.7% matched, 728 districts). Features: `District_te` (smoothed average price of the district), `District_SEDpct`, `District_ELpct`, `District_Enroll` |
| City / ZIP price level | `City_te`, `PostalCode_te` (smoothed target encoding) |
| Location | `dist_nearest_city_km` (distance to the nearest of 5 big-city centres), `nn_ppsf` and `nn_est_price` (median price per sq ft of the 20 nearest earlier sales, and that rate times the home's living area) |

Target encodings and nearest-neighbour features are computed **out-of-fold** on the training data (5 folds), so a home's own price is never used to describe itself.

## 3. Models tested

| Week | Notebook | What was done |
|---|---|---|
| 4 | `03_baseline_model.ipynb` | Linear Regression baseline on the 7 original features |
| 5 | `04_model_comparison.ipynb` | Decision Tree (depth swept 2–None, best 20) and Random Forest (100 trees, `min_samples_leaf=5`) |
| 6 | `04b_feature_engineering.ipynb` | 8 feature sets, each tested with Linear Regression, Decision Tree and Random Forest |
| 7 | `05_advanced_models.ipynb` | LightGBM and XGBoost, tuned over depth (4/6/8) × learning rate (0.05/0.10) with early stopping; validation = last 2 training months |

Tuned settings: LightGBM depth 6, learning rate 0.10, 760 trees; XGBoost depth 8, learning rate 0.05, 759 trees.

**Test R² (September 2026)**

| Model | 7 original features | 21 final features |
|---|---|---|
| Linear Regression | 0.480 | 0.827 |
| Decision Tree (depth 20) | 0.584 | 0.753 |
| Random Forest (100 trees) | 0.752 | 0.857 |
| LightGBM (tuned) | 0.808 | 0.871 |
| **XGBoost (tuned)** | 0.814 | **0.873** |

Adding the features helped every model. The biggest single jump came from the school-district price encoding (Linear Regression 0.49 → 0.68, Random Forest 0.77 → 0.82). The city/ZIP price encodings and the nearby-sales features added further gains; the nearby-sales step lifted Linear Regression from 0.74 to 0.83. The Decision Tree and Random Forest rows for the final features come from the Week 8 re-run; small differences from the Week 6 table (for example Decision Tree 0.736 there) come from tie-breaking in a deep tree.

## 4. Best results

Evaluation is in `06_evaluation.ipynb`; all numbers are saved to `metrics_summary.csv`. Test set = 11,178 homes sold in September 2026.

**Overall (XGBoost, tuned)**

| Metric | Value |
|---|---|
| R² | 0.873 |
| MAE | $177,827 |
| RMSE | $463,049 |
| MAPE | 13.2% |
| MdAPE (median absolute % error) | 8.46% |
| Within 10% of actual | 56.4% |
| Within 20% of actual | 82.1% |

Random Forest has essentially the same median error (8.44%); XGBoost has the best R², MAE and MAPE.

**By price band (XGBoost, grouped by actual sale price)**

| Price band | Homes | MdAPE | Within 10% |
|---|---|---|---|
| < $500k | 1,626 | 8.6% | 54.8% |
| $500k–$750k | 2,510 | 7.3% | 63.0% |
| $750k–$1M | 2,291 | 7.1% | 65.1% |
| $1M–$1.5M | 2,195 | 9.0% | 54.0% |
| $1.5M–$2M | 1,068 | 9.6% | 51.5% |
| > $2M | 1,488 | 12.7% | 40.6% |

The model is most accurate for mid-priced homes ($500k–$1M) and least accurate above $2M, where it tends to under-predict (median −5.3%). Grouping by actual price exaggerates this pattern somewhat. Among the 10 cities with the most test sales, error is lowest in Menifee (4.9% MdAPE), Victorville (5.2%) and Corona (6.6%) and highest in Oakland (15.7%), Los Angeles (11.6%) and San Jose (11.4%).

**What the model relies on:** `nn_est_price` (the estimate from nearby sales) carries about 82% of the feature importance; every other feature is below 2%.

## 5. Prediction app (Streamlit)

`app.py` asks for living area, bedrooms, bathrooms and lot size, and shows an estimated price with a likely range. It loads `price_model.joblib`, produced by `train_app_model.py`.

The app uses a **separate, simpler XGBoost model trained on only those four inputs**, because the full 21-feature model needs location and nearby-sales data that a user would not type in. It does not know the location, so it is much less accurate than the main model, and its likely-range is wide (in the run shown during development, the range implied a typical error of roughly 29%). The "About this model" box in the app shows the exact held-out numbers for the model you trained.

## 6. How to re-run

The notebooks are written for Google Colab with this Google Drive layout:

```
MyDrive/
├── csv/                      # the monthly CRMLSSold*.csv files (copies of the raw files)
├── output/                   # notebooks write their results here (cleaned data, metrics, model)
└── school_districts/
    └── california_school_district_areas_2024-25.geojson
```

**Analysis (run the notebooks in this order; each one mounts Drive itself)**

1. `01_exploration.ipynb` – explore the data (no outputs needed by later steps).
2. `02_preprocessing.ipynb` – cleaning and the 24-month split; writes `cleaned_data.csv`, `train.csv`, `test.csv` to `output/`.
3. `03_baseline_model.ipynb` – Linear Regression baseline.
4. `04_model_comparison.ipynb` – Decision Tree and Random Forest.
5. `04b_feature_engineering.ipynb` – feature sets 1–8; writes `feature_set_comparison.csv`.
6. `05_advanced_models.ipynb` – LightGBM / XGBoost tuning; writes `advanced_models_results.csv`. It rebuilds the Week 6 features itself.
7. `06_evaluation.ipynb` – MAPE, MdAPE, price bands, cities, importance; writes `metrics_summary.csv`.

Notes: `05` and `06` build `cleaned_data_unscaled.csv` from the files in `csv/` if it is not already in `output/`. The random forest in step 7 takes about 10 minutes; lower `RF_TREES` to 50 to speed it up. Colab needs `geopandas`, `lightgbm` and `xgboost`; the notebooks install `geopandas` if it is missing.

**Launch the app**

Locally:
```bash
pip install -r requirements.txt
python train_app_model.py --data path/to/cleaned_data_unscaled.csv --out price_model.joblib
streamlit run app.py
```
`price_model.joblib` must sit in the same folder as `app.py`.

In Colab:
```python
from google.colab import drive
drive.mount('/content/drive')
!pip install -q streamlit xgboost
!python /content/drive/MyDrive/output/train_app_model.py      # saves price_model.joblib to output/
!mkdir -p /content/app
!cp /content/drive/MyDrive/output/app.py /content/drive/MyDrive/output/price_model.joblib /content/app/
!pkill -f streamlit
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /content/cloudflared
!chmod +x /content/cloudflared
!streamlit run /content/app/app.py --server.port 8501 &>/content/streamlit.log &
!/content/cloudflared tunnel --url http://localhost:8501     # open the printed *.trycloudflare.com link
```
The app is reachable only while the last cell is running.

## 7. Limitations and next steps

- **One test month.** Results come from a single month (September 2026); a different month could score somewhat differently.
- **Reliance on nearby sales.** Most of the accuracy comes from `nn_est_price`, so predicting a home with no coordinates falls back on a statewide median rate and will be less accurate (0.3% of test homes had no usable coordinates).
- **Expensive homes.** Error is highest above $2M, where homes are more unusual; the model under-predicts there.
- **Missing details.** The model does not see condition, renovations, views, pool or other listing features.
- **App accuracy.** The four-input app is a rough guide. Adding a city selector would be the simplest improvement.
- **Untested idea.** `06_evaluation_pdf_features.ipynb` explores a larger feature list (about 78 features) and has not been verified on the real data.

## 8. Files

| File | Purpose |
|---|---|
| `01_exploration.ipynb` … `06_evaluation.ipynb` | Weekly notebooks (see section 6) |
| `metrics_summary.csv` | Overall, price-band and city metrics (45 rows) |
| `train_app_model.py` | Trains and saves the app's four-input model |
| `app.py` | Streamlit prediction app |
| `requirements.txt` | Packages for the app and training script |
| `README.md` | This file |
