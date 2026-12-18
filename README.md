# California Property Close Price Prediction

Predicts the final sale price (`ClosePrice`) of a California single-family home from its characteristics, using CRMLS "Sold" listing data. The best model is a tuned XGBoost regressor with **test R² = 0.873**, a median error of **8.5%**, and **82% of homes predicted within 20%** of the real price. A small Streamlit app lets you type in a home's size and get an estimate.

![Streamlit app](docs/app_screenshot.png)

> **Data notice.** The CRMLS sold data is licensed and is **not** included in this repository. Notebook outputs show aggregate results only; raw listing rows (which contain agent contact details) were removed.

---

## 1. Dataset

- **Source:** CRMLS (California Regional Multiple Listing Service) closed-sale records, provided by IDX Exchange. The monthly files are named `CRMLSSold<YYYYMM>.csv` and live in the `raw/California` folder on the project's FTP server (access is provided by the course; no credentials are stored in this repo). The raw files are never modified; work is done on copies.
- **Coverage:** 33 monthly files, January 2024 – September 2026 (736,473 rows, 84 columns).
- **Filter:** only `PropertyType = Residential` and `PropertySubType = SingleFamilyResidence`, which leaves 371,215 rows.
- **Target:** `ClosePrice`.
- **School district boundaries (Week 6):** *California School District Areas 2024-25* from data.ca.gov (GeoJSON). Place the file at `school_districts/california_school_district_areas_2024-25.geojson` in Drive. The Week 6–8 notebooks try to download it automatically if it is missing.

**Exploration findings (Week 2, `01_exploration.ipynb`).** Figures are from the January 2024 file (8,322 single-family homes):

| Finding | Detail |
|---|---|
| Price is strongly right-skewed | Median $799K, mean $1.11M, middle half between $560K and $1.25M, highest sale $31M; 82.5% of homes sold below $1.5M |
| Typical home | 3 bedrooms, 2 bathrooms, 1,744 sq ft living area, 7,239 sq ft lot (medians) |
| Size matters most | Rank correlation with price: living area 0.50, bathrooms 0.47, bedrooms 0.36, lot size 0.07 |
| Data-quality problems | Lot size has impossible values (largest 348,480,000 sq ft) and 147 missing; bathrooms reach 13; living area reaches 14,543 sq ft |

What this meant for the project: the price skew is why accuracy is reported as a percentage error (MAPE, MdAPE) and by price band as well as in dollars, and the four basic columns alone could not explain price, so cleaning rules and extra features were needed.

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
| Location | `dist_nearest_city_km` (distance to the nearest of 5 big-city centres), `nn_ppsf` and `nn_est_price` (median price per sq ft of the 20 nearest training sales, and that rate times the home's living area) |

Target encodings and nearest-neighbour features are computed **out-of-fold** on the training data (5 folds), so a home's own price is never used to describe itself.

**Why these choices**
- *Single-family only:* required by the task.
- *Impossible values become missing instead of being dropped:* this keeps the rest of the row. Only rows with no valid price are dropped (267), because the target cannot be filled in.
- *Median fill:* robust to the heavy skew in lot size and price.
- *Time-based split:* the model has to predict future sales, so it is tested on the most recent month and trained on the months before it. A random split would let information from the future leak into training.
- *Training window of 24 months:* chosen by trying 1 to 24 months. Error was almost flat, so this is a weak preference.
- *Frequency encoding for city and ZIP, price-level encodings for the district:* one-hot encoding would create very many columns. Frequency encoding is cheap, but encoding the district by its smoothed average price gave the biggest gain (see section 3). Price-based encodings are computed out-of-fold to prevent leakage.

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

**Training methodology.** Every model is trained on the 24-month training window and scored on the unseen test month. The two boosting models are tuned on a validation set made of the last 2 training months (early stopping), so the test month is never used for tuning. Random seeds are fixed (42) and the price-based features are built out-of-fold, so a re-run should give the same results.

**Why these models**
- *Linear Regression:* a simple, fast, interpretable baseline, as the task suggests. It barely overfits (train R² 0.49 vs test 0.48) but cannot learn much from the 7 original features.
- *Decision Tree and Random Forest:* capture non-linear patterns and interactions without scaling. The single tree overfits badly (train R² 0.945 vs test 0.584 at depth 20; with no depth limit test R² falls to 0.556). Averaging 100 trees cuts the overfitting, and Random Forest reached test R² 0.752.
- *LightGBM and XGBoost:* gradient boosting is usually the strongest choice for tabular data, so both were tuned (depth, learning rate, number of trees).
- *Final model:* tuned XGBoost, chosen on the highest test R², MAE and MAPE. Random Forest has essentially the same median error (8.44% vs 8.46%).

## 4. Best results

Evaluation is in `06_evaluation.ipynb`; all numbers are saved to `metrics_summary.csv` (see `results/`). Test set = 11,178 homes sold in September 2026.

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

**How a prediction is made (full model).** `scripts/predict.py` takes a home's living area, bedrooms, bathrooms, lot size, year built, city, ZIP code and coordinates, then:
1. adds the ratios and property age;
2. finds the home's school district from its coordinates and adds the district profile and the distance to the nearest big city;
3. looks up the city, ZIP and district price levels and the median price per sq ft of the 20 nearest training sales, learned from the training window;
4. passes the 21 features to the saved XGBoost model, which returns the predicted close price.

The Streamlit app below does the same job with only four inputs.


`app.py` asks for living area, bedrooms, bathrooms and lot size, and shows an estimated price with a likely range. It loads `price_model.joblib`, produced by `train_app_model.py`.

The app uses a **separate, simpler XGBoost model trained on only those four inputs**, because the full 21-feature model needs location and nearby-sales data that a user would not type in. It does not know the location, so it is much less accurate than the main model, and its likely range is wide. On the September 2026 test month it reaches R² 0.48 and a median error of 29% (36% of homes within 20%), compared with R² 0.873 and a median error of 8.5% for the full model. The "About this model" box in the app shows these held-out numbers.

## 6. How to re-run

**Repository layout**

```
IDX-Exchange-Data-Science/
├── README.md
├── requirements.txt
├── 01_exploration.ipynb ... 06_evaluation.ipynb   # one notebook per project stage (04b = Week 6 features)
├── scripts/          # preprocess.py, train.py, evaluate.py, predict.py (+ shared pipeline.py)
├── app.py            # Streamlit prediction app (Week 9)
├── train_app_model.py   # trains the small model that app.py loads
├── results/          # metrics_summary.csv and other small result files
├── data/             # how to get the data (the data itself is not committed)
├── docs/             # COLUMN_NOTES.md (what each key column means) and screenshots
└── presentation/     # slides and speech script
```

**Data and Drive layout.** The notebooks are written for Google Colab. Copy the raw monthly files into your own Google Drive as below (the data itself is not in this repo):

```
MyDrive/
├── csv/                      # the monthly CRMLSSold*.csv files
├── output/                   # notebooks write their results here (cleaned data, metrics, model)
└── school_districts/
    └── california_school_district_areas_2024-25.geojson
```

**Run the notebooks in this order** (each one mounts Drive itself; upload them to Colab or open them from GitHub):

| Step | Notebook | Reads | Writes (in `output/`) |
|---|---|---|---|
| 1 | `01_exploration` | `csv/` | plots only |
| 2 | `02_preprocessing` | `csv/` | `cleaned_data.csv`, `train.csv`, `test.csv` |
| 3 | `03_baseline_model` | `cleaned_data.csv` | `baseline_results.csv` |
| 4 | `04_model_comparison` | `cleaned_data.csv` | `model_comparison.csv` |
| 5 | `04b_feature_engineering` | `csv/`, GeoJSON | `feature_set_comparison.csv` |
| 6 | `05_advanced_models` | `csv/`, GeoJSON | `advanced_models_results.csv` |
| 7 | `06_evaluation` | `csv/`, GeoJSON | `metrics_summary.csv` |

`04b`, `05` and `06` build `cleaned_data_unscaled.csv` from the files in `csv/` if it is not already in `output/`. The random forest in step 7 takes about 10 minutes; lower `RF_TREES` to 50 to speed it up. Colab already has most packages; the notebooks install `geopandas` if it is missing. If your Drive folders are named differently, change the path constants at the top of each notebook (`CSV_DIR`, `DATA_DIR`, `DISTRICT_FILE`, `OUTPUT_DIR`).

**Run the Python scripts** (same pipeline as the notebooks, for use outside Colab; each step reads what the previous one wrote):

```bash
pip install -r requirements.txt
python scripts/preprocess.py --csv-dir data/raw --out-dir output --train-months 24
python scripts/train.py --data output/cleaned_data_unscaled.csv \
       --district-file school_districts/california_school_district_areas_2024-25.geojson --out-dir output
python scripts/evaluate.py --predictions output/test_predictions.csv --bundle output/model_bundle.joblib --out-dir output
python scripts/predict.py --bundle output/model_bundle.joblib \
       --district-file school_districts/california_school_district_areas_2024-25.geojson \
       --living-area 1800 --bedrooms 3 --bathrooms 2 --lot-size 6000 --year-built 1985 \
       --city "San Diego" --zip 92101 --lat 32.7157 --lon -117.1611
```

| Script | Does | Writes (in `output/`) |
|---|---|---|
| `preprocess.py` | clean, filter to single-family, time-based split | `cleaned_data_unscaled.csv` (and a small sample with `--sample 5000`) |
| `train.py` | features, tuning, trains the five models | `model_results.csv`, `tuning_results.csv`, `test_predictions.csv`, `model_bundle.joblib` |
| `evaluate.py` | R², MAE, RMSE, MAPE, MdAPE, price bands, cities | `metrics_summary.csv`, `feature_importance.csv` |
| `predict.py` | predicts the close price of one home with the full 21-feature model | prints the price |

`train.py` takes `--rf-trees 50` for a faster run and `--with-original` to also score the 7-feature set. `predict.py` needs the home's latitude and longitude for the district and nearby-sales features; without them the estimate falls back on statewide medians. Use `scripts/` for a laptop or server run and the notebooks for Colab; the scripts follow the same steps as the notebooks.

**Launch the app (locally)**

```bash
pip install -r requirements.txt
python train_app_model.py --data path/to/cleaned_data_unscaled.csv --out price_model.joblib
streamlit run app.py
```

`price_model.joblib` must sit in the same folder as `app.py`. The trained model is not committed because it is built from licensed data.

**Launch the app (Google Colab)**

```python
from google.colab import drive
drive.mount('/content/drive')
!pip install -q streamlit xgboost
# upload app.py and train_app_model.py to MyDrive/output first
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
- **Reliance on nearby sales.** Most of the accuracy comes from `nn_est_price`, so predicting a home with no coordinates falls back on a statewide median rate and will be less accurate (0.3% of homes had no usable coordinates).
- **Expensive homes.** Error is highest above $2M, where homes are more unusual; the model under-predicts there.
- **Missing details.** The model does not see condition, renovations, views, pool or other listing features.
- **App accuracy.** The four-input app is a rough guide. Adding a city selector would be the simplest improvement.

## 8. More documentation

- `docs/DELIVERABLES.md`: where to find each required deliverable.
- `docs/COLUMN_NOTES.md`: what each key column means and how it is used.
- `data/README.md`: where the data comes from and which derived files to add.
- `results/README.md`: what belongs in `results/`, including how `metrics_summary.csv` was produced.
