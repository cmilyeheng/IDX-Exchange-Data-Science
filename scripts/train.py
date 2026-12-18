#!/usr/bin/env python3
"""
Step 2 - features, model training and tuning (Weeks 4-7).

1. Reads cleaned_data_unscaled.csv (from preprocess.py) and builds the 21 features, including the school district
   join and the out-of-fold price features.
2. Tunes LightGBM and XGBoost (depth x learning rate, early stopping on the last 2 training months).
3. Trains the five models (Linear Regression, Decision Tree, Random Forest, LightGBM, XGBoost) on the training window
   and scores them on the test month.
4. Saves the results, the test-set predictions (for evaluate.py) and the best model (for predict.py).

Example:
    python scripts/train.py --data output/cleaned_data_unscaled.csv \
        --district-file school_districts/california_school_district_areas_2024-25.geojson --out-dir output
"""
import argparse
import os
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

import pipeline
from pipeline import FINAL_FEATURES, ORIGINAL_FEATURES, SEED, score


def tune_boosting(train, features, valid_months, depths, learning_rates):
    """Grid search over depth and learning rate. The last `valid_months` months of the training window are held out
    for early stopping, so the test month is never used for tuning. Returns the table and the best row per model."""
    cutoff = train["CloseDate"].max().to_period("M") - (valid_months - 1)
    is_valid = train["CloseDate"].dt.to_period("M") >= cutoff
    inner, valid = train[~is_valid], train[is_valid]
    print(f"Tuning: fit on {len(inner):,} rows, validate on {len(valid):,} rows (from {cutoff})")

    rows = []
    for depth in depths:
        for lr in learning_rates:
            m = lgb.LGBMRegressor(n_estimators=2000, learning_rate=lr, max_depth=depth,
                                  num_leaves=min(2 ** depth - 1, 127), random_state=SEED, n_jobs=-1, verbose=-1)
            m.fit(inner[features], inner["ClosePrice"], eval_set=[(valid[features], valid["ClosePrice"])],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
            s = score(valid["ClosePrice"], m.predict(valid[features]))
            rows.append({"model": "LightGBM", "max_depth": depth, "learning_rate": lr,
                         "n_estimators": m.best_iteration_ or 2000, "valid_R2": s["R2"], "valid_MAE": s["MAE"]})

            m = xgb.XGBRegressor(n_estimators=2000, learning_rate=lr, max_depth=depth, tree_method="hist",
                                 early_stopping_rounds=50, random_state=SEED, n_jobs=-1)
            m.fit(inner[features], inner["ClosePrice"], eval_set=[(valid[features], valid["ClosePrice"])], verbose=False)
            s = score(valid["ClosePrice"], m.predict(valid[features]))
            rows.append({"model": "XGBoost", "max_depth": depth, "learning_rate": lr,
                         "n_estimators": m.best_iteration + 1, "valid_R2": s["R2"], "valid_MAE": s["MAE"]})
        print(f"  finished depth {depth}")
    tuning = pd.DataFrame(rows)
    best = tuning.loc[tuning.groupby("model")["valid_R2"].idxmax()].reset_index(drop=True)
    return tuning, best


def make_boosted(name, row):
    """Build a LightGBM / XGBoost model from a tuning row."""
    depth, lr, n = int(row["max_depth"]), row["learning_rate"], int(row["n_estimators"])
    if name == "LightGBM":
        return lgb.LGBMRegressor(n_estimators=n, learning_rate=lr, max_depth=depth, num_leaves=min(2 ** depth - 1, 127),
                                 random_state=SEED, n_jobs=-1, verbose=-1)
    return xgb.XGBRegressor(n_estimators=n, learning_rate=lr, max_depth=depth, tree_method="hist",
                            random_state=SEED, n_jobs=-1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="cleaned_data_unscaled.csv from preprocess.py")
    ap.add_argument("--district-file", required=True, help="school district boundaries (.geojson); downloaded if missing")
    ap.add_argument("--out-dir", default="output")
    ap.add_argument("--valid-months", type=int, default=2, help="last N training months used for tuning")
    ap.add_argument("--rf-trees", type=int, default=100, help="Random Forest size (use 50 for a faster run)")
    ap.add_argument("--dt-depth", type=int, default=20)
    ap.add_argument("--with-original", action="store_true",
                    help="also score every model on the 7 original features (the old-vs-new feature table)")
    ap.add_argument("--quick", action="store_true", help="tiny tuning grid, for a fast smoke test only")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # ---- load and build features ------------------------------------------------------------------------------
    data = pd.read_csv(args.data, low_memory=False)
    data["CloseDate"] = pd.to_datetime(data["CloseDate"])
    data["City"] = data["City"].fillna("Unknown")
    data["PostalCode"] = pipeline.normalize_postal(data["PostalCode"])
    print(data["split"].value_counts().to_string())

    districts = pipeline.load_districts(args.district_file)
    frame = pipeline.prepare_geo_frame(data, districts)
    train_raw, test_raw = frame[frame["split"] == "train"], frame[frame["split"] == "test"]
    print(f"Homes matched to a district: {(frame['SchoolDistrict'] != 'Unknown').mean():.1%}")

    builder = pipeline.FeatureBuilder()
    start = time.time()
    train = builder.fit_transform(train_raw)
    test = builder.transform(test_raw)
    print(f"Built features in {time.time() - start:.0f}s: {len(FINAL_FEATURES)} features, "
          f"{len(train):,} train rows, {len(test):,} test rows")
    y_train, y_test = train["ClosePrice"].to_numpy(), test["ClosePrice"].to_numpy()

    # ---- tune the two boosting models -------------------------------------------------------------------------
    depths, lrs = ([4], [0.10]) if args.quick else ([4, 6, 8], [0.05, 0.10])
    tuning, best = tune_boosting(train, FINAL_FEATURES, args.valid_months, depths, lrs)
    tuning.to_csv(os.path.join(args.out_dir, "tuning_results.csv"), index=False)
    print(best.round(4).to_string())
    best_by_name = {r["model"]: r for _, r in best.iterrows()}

    # ---- train and score the five models ----------------------------------------------------------------------
    def model_zoo():
        return {
            "Linear Regression": (LinearRegression(), True),
            f"Decision Tree (depth {args.dt_depth})": (DecisionTreeRegressor(max_depth=args.dt_depth, random_state=SEED), False),
            f"Random Forest ({args.rf_trees} trees)": (RandomForestRegressor(
                n_estimators=args.rf_trees, min_samples_leaf=5, n_jobs=-1, random_state=SEED), False),
            "LightGBM (tuned)": (make_boosted("LightGBM", best_by_name["LightGBM"]), False),
            "XGBoost (tuned)": (make_boosted("XGBoost", best_by_name["XGBoost"]), False),
        }

    feature_sets = {"Final features (21)": FINAL_FEATURES}
    if args.with_original:
        feature_sets = {"Original features (7)": ORIGINAL_FEATURES, **feature_sets}

    results, preds, fitted = [], {}, {}
    for set_name, cols in feature_sets.items():
        scaler = StandardScaler().fit(train[cols])          # only Linear Regression uses scaled inputs
        for name, (model, scaled) in model_zoo().items():
            start = time.time()
            x_tr = scaler.transform(train[cols]) if scaled else train[cols]
            x_te = scaler.transform(test[cols]) if scaled else test[cols]
            model.fit(x_tr, y_train)
            p = model.predict(x_te)
            s_test, s_train = score(y_test, p), score(y_train, model.predict(x_tr))
            results.append({"feature_set": set_name, "model": name, "train_R2": s_train["R2"], "test_R2": s_test["R2"],
                            "test_MAE": s_test["MAE"], "test_RMSE": s_test["RMSE"]})
            print(f"{set_name:<22} | {name:<28} | test R2 = {s_test['R2']:.4f} | MAE = ${s_test['MAE']:,.0f} | "
                  f"{time.time() - start:.0f}s")
            if set_name.startswith("Final"):
                preds[name], fitted[name] = p, model

    pd.DataFrame(results).to_csv(os.path.join(args.out_dir, "model_results.csv"), index=False)

    # ---- save predictions for evaluate.py and the best model for predict.py -----------------------------------
    pred_df = pd.DataFrame({"ClosePrice": y_test, "City": test["City"].to_numpy()})
    for name, p in preds.items():
        pred_df[name] = p
    pred_df.to_csv(os.path.join(args.out_dir, "test_predictions.csv"), index=False)

    final = [r for r in results if r["feature_set"].startswith("Final")]
    best_name = max(final, key=lambda r: r["test_R2"])["model"]
    print(f"Best model on the test month: {best_name}")
    joblib.dump({"model": fitted[best_name], "model_name": best_name, "features": FINAL_FEATURES, "builder": builder,
                 "test_R2": float(max(r["test_R2"] for r in final)), "n_train": len(train)},
                os.path.join(args.out_dir, "model_bundle.joblib"))
    print("Saved model_results.csv, tuning_results.csv, test_predictions.csv and model_bundle.joblib")


if __name__ == "__main__":
    main()
