"""
Week 9 - train the small model that the Streamlit app uses.

The app only asks for 4 inputs, so this model is trained on just those 4 columns
(not the 21 Week 6-8 features, which need neighbour sales, school districts, etc.).

Run in Colab (after mounting Drive):
    !python train_app_model.py
or locally, from the repository root:
    python train_app_model.py --data path/to/cleaned_data_unscaled.csv --out price_model.joblib
"""
import argparse
import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_absolute_error

DEFAULT_DATA = "/content/drive/MyDrive/output/cleaned_data_unscaled.csv"
DEFAULT_OUT = "/content/drive/MyDrive/output/price_model.joblib"

# column in the data -> label shown in the app
FEATURES = ["LivingArea", "BedroomsTotal", "BathroomsTotalInteger", "LotSizeSquareFeet"]
TARGET = "ClosePrice"


def make_model():
    return XGBRegressor(
        n_estimators=600, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.9, random_state=42, n_jobs=-1,
    )


def main(data_path, out_path):
    cols = FEATURES + [TARGET] + (["CloseDate"] if "CloseDate" in pd.read_csv(data_path, nrows=0).columns else [])
    df = pd.read_csv(data_path, usecols=cols)
    for c in FEATURES + [TARGET]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=FEATURES + [TARGET])
    df = df[(df[TARGET] > 0) & (df["LivingArea"] > 0)]
    print("rows used:", len(df))

    # Same idea as Weeks 6-8: hold out the most recent month for an honest check.
    if "CloseDate" in df.columns:
        d = pd.to_datetime(df["CloseDate"], errors="coerce")
        test_mask = d.dt.to_period("M") == d.max().to_period("M")
        print("test month:", d.max().to_period("M"))
    else:
        test_mask = pd.Series(np.random.RandomState(42).rand(len(df)) < 0.05, index=df.index)
        print("no CloseDate column - using a random 5% test split")
    train, test = df[~test_mask], df[test_mask]

    # Train on log(price) so a 10% miss counts the same on a $400k and a $2M home.
    model = make_model().fit(train[FEATURES], np.log(train[TARGET]))
    pred = np.exp(model.predict(test[FEATURES]))
    ape = (pred - test[TARGET]).abs() / test[TARGET]
    metrics = {
        "test_R2": float(r2_score(test[TARGET], pred)),
        "test_MAE": float(mean_absolute_error(test[TARGET], pred)),
        "test_MdAPE_pct": float(ape.median() * 100),
        "test_within_20pct": float((ape <= 0.20).mean() * 100),
        "n_train": int(len(train)), "n_test": int(len(test)),
    }
    print({k: round(v, 3) for k, v in metrics.items()})

    # Refit on everything so the app uses the latest sales too.
    final = make_model().fit(df[FEATURES], np.log(df[TARGET]))

    # Typical ranges, used by the app to warn about unusual inputs.
    ranges = {c: [float(df[c].quantile(0.01)), float(df[c].quantile(0.99))] for c in FEATURES}
    joblib.dump({"model": final, "features": FEATURES, "log_target": True,
                 "metrics": metrics, "ranges": ranges}, out_path)
    print("saved", out_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args()
    main(a.data, a.out)
