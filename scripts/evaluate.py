#!/usr/bin/env python3
"""
Step 3 - evaluation (Week 8).

Reads test_predictions.csv (from train.py) and computes R2, MAE, RMSE, MAPE, MdAPE, the signed error and the share
of homes within 10% / 20% - overall, by price band and for the ten cities with the most test sales. Also saves the
feature importance of the best model if model_bundle.joblib is available.

Writes metrics_summary.csv.

Example:
    python scripts/evaluate.py --predictions output/test_predictions.csv --out-dir output
"""
import argparse
import os

import joblib
import numpy as np
import pandas as pd

import pipeline
from pipeline import BAND_EDGES, BAND_LABELS, metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", required=True, help="test_predictions.csv from train.py")
    ap.add_argument("--bundle", default=None, help="model_bundle.joblib (optional, for feature importance)")
    ap.add_argument("--out-dir", default="output")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    pred = pd.read_csv(args.predictions)
    y = pred["ClosePrice"].to_numpy()
    model_cols = [c for c in pred.columns if c not in ("ClosePrice", "City")]
    preds = {c: pred[c].to_numpy() for c in model_cols}

    # ---- overall -----------------------------------------------------------------------------------------------
    overall = pd.DataFrame({name: metrics(y, p, with_r2=True) for name, p in preds.items()}).T
    overall = overall[["R2", "MAE", "RMSE", "MAPE_pct", "MdAPE_pct", "median_signed_pct_error",
                       "within_10pct", "within_20pct"]].sort_values("MdAPE_pct")
    print(overall.round(3).to_string())
    focus = overall["R2"].idxmax()
    print(f"\nBest R2: {focus} | lowest MAPE: {overall['MAPE_pct'].idxmin()} | "
          f"lowest MdAPE: {overall['MdAPE_pct'].idxmin()}")

    # ---- price bands -------------------------------------------------------------------------------------------
    band = np.asarray(pd.cut(y, bins=BAND_EDGES, labels=BAND_LABELS).astype(str))
    rows = []
    for name, p in preds.items():
        for b in BAND_LABELS:
            m = band == b
            if m.sum():
                rows.append({"model": name, "group": b, **metrics(y[m], p[m])})
    band_all = pd.DataFrame(rows)
    band_all["share_of_test_pct"] = band_all["n"] / len(y) * 100
    print(f"\nMdAPE by price band ({focus}):")
    print(band_all[band_all["model"] == focus].set_index("group")[["n", "MdAPE_pct", "median_signed_pct_error"]]
          .round(2).to_string())

    # ---- top-10 cities by number of test sales (best model) ----------------------------------------------------
    city = pred["City"].astype(str).to_numpy()
    top = pd.Series(city).value_counts().drop("Unknown", errors="ignore").head(10).index
    city_df = pd.DataFrame([{"group": c, **metrics(y[city == c], preds[focus][city == c])} for c in top])
    city_df["model"] = focus

    # ---- metrics_summary.csv (same layout as the Week 8 notebook) ----------------------------------------------
    cols = ["section", "model", "group", "n", "share_of_test_pct", "R2", "MAE", "RMSE", "MAPE_pct", "MdAPE_pct",
            "median_signed_pct_error", "within_10pct", "within_20pct"]
    part_overall = overall.reset_index().rename(columns={"index": "model"})
    part_overall["group"], part_overall["n"] = "All test homes", len(y)
    part_overall.insert(0, "section", "overall")
    part_band = band_all.copy()
    part_band.insert(0, "section", "price_band")
    part_city = city_df.copy()
    part_city.insert(0, "section", "city")
    summary = pd.concat([part_overall, part_band, part_city], ignore_index=True).reindex(columns=cols)
    out = os.path.join(args.out_dir, "metrics_summary.csv")
    summary.to_csv(out, index=False)
    print(f"\nSaved {out} {summary.shape}")

    # ---- feature importance of the saved model -----------------------------------------------------------------
    if args.bundle and os.path.exists(args.bundle):
        bundle = joblib.load(args.bundle)
        model = bundle["model"]
        if hasattr(model, "feature_importances_"):
            imp = pd.Series(model.feature_importances_, index=bundle["features"])
            imp = (imp / imp.sum()).sort_values(ascending=False)
            imp.to_csv(os.path.join(args.out_dir, "feature_importance.csv"), header=["importance"])
            print("\nTop features:\n" + imp.head(10).round(4).to_string())


if __name__ == "__main__":
    main()
