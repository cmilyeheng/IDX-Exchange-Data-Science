#!/usr/bin/env python3
"""
Step 4 - prediction (Week 1 task, step 6).

Predicts the close price of one single-family home with the full 21-feature model saved by train.py. The location
(latitude / longitude) matters most: it is used for the school district and the nearby-sales estimate. Without it
the prediction falls back on statewide medians and is much less accurate.

Example:
    python scripts/predict.py --bundle output/model_bundle.joblib \
        --district-file school_districts/california_school_district_areas_2024-25.geojson \
        --living-area 1800 --bedrooms 3 --bathrooms 2 --lot-size 6000 --year-built 1985 \
        --city "San Diego" --zip 92101 --lat 32.7157 --lon -117.1611
"""
import argparse
from datetime import date

import joblib
import numpy as np
import pandas as pd

import pipeline


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True, help="model_bundle.joblib from train.py")
    ap.add_argument("--district-file", required=True, help="school district boundaries (.geojson)")
    ap.add_argument("--living-area", type=float, required=True, help="sq ft")
    ap.add_argument("--bedrooms", type=float, required=True)
    ap.add_argument("--bathrooms", type=float, required=True)
    ap.add_argument("--lot-size", type=float, required=True, help="sq ft")
    ap.add_argument("--year-built", type=float, required=True)
    ap.add_argument("--city", default="Unknown")
    ap.add_argument("--zip", default="Unknown", help="postal code")
    ap.add_argument("--lat", type=float, default=np.nan)
    ap.add_argument("--lon", type=float, default=np.nan)
    args = ap.parse_args()

    bundle = joblib.load(args.bundle)
    home = pd.DataFrame([{
        "ClosePrice": np.nan, "CloseDate": pd.Timestamp(date.today()),
        "LivingArea": args.living_area, "BedroomsTotal": args.bedrooms, "BathroomsTotalInteger": args.bathrooms,
        "LotSizeSquareFeet": args.lot_size, "YearBuilt": args.year_built,
        "City": args.city, "PostalCode": str(args.zip), "Latitude": args.lat, "Longitude": args.lon,
    }])
    home["PostalCode"] = pipeline.normalize_postal(home["PostalCode"])

    if np.isnan(args.lat) or np.isnan(args.lon):
        print("Warning: no coordinates given, so district and nearby-sales features use statewide medians.")

    districts = pipeline.load_districts(args.district_file)
    frame = pipeline.prepare_geo_frame(home, districts)
    features = bundle["builder"].transform(frame)[bundle["features"]]
    price = float(bundle["model"].predict(features)[0])

    print(f"Model: {bundle['model_name']} (test R2 {bundle['test_R2']:.3f})")
    print(f"District matched: {frame['SchoolDistrict'].iloc[0]}")
    print(f"Predicted close price: ${price:,.0f}")


if __name__ == "__main__":
    main()
