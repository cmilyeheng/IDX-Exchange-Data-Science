#!/usr/bin/env python3
"""
Step 1 - preprocessing (Week 3).

Reads the monthly CRMLSSold*.csv files, keeps single-family homes, sets impossible values to missing, drops rows
with no valid price, fills the other gaps, and splits by time: test = most recent month, train = the X months before.

Writes cleaned_data_unscaled.csv (the input of train.py).

Example:
    python scripts/preprocess.py --csv-dir data/raw --out-dir output --train-months 24
"""
import argparse
import os

import pipeline


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv-dir", required=True, help="folder with the CRMLSSold*.csv files (copies of the raw files)")
    ap.add_argument("--out-dir", default="output", help="where to write cleaned_data_unscaled.csv")
    ap.add_argument("--train-months", type=int, default=24, help="length X of the training window in months")
    ap.add_argument("--sample", type=int, default=0,
                    help="also write cleaned_data_sample.csv with this many random rows (small enough for GitHub)")
    args = ap.parse_args()

    df = pipeline.build_cleaned_data(args.csv_dir, args.train_months)
    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, "cleaned_data_unscaled.csv")
    df.to_csv(out, index=False)
    print(f"Saved {out} ({len(df):,} rows)")
    print(df["split"].value_counts().to_string())

    if args.sample:
        sample_path = os.path.join(args.out_dir, "cleaned_data_sample.csv")
        df.sample(min(args.sample, len(df)), random_state=pipeline.SEED).to_csv(sample_path, index=False)
        print(f"Saved {sample_path}")


if __name__ == "__main__":
    main()
