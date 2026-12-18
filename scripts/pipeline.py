"""
Shared code for the California close-price project.

The four command-line scripts (preprocess.py, train.py, evaluate.py, predict.py) all import from here so the
cleaning rules, features and metrics are defined once. The logic is the same as in the notebooks
(02_preprocessing, 04b_feature_engineering, 05_advanced_models, 06_evaluation).
"""
import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.neighbors import BallTree

SEED = 42

# Raw columns that are read from the CRMLSSold files (everything else is ignored).
RAW_COLUMNS = [
    "ClosePrice", "CloseDate", "PropertyType", "PropertySubType", "LivingArea", "BedroomsTotal",
    "BathroomsTotalInteger", "LotSizeSquareFeet", "YearBuilt", "City", "PostalCode",
    "Latitude", "Longitude", "latfilled", "lonfilled",
]
NUMERIC_BASE = ["LivingArea", "BedroomsTotal", "BathroomsTotalInteger", "LotSizeSquareFeet", "YearBuilt"]

# Values outside these (low, high) limits cannot be real and are set to missing (rules from Week 3).
# The bounds are exclusive on the low side except YearBuilt, as in the notebook.
VALID_RANGES = {
    "ClosePrice": (10_000, 20_000_000),
    "LivingArea": (100, 15_000),
    "BedroomsTotal": (0, 12),
    "BathroomsTotalInteger": (0, 12),
    "LotSizeSquareFeet": (100, 1_000_000),
}

# The 21 features used by the final models (set 8 from Week 6).
ORIGINAL_FEATURES = NUMERIC_BASE + ["City_freq", "PostalCode_freq"]
FINAL_FEATURES = (
    NUMERIC_BASE
    + ["City_freq", "PostalCode_freq", "bed_bath_ratio", "property_age", "District_te", "City_te", "PostalCode_te",
       "sqft_per_bedroom", "lot_to_living", "total_rooms", "District_SEDpct", "District_ELpct", "District_Enroll",
       "dist_nearest_city_km", "nn_ppsf", "nn_est_price"]
)

# Centres of five big cities, used for the distance feature.
CITY_CENTERS = {
    "Los Angeles": (34.0522, -118.2437), "San Francisco": (37.7749, -122.4194), "San Diego": (32.7157, -117.1611),
    "San Jose": (37.3382, -121.8863), "Sacramento": (38.5816, -121.4944),
}

DISTRICT_URL = "https://gis.data.ca.gov/api/download/v1/items/b0e3b936426a47ce9d9a2e77e2bb86cc/geojson?layers=0"

# Price bands used in the evaluation.
BAND_EDGES = [0, 500_000, 750_000, 1_000_000, 1_500_000, 2_000_000, np.inf]
BAND_LABELS = ["< $500k", "$500k-750k", "$750k-1M", "$1M-1.5M", "$1.5M-2M", "> $2M"]


# --------------------------------------------------------------------------------------------------------------
# Step 1: cleaning and the time-based split (Week 3)
# --------------------------------------------------------------------------------------------------------------
def build_cleaned_data(csv_dir, train_months=24):
    """Read the monthly CRMLSSold files, clean them and split by time.

    Test set = the most recent month. Training set = the `train_months` months immediately before it.
    Returns one DataFrame with a `split` column ("train" / "test").
    """
    files = sorted(glob.glob(os.path.join(csv_dir, "CRMLSSold*.csv")))
    if not files:
        raise FileNotFoundError(f"No CRMLSSold*.csv files found in {csv_dir}")
    print(f"Found {len(files)} files")
    raw = pd.concat([pd.read_csv(f, usecols=lambda c: c in RAW_COLUMNS, low_memory=False) for f in files],
                    ignore_index=True)
    print(f"Loaded {len(raw):,} rows")

    # Only single-family homes (task requirement).
    raw = raw[(raw["PropertyType"] == "Residential") & (raw["PropertySubType"] == "SingleFamilyResidence")].copy()
    raw["CloseDate"] = pd.to_datetime(raw["CloseDate"], errors="coerce")
    print(f"Rows after filtering to Residential / SingleFamilyResidence: {len(raw):,}")

    # Impossible values become missing.
    for col, (low, high) in VALID_RANGES.items():
        bad = (raw[col] <= low) | (raw[col] > high)
        print(f"{col}: {bad.sum():,} impossible values set to missing")
        raw.loc[bad, col] = np.nan
    bad_year = (raw["YearBuilt"] < 1800) | (raw["YearBuilt"] > 2026)
    print(f"YearBuilt: {bad_year.sum():,} impossible values set to missing")
    raw.loc[bad_year, "YearBuilt"] = np.nan

    # Drop rows without a valid target, then fill the remaining gaps.
    before = len(raw)
    raw = raw[raw["ClosePrice"].notna()].copy()
    print(f"Dropped {before - len(raw):,} rows with no valid ClosePrice")
    for col in NUMERIC_BASE:
        raw[col] = raw[col].fillna(raw[col].median())
    raw["City"] = raw["City"].fillna("Unknown")
    raw["PostalCode"] = normalize_postal(raw["PostalCode"])

    # Time-based split.
    month = raw["CloseDate"].dt.to_period("M")
    test_month = month.max()
    window_start = (test_month - train_months).to_timestamp()
    window_end = test_month.to_timestamp()
    test_part = raw[month == test_month]
    train_part = raw[(raw["CloseDate"] >= window_start) & (raw["CloseDate"] < window_end)]

    keep = [c for c in RAW_COLUMNS if c in raw.columns and c not in ("PropertyType", "PropertySubType")]
    out = pd.concat([train_part[keep].assign(split="train"), test_part[keep].assign(split="test")],
                    ignore_index=True)
    print(f"Test month: {test_month} ({len(test_part):,} rows); training window: {train_months} months "
          f"({len(train_part):,} rows)")
    return out


def normalize_postal(series):
    """ZIP codes as clean strings ('92101', not '92101.0'); missing -> 'Unknown'."""
    s = series.astype(str).str.replace(r"\.0$", "", regex=True)
    return s.where(series.notna(), "Unknown").replace({"nan": "Unknown", "None": "Unknown"})


# --------------------------------------------------------------------------------------------------------------
# Step 2: features that do not use the target (Week 6)
# --------------------------------------------------------------------------------------------------------------
def add_basic_features(df):
    """Bed/bath ratio, property age and size ratios."""
    df["bed_bath_ratio"] = df["BedroomsTotal"] / df["BathroomsTotalInteger"]
    df["property_age"] = (df["CloseDate"].dt.year - df["YearBuilt"]).clip(lower=0)
    df["sqft_per_bedroom"] = df["LivingArea"] / df["BedroomsTotal"]
    df["lot_to_living"] = df["LotSizeSquareFeet"] / df["LivingArea"]
    df["total_rooms"] = df["BedroomsTotal"] + df["BathroomsTotalInteger"]
    return df


def _in_california(lat, lon):
    return lat.between(32.0, 42.5) & lon.between(-125.0, -114.0)


def clean_coordinates(df):
    """Create numeric `lat` / `lon` columns, recovering from latfilled/lonfilled where possible."""
    df["lat"] = pd.to_numeric(df["Latitude"], errors="coerce")
    df["lon"] = pd.to_numeric(df["Longitude"], errors="coerce")
    good = _in_california(df["lat"], df["lon"])
    if {"latfilled", "lonfilled"}.issubset(df.columns):
        lat2 = pd.to_numeric(df["latfilled"], errors="coerce")
        lon2 = pd.to_numeric(df["lonfilled"], errors="coerce")
        can_fill = ~good & _in_california(lat2, lon2)
        df["lat"] = np.where(can_fill, lat2, df["lat"])
        df["lon"] = np.where(can_fill, lon2, df["lon"])
        good = _in_california(df["lat"], df["lon"])
    df["lat"] = np.where(good, df["lat"], np.nan)
    df["lon"] = np.where(good, df["lon"], np.nan)
    df["lat"] = df["lat"].astype(float)
    df["lon"] = df["lon"].astype(float)
    return df


def _find_col(gdf, wanted):
    """Find a column by name, allowing the 10-character shortened names used in shapefiles."""
    wanted = wanted.lower()
    for c in gdf.columns:
        low = c.lower()
        if low == wanted or (len(low) >= 8 and wanted.startswith(low)):
            return c
    return None


def load_districts(district_file):
    """Load the CA School District Areas 2024-25 boundaries.

    Returns (polygons, key_column, {source_column: feature_name}). High school districts are dropped so every
    home falls in one primary (elementary or unified) district.
    """
    import geopandas as gpd

    if not os.path.exists(district_file):
        print("District file not found, trying to download it...")
        import requests

        r = requests.get(DISTRICT_URL, timeout=600)
        r.raise_for_status()
        if len(r.content) < 100_000:
            raise RuntimeError("Downloaded file is too small to be the boundary file: " + r.text[:200])
        os.makedirs(os.path.dirname(os.path.abspath(district_file)), exist_ok=True)
        with open(district_file, "wb") as f:
            f.write(r.content)

    districts = gpd.read_file(district_file)
    name_col = _find_col(districts, "DistrictName")
    type_col = _find_col(districts, "DistrictType")
    code_col = _find_col(districts, "CDCode")
    key_col = code_col if code_col is not None else name_col
    if key_col is None:
        raise ValueError("Could not find the district code or name column in the boundary file.")

    primary = districts
    if type_col is not None:
        primary = districts[~districts[type_col].astype(str).str.contains("high", case=False, na=False)].copy()
    primary = primary[primary.geometry.notna() & ~primary.geometry.is_empty].copy()
    if primary.crs is None:
        primary = primary.set_crs(epsg=4326)
    primary = primary.to_crs(epsg=4326)
    broken = ~primary.geometry.is_valid
    if broken.any():
        primary.loc[broken, "geometry"] = primary.loc[broken, "geometry"].buffer(0)

    attr_map = {}
    for wanted, new_name in [("SEDpct", "District_SEDpct"), ("ELpct", "District_ELpct"),
                             ("EnrollTotal", "District_Enroll")]:
        found = _find_col(districts, wanted)
        if found is not None and found in primary.columns:
            attr_map[found] = new_name
    return primary, key_col, attr_map


def add_district_features(df, districts):
    """Spatially join each home's coordinates to a school district and attach the district's profile."""
    import geopandas as gpd

    primary, key_col, attr_map = districts
    have = df[df["lat"].notna()]
    points = gpd.GeoDataFrame(have[["lat", "lon"]], geometry=gpd.points_from_xy(have["lon"], have["lat"]),
                              crs="EPSG:4326")
    attr_cols = [c for c in attr_map if c != key_col]
    joined = gpd.sjoin(points, primary[[key_col] + attr_cols + ["geometry"]], how="left", predicate="within")
    joined = joined[~joined.index.duplicated(keep="first")]   # a point on a border can hit two polygons

    df["SchoolDistrict"] = joined[key_col].reindex(df.index)
    df["SchoolDistrict"] = df["SchoolDistrict"].fillna("Unknown").astype(str)
    for col in attr_cols:
        df[attr_map[col]] = pd.to_numeric(joined[col].reindex(df.index), errors="coerce")
    for name in ("District_SEDpct", "District_ELpct", "District_Enroll"):
        if name not in df.columns:
            df[name] = np.nan
    return df


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def add_distance_feature(df):
    """Distance in km to the nearest of the five big-city centres."""
    d = np.column_stack([haversine_km(df["lat"].values, df["lon"].values, la, lo)
                         for la, lo in CITY_CENTERS.values()])
    df["dist_nearest_city_km"] = d.min(axis=1)
    return df


def prepare_geo_frame(df, districts):
    """Everything that does not depend on the target: basic ratios, coordinates, district, distance."""
    df = add_basic_features(df.copy())
    df = clean_coordinates(df)
    df = add_district_features(df, districts)
    df = add_distance_feature(df)
    return df


# --------------------------------------------------------------------------------------------------------------
# Step 3: features that use the target (target encodings and nearby sales), built without leakage
# --------------------------------------------------------------------------------------------------------------
class FeatureBuilder:
    """Learns the price-based features from the training window and applies them to any other homes.

    fit_transform(train) gives each training home out-of-fold values (a home's own price is never used to describe
    it). transform(other) uses the whole training window. The fitted object is saved with the model so predict.py
    can build the same features for a new home.
    """

    def __init__(self, k=20, smoothing=20, n_splits=5, seed=SEED):
        self.k, self.smoothing, self.n_splits, self.seed = k, smoothing, n_splits, seed
        self._tree = None

    # -- helpers --------------------------------------------------------------------------------------------
    def _smooth_map(self, source, col):
        """Smoothed average price per category: (count*mean + smoothing*overall) / (count + smoothing)."""
        overall = source["ClosePrice"].mean()
        stats = source.groupby(col)["ClosePrice"].agg(["mean", "count"])
        smooth = (stats["count"] * stats["mean"] + self.smoothing * overall) / (stats["count"] + self.smoothing)
        return smooth, overall

    def _encode_te(self, smooth, overall, rows, col):
        return rows[col].map(smooth).fillna(overall).values

    def _neighbor_rate(self, src_latlon_rad, src_ppsf, overall, rows):
        """Median price per sq ft of the k nearest source sales (statewide median if no coordinates)."""
        out = np.full(len(rows), overall)
        ok = rows["lat"].notna().values
        if ok.any():
            tree = BallTree(src_latlon_rad, metric="haversine")
            k = min(self.k, len(src_ppsf))
            _, nn = tree.query(np.radians(rows.loc[ok, ["lat", "lon"]].to_numpy(dtype=float)), k=k)
            out[ok] = np.median(src_ppsf[nn], axis=1)
        return out

    # -- fit on the training window --------------------------------------------------------------------------
    def fit_transform(self, train):
        tr = train.copy()
        folds = list(KFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed).split(tr))

        # Frequency encodings (share of training sales).
        self.freq = {}
        for col, new in [("City", "City_freq"), ("PostalCode", "PostalCode_freq")]:
            self.freq[col] = tr[col].value_counts(normalize=True)
            tr[new] = tr[col].map(self.freq[col]).fillna(0.0)

        # Smoothed target encodings: out-of-fold for training homes.
        self.te = {}
        for col, new in [("SchoolDistrict", "District_te"), ("City", "City_te"), ("PostalCode", "PostalCode_te")]:
            enc = np.zeros(len(tr))
            for fit_idx, enc_idx in folds:
                smooth, overall = self._smooth_map(tr.iloc[fit_idx], col)
                enc[enc_idx] = self._encode_te(smooth, overall, tr.iloc[enc_idx], col)
            tr[new] = enc
            self.te[col] = self._smooth_map(tr, col)          # full-window map for new homes

        # Nearby-sales features: out-of-fold for training homes.
        ppsf = (tr["ClosePrice"] / tr["LivingArea"]).values
        self.nn_overall = float(np.median(ppsf))
        has_xy = tr["lat"].notna().values
        latlon = np.radians(tr.loc[has_xy, ["lat", "lon"]].to_numpy(dtype=float))
        nn = np.zeros(len(tr))
        for fit_idx, enc_idx in folds:
            fit_mask = np.zeros(len(tr), dtype=bool)
            fit_mask[fit_idx] = True
            src = fit_mask & has_xy
            src_latlon = np.radians(tr.loc[src, ["lat", "lon"]].to_numpy(dtype=float))
            nn[enc_idx] = self._neighbor_rate(src_latlon, ppsf[src], self.nn_overall, tr.iloc[enc_idx])
        tr["nn_ppsf"] = nn
        self.nn_latlon, self.nn_ppsf = latlon, ppsf[has_xy]    # full-window reference sales

        # Fill remaining gaps in the district / distance columns with the training median, log the enrolment.
        self.medians = {c: float(tr[c].median()) for c in ["District_SEDpct", "District_ELpct", "District_Enroll",
                                                           "dist_nearest_city_km"]}
        return self._finish(tr)

    # -- apply to other homes --------------------------------------------------------------------------------
    def transform(self, df):
        te = df.copy()
        for col, new in [("City", "City_freq"), ("PostalCode", "PostalCode_freq")]:
            te[new] = te[col].map(self.freq[col]).fillna(0.0)
        for col, new in [("SchoolDistrict", "District_te"), ("City", "City_te"), ("PostalCode", "PostalCode_te")]:
            smooth, overall = self.te[col]
            te[new] = self._encode_te(smooth, overall, te, col)
        te["nn_ppsf"] = self._neighbor_rate(self.nn_latlon, self.nn_ppsf, self.nn_overall, te)
        return self._finish(te)

    def _finish(self, frame):
        for col, med in self.medians.items():
            frame[col] = frame[col].fillna(med)
        frame["District_Enroll"] = np.log1p(frame["District_Enroll"])
        frame["nn_est_price"] = frame["nn_ppsf"] * frame["LivingArea"]
        return frame


# --------------------------------------------------------------------------------------------------------------
# Metrics (Week 8)
# --------------------------------------------------------------------------------------------------------------
def score(y_true, y_pred):
    """R2, MAE and RMSE."""
    return {"R2": r2_score(y_true, y_pred), "MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred)))}


def metrics(y, p, with_r2=False):
    """MAE, RMSE, MAPE, MdAPE, median signed error and share of homes within 10% / 20%."""
    ape = np.abs(p - y) / y
    out = {"n": len(y),
           "MAE": mean_absolute_error(y, p),
           "RMSE": float(np.sqrt(mean_squared_error(y, p))),
           "MAPE_pct": ape.mean() * 100,
           "MdAPE_pct": np.median(ape) * 100,
           "median_signed_pct_error": np.median((p - y) / y) * 100,
           "within_10pct": (ape <= 0.10).mean() * 100,
           "within_20pct": (ape <= 0.20).mean() * 100}
    if with_r2:
        out["R2"] = r2_score(y, p)
    return out
