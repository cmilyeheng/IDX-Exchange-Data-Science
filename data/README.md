# Data

The CRMLS sold data is licensed by IDX Exchange, so **no data files are committed to this repository** (see `.gitignore`).

## What you need

| File / folder | Where it comes from |
|---|---|
| `CRMLSSold<YYYYMM>.csv` (monthly files) | The course FTP server, folder `raw/California` (access details are in the task document). Download copies; never edit the raw files. Put them in `data/raw/` or in `csv/` on Google Drive. |
| `california_school_district_areas_2024-25.geojson` | *California School District Areas 2024-25* on data.ca.gov. The notebooks and `scripts/train.py` try to download it if it is missing. |

## Files created by the pipeline

| File | Created by | Size | Notes |
|---|---|---|---|
| `cleaned_data.csv`, `train.csv`, `test.csv` | `02_preprocessing.ipynb` | large | Week 3 cleaned data (keep on Drive; likely too large for GitHub) |
| `cleaned_data_unscaled.csv` | `scripts/preprocess.py`, `05`/`06` notebooks | large | Input of `scripts/train.py` |
| `cleaned_data_sample.csv` (in this folder) | same cleaning rules as `02_preprocessing` | 1,000 rows | Example of the cleaned Week 3 data: a random sample of January 2024 single-family sales. Coordinates are rounded to 2 decimals and no addresses or agent details are included. The full cleaned files stay on Drive. |
