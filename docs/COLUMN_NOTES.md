# Key columns and what they mean

Short notes on the columns this project uses (Week 1 deliverable). The raw CRMLS files have 84 columns; only the ones
below are read. The names follow the standard RESO / Trestle field names; the full definitions are in
`Trestle Property MetaData.pdf` in the course `resources` folder.

## Columns taken from the raw files

| Column | Meaning | How it is used |
|---|---|---|
| `ClosePrice` | Final sale price of the home, in dollars | **Target** the models predict |
| `CloseDate` | Date the sale closed | Time-based train/test split; property age |
| `PropertyType` | Broad category of the listing | Filter: keep `Residential` only |
| `PropertySubType` | Type of residential property | Filter: keep `SingleFamilyResidence` only |
| `LivingArea` | Interior living space, in square feet | Input; the strongest single raw feature |
| `BedroomsTotal` | Total number of bedrooms | Input |
| `BathroomsTotalInteger` | Total number of bathrooms (whole number) | Input |
| `LotSizeSquareFeet` | Size of the lot, in square feet | Input (noisy: many impossible values) |
| `YearBuilt` | Year the home was built | Input; property age |
| `City` | City of the property | Frequency and price-level encodings |
| `PostalCode` | ZIP code of the property | Frequency and price-level encodings |
| `Latitude`, `Longitude` | Coordinates of the property | School district join, distance, nearby sales |
| `latfilled`, `lonfilled` | Alternative coordinates provided in the course files | Used when `Latitude`/`Longitude` are missing or outside California |

## Columns created in this project (Week 6)

| Column | Meaning |
|---|---|
| `City_freq`, `PostalCode_freq` | Share of training sales in that city / ZIP code |
| `bed_bath_ratio` | Bedrooms divided by bathrooms |
| `property_age` | Sale year minus `YearBuilt` (never below 0) |
| `sqft_per_bedroom` | `LivingArea` divided by bedrooms |
| `lot_to_living` | `LotSizeSquareFeet` divided by `LivingArea` |
| `total_rooms` | Bedrooms plus bathrooms |
| `District_te`, `City_te`, `PostalCode_te` | Smoothed average sale price of the school district / city / ZIP code, built out-of-fold from the training window |
| `District_SEDpct` | Share of socioeconomically disadvantaged students in the home's school district |
| `District_ELpct` | Share of English learners in the district |
| `District_Enroll` | District enrollment (log scale) |
| `dist_nearest_city_km` | Distance to the nearest of Los Angeles, San Francisco, San Diego, San Jose, Sacramento |
| `nn_ppsf` | Median price per sq ft of the 20 nearest sales in the training window (out-of-fold for training homes) |
| `nn_est_price` | `nn_ppsf` times the home's `LivingArea`; the most important feature |

School district columns come from the *California School District Areas 2024-25* boundaries (data.ca.gov), joined to
each home by its coordinates.
