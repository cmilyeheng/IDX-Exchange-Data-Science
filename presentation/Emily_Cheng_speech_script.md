# Emily Cheng: speaker script (about 6.5 minutes)

Speaking pace about 130 words per minute. The same text is in the speaker notes of `Emily_Cheng_Section.pptx`.

## Slide 1: Project overview  (~39 sec)

Hi everyone, I'm Emily. Here is my section, based on my own results. The goal of the project is to predict the closing price of a single-family California home from historical sales and property details. Home prices depend on size, age, location and the local market, so manual estimates can be inconsistent. My approach had four steps: explore the data, prepare it so nothing leaks from the future, compare five regression models on 21 engineered features, and evaluate accuracy overall and by price band.

## Slide 2: Exploring the data  (~61 sec)

Hi everyone, I'm Emily. I'll walk through my results, starting with what I found when I explored the data. The first thing I checked was the close price, using January 2024 single-family sales as a sample, 8,322 homes. Prices are strongly right-skewed. The median is about 800 thousand dollars, but the mean is 1.1 million, because a few luxury sales pull it up, and the highest is 31 million. That is why I report percentage error as well as dollars. On the right, living area has the strongest link to price, a rank correlation of 0.50, then bathrooms and bedrooms. Lot size is barely related, at 0.07, and it also contains impossible values, up to 348 million square feet. So four basic columns are not enough, and the raw data needs cleaning.

## Slide 3: Preparing the data for prediction  (~63 sec)

Next, preparing the data. We started with 736,473 raw sale records across 33 monthly files, from January 2024 to September 2026. Keeping only single-family homes leaves 371,215. I treated impossible values as missing, such as prices under 10 thousand or over 20 million dollars, and dropped 267 rows with no valid price. For the split, I trained on the past and tested on the future. The test set is September 2026, 11,178 homes, and the training set is the 24 months before it, 265,372 homes. The last two training months were held out to tune the models. To prevent leakage, the test month comes after all training data, and every price-based feature is built from training data only. I also tried training windows from one to 24 months. Results barely changed, and 24 months was slightly best.

## Slide 4: Feature engineering and preprocessing  (~62 sec)

For feature engineering, I grew seven original columns into 21 features. The originals are size, bedrooms, bathrooms, lot size, year built, and how common the city and ZIP code are. I added five property features, like bed-to-bath ratio and property age, and market features: smoothed average price by city, ZIP code and school district. Using the school district boundaries, I matched 99.7 percent of homes to one of 728 districts and added each district's profile, plus the distance to the nearest big city. The most powerful feature is nearby sales: the median price per square foot of the twenty nearest sales in the training data, and an estimated price built from it. Training homes get these out-of-fold, so a home's own price never leaks into its own features. Only linear regression uses scaled inputs.

## Slide 5: Model performance comparison  (~55 sec)

Now the model comparison, on the unseen September 2026 test month. The table shows R-squared with the original seven features and then all 21, plus error in dollars. Every model improved. Linear regression jumped from 0.48 to 0.83, and tuned XGBoost went from 0.81 to 0.873, the best. LightGBM is very close at 0.871, and Random Forest follows at 0.857. XGBoost explains 87 percent of the variation in price, its average miss is about 178 thousand dollars, 18 percent lower than linear regression, and its median error is 8.5 percent. Random Forest actually matches that median error, so the top models are closer than R-squared suggests. About 82 percent of XGBoost's feature importance comes from one feature, the nearby-sales estimate.

## Slide 6: Performance by price band  (~36 sec)

Accuracy depends on price. Grouped by actual sale price, the model is most accurate for homes between 750 thousand and a million dollars, with a median error of 7.1 percent. It is weaker under 500 thousand, at 8.6 percent, where it tends to overestimate by about 4 percent. It is weakest above 2 million dollars, at 12.7 percent, where it tends to underestimate by about 5 percent. The middle of the market is easiest, and the extremes are hardest.

## Slide 7: Prediction app demo  (~42 sec)

I also turned the model into a small Streamlit app. You enter living area, bedrooms, bathrooms and lot size, and it returns an estimated price with a likely range. [Switch to the live app if demoing.] For an 1,800 square foot, three-bedroom, two-bath home on a 6,000 square foot lot, my test run estimated about 1.17 million dollars. The app loads a saved model with joblib. It uses a simpler four-input model, since users would not type in coordinates, so it is a rough guide. The wide range shows that.

## Slide 8: Conclusion and future improvements  (~46 sec)

To wrap up. XGBoost was my best model, with an R-squared of 0.873 and a typical error of 8.5 percent. Location mattered most: nearby sales and school district features lifted linear regression from 0.48 to 0.83. The model is most accurate between 500 thousand and a million dollars, and weakest for luxury homes. For next steps, I would improve luxury and lower-priced homes, test on a new untouched month, and bring the full model into the app. In practice, it gives data-driven estimates to support pricing decisions, not a replacement for an appraisal. Thank you, I'll hand it over.

---
Total: 875 words, about 6.7 minutes. If you need to cut time, drop the app demo slide (about 40 seconds).
