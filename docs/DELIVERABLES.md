# Where to find each deliverable

Maps the 12-week game plan and the task prompt to the files in this repository.

| Week | Deliverable | File |
|---|---|---|
| 1 | Dataset access confirmed; note on key columns | `data/README.md`, `docs/COLUMN_NOTES.md` |
| 2 | Data exploration with EDA plots | `01_exploration.ipynb` |
| 3 | Preprocessing and cleaned CSV | `02_preprocessing.ipynb`, `scripts/preprocess.py`, `data/cleaned_data_sample.csv` (full cleaned files are written to Drive) |
| 4 | Baseline model (Linear Regression) | `03_baseline_model.ipynb` |
| 5 | Decision Tree and Random Forest | `04_model_comparison.ipynb` |
| 6 | Feature engineering with the school district layer, old vs new table | `04b_feature_engineering.ipynb` |
| 7 | Advanced models and tuning | `05_advanced_models.ipynb`, `scripts/train.py` |
| 8 | MAPE, MdAPE, price bands and `metrics_summary.csv` | `06_evaluation.ipynb`, `scripts/evaluate.py`, `results/metrics_summary.csv` |
| 9 | Streamlit app | `app.py`, `train_app_model.py` |
| 10 | README: source, preprocessing, models, results, how to re-run and launch the app | `README.md` |
| 11 | Slide draft | `presentation/Emily_Cheng_section_slides.pptx`, `presentation/Emily_Cheng_speech_script.md` |
| 12 | Python scripts (preprocessing, training, evaluation, prediction) | `scripts/preprocess.py`, `scripts/train.py`, `scripts/evaluate.py`, `scripts/predict.py` |
| 12 | Documentation (README, metadata notes) | `README.md`, `docs/COLUMN_NOTES.md` |
| 12 | App | `app.py` |

| Task prompt item | Where it is documented |
|---|---|
| Data exploration findings | README section 1 |
| Preprocessing steps and reasoning | README section 2 |
| Model selection rationale and training methodology | README section 3 |
| Evaluation results | README section 4 |
| Prediction process | README section 5, `scripts/predict.py`, `app.py` |
