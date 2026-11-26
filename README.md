# ML Projects

A collection of end-to-end machine learning notebooks. Each one goes from first look at the data, through cleaning and feature engineering, to comparing several models, tuning the best ones and writing a competition submission.

The notebooks are written to be read from top to bottom. Each step has a short explanation, the code uses descriptive names, and the settings are collected near the top.

---

## Projects

| # | Project | Task | Metric | Final model |
|---|---|---|---|---|
| 1 | [Customer Churn Prediction](./customer_churn_prediction.ipynb) | Will a bank customer leave? (classification) | F1 score | Blend of 4 boosting models |
| 2 | [Flight Ticket Price Prediction](./flight_price_pridiction.ipynb) | Predict a ticket price (regression) | R² | Best feature-engineered model or blend |
| 3 | [Heavy Equipment Selling Price Prediction](./heavy_equipment_price_prediction.ipynb) | Predict a machine's resale price (regression) | RMSLE | Blend of tuned LightGBM and XGBoost |
| 4 | [Mushroom Classification](./mushroom_classification.ipynb) | Edible or poisonous? (classification) | Accuracy | Tuned LightGBM pipeline |

---

### 1. Customer Churn Prediction

[Open notebook](./customer_churn_prediction.ipynb)

Predicts whether a bank customer will leave (`exit_status`). Only about 21% of customers leave, so the notebook uses **F1 score** instead of accuracy.

- **Data checks:** column types, descriptive statistics, missing values, duplicates and outliers. Each has a written decision (for example, outliers are kept because they are realistic and tree models cope with them).
- **Features:** missing-value flags, ratios and combinations of columns, comparisons with group averages, frequency counts, and a leak-safe target encoding of `last_name`.
- **Models:** 7 model types compared on a validation split, with Random Forest, Gradient Boosting and XGBoost tuned using `RandomizedSearchCV`.
- **Final model:** HistGradientBoosting, LightGBM, XGBoost and CatBoost trained with 5-fold cross-validation. The blend weights and the decision threshold are chosen to maximise F1.
- **Result:** the best single-split model reaches an F1 of about 0.61 to 0.62. The final blend reaches an out-of-fold F1 of about 0.66.

**Stack:** pandas, scikit-learn, XGBoost, LightGBM, CatBoost

---

### 2. Flight Ticket Price Prediction

[Open notebook](./flight_price_pridiction.ipynb)

Predicts the ticket price from the airline, route, timing, stops, class, duration and days left before departure.

- **Data checks:** price is strongly right-skewed with two humps (Economy and Business). The `flight` column contains damaged values (`0.00E+00`, a spreadsheet artefact) that are handled explicitly.
- **Baseline pipeline:** `StandardScaler`, `OneHotEncoder` and `OrdinalEncoder` inside one `ColumnTransformer`, learned from the training split only.
- **Models:** 10 models (linear, distance-based and tree-based), with XGBoost, LightGBM and CatBoost tuned. The baselines reach an R² of about 0.97.
- **Going further:** a `route` feature and leak-safe target encoding of `flight` and `route`, then a blend of the tuned boosted trees. This lifts the validation R² above 0.98.

**Stack:** pandas, scikit-learn, XGBoost, LightGBM, CatBoost

---

### 3. Heavy Equipment Selling Price Prediction

[Open notebook](./heavy_equipment_price_prediction.ipynb)

Predicts the resale price of used heavy equipment (bulldozers and construction machines).

- **Cleaning guided by the EDA:** the price is modelled as `log1p(TargetValue)`, and placeholder values (`ManufactureYear < 1900`, zero operating hours) are turned into missing values.
- **Encoding:** columns with a huge number of different values (`AssetID`, `Spec_FullDescriptor`, ...) use frequency encoding and out-of-fold target encoding instead of one-hot encoding.
- **Features:** date features, machine age, usage per year, numbers found inside text columns, and combined category columns.
- **Models (7):** Ridge baseline, LightGBM and XGBoost, tuned versions of all three, and a final weighted blend of the tuned LightGBM and XGBoost. All are compared on the same 5 folds.
- **Analysis:** feature importances and an error analysis (residual plots and the worst predictions) show where the model is weakest.

**Stack:** pandas, scikit-learn, XGBoost, LightGBM

---

### 4. Mushroom Classification

[Open notebook](./mushroom_classification.ipynb)

Predicts whether a mushroom is edible or poisonous from its physical and categorical attributes.

- **Data checks:** column types, missing values (kept as their own `"missing"` category because missingness is linked to the class), duplicates and outliers.
- **Feature decisions:** `habitat` is dropped because train and test share no category values, and `veil-type` is dropped because it is constant.
- **Models:** 8 models compared with 5-fold stratified cross-validation, with Random Forest, XGBoost and LightGBM tuned using `GridSearchCV`.
- **Result:** every model reaches a cross-validated accuracy of 1.0. The tuned LightGBM pipeline is used for the submission.

**Stack:** pandas, scikit-learn, XGBoost, LightGBM, CatBoost

---

## What the projects have in common

- **No data leakage:** fill values, scalers and target encodings are learned from training data only and then applied to validation and test data.
- **Several model families are compared** (linear, distance-based, tree-based and boosting) before choosing a final approach.
- **Tuning** with `RandomizedSearchCV` or `GridSearchCV` on the strongest candidates.
- **The final model is chosen from measured scores**, usually with cross-validation, and often as a blend of models.

## Getting started

### Requirements

- Python 3.10 or newer

```
pip install pandas numpy scikit-learn xgboost lightgbm catboost matplotlib seaborn jupyter
```

### Running a notebook

1. Download the competition files (`train.csv`, `test.csv` and `sample_submission.csv`).
2. Check where the notebook reads its data:
   - The **churn** and **flight** notebooks read `train.csv` and `test.csv` from the folder the notebook is in.
   - The **mushroom** and **heavy equipment** notebooks were run on Kaggle and read from `/kaggle/input/...`. Change `DATA_DIR` in the first data-loading cell to your own folder.
3. Run all cells from top to bottom. Each notebook writes a `submission.csv` in the current folder.

Notes:
- The saved notebooks contain no outputs, so you will see the results when you run them.
- The churn notebook saves the predictions of its final models to `cache_*.npy` files and loads them on later runs instead of retraining. Delete those files to retrain.
- In the heavy equipment notebook, set `RUN_TUNING = False` to skip the slow hyperparameter search and use saved settings.

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, LightGBM, CatBoost, Matplotlib, Seaborn

## Repository structure

```
.
├── customer_churn_prediction.ipynb
├── flight_price_pridiction.ipynb
├── heavy_equipment_price_prediction.ipynb
├── mushroom_classification.ipynb
└── README.md
```
