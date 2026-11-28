# ML Projects

A collection of end-to-end machine learning notebooks, one for each Kaggle competition below. Each notebook goes from a first look at the data, through cleaning and feature engineering, to comparing several models, tuning the best ones and writing a competition submission.

The notebooks are written to be read from top to bottom. Each step has a short explanation, the code uses descriptive names, and the settings are collected near the top.

> **About the numbers.** All scores in this README are the **validation or cross-validation scores printed by the notebooks** (5-fold out-of-fold, or a single 80/20 split where stated). They are not Kaggle leaderboard scores, which are measured on the hidden test set.

---

## Projects

| # | Project | Kaggle competition | Task | Metric | Final model | Final score (validation) |
|---|---|---|---|---|---|---|
| 1 | [Customer Churn Prediction](./customer_churn_prediction.ipynb) | [Link](https://www.kaggle.com/competitions/mlp-kaggle-assignment-2-may-2026-term) | Will a bank customer leave? | F1 | Blend of 4 boosting models | **0.6633** (5-fold OOF) |
| 2 | [Flight Ticket Price Prediction](./flight_price_pridiction.ipynb) | [Link](https://www.kaggle.com/competitions/mlp-may-2026-kaggle-assignment-1) | Predict a ticket price | R² | Blend of XGBoost + LightGBM | **0.9810** (20% hold-out) |
| 3 | [Heavy Equipment Selling Price Prediction](./heavy_equipment_price_prediction.ipynb) | [Link](https://www.kaggle.com/competitions/heavy-equipment-selling-price-prediction-challenge) | Predict a machine's resale price | RMSLE (lower is better) | Blend of tuned LightGBM + XGBoost | **0.1939** (5-fold OOF) |
| 4 | [Mushroom Classification](./mushroom_classification.ipynb) | [Link](https://www.kaggle.com/competitions/may-2026kaggle-assignment-3) | Edible or poisonous? | Accuracy | Tuned LightGBM pipeline | **1.0000** (5-fold CV) |

---

## 1. Customer Churn Prediction

[Open notebook](./customer_churn_prediction.ipynb) | [Kaggle competition](https://www.kaggle.com/competitions/mlp-kaggle-assignment-2-may-2026-term)

Predicts whether a bank customer will leave (`exit_status`). The data has 90,000 training rows and 30,000 test rows. Only about 21% of customers leave, so the notebook uses **F1 score** instead of accuracy.

**What the notebook does**
- **Data checks:** column types, statistics, missing values (credit score, balance, country and product count each have 5% to 11% missing), duplicates and outliers. Each has a written decision. For example, outliers are kept because they are realistic and tree models cope with them.
- **Features:** 24 new columns, including missing-value flags, ratios, comparisons with group averages, frequency counts and a leak-safe target encoding of `last_name`.
- **Models:** 7 model types compared on an 80/20 split, then Random Forest, Gradient Boosting and XGBoost tuned with `RandomizedSearchCV`.
- **Final model:** HistGradientBoosting, LightGBM, XGBoost and CatBoost trained with 5-fold cross-validation. The blend weights and the decision threshold are chosen to maximise F1.

**Results**

Model comparison on the 20% validation split (sorted by F1):

| Model | F1 | Precision | Recall | ROC-AUC |
|---|---|---|---|---|
| Gradient Boosting | 0.6200 | 0.7315 | 0.5379 | 0.8819 |
| Gradient Boosting (tuned) | 0.6167 | 0.7272 | 0.5353 | 0.8813 |
| XGBoost | 0.6128 | 0.7131 | 0.5371 | 0.8763 |
| XGBoost (tuned) | 0.6104 | 0.7333 | 0.5227 | 0.8816 |
| Random Forest (tuned) | 0.6050 | 0.7438 | 0.5098 | 0.8776 |
| Random Forest | 0.5987 | 0.7354 | 0.5049 | 0.8734 |
| KNN | 0.5627 | 0.6549 | 0.4933 | 0.8094 |
| Decision Tree | 0.5172 | 0.5076 | 0.5272 | 0.6950 |
| Naive Bayes | 0.4925 | 0.5477 | 0.4474 | 0.8110 |
| Logistic Regression | 0.4712 | 0.6763 | 0.3615 | 0.8081 |

Final blend (5-fold out-of-fold F1, each model with its own best threshold):

| Model | OOF F1 |
|---|---|
| HistGradientBoosting (3 settings averaged) | 0.6608 |
| LightGBM | 0.6609 |
| XGBoost | 0.6616 |
| CatBoost | 0.6617 |
| **Blend** (HistGB 0.175, LightGBM 0.025, XGBoost 0.325, CatBoost 0.475; threshold 0.322) | **0.6633** |

**Takeaways**
- Boosting and forest models clearly beat the linear and distance-based ones (F1 about 0.60 to 0.62 against 0.47 to 0.56).
- Tuning made little difference. Random Forest improved slightly, while Gradient Boosting and XGBoost were slightly lower than their defaults.
- The jump from about 0.62 to about 0.66 does **not** come mainly from blending. The two numbers use different set-ups (5-fold out-of-fold predictions, the `last_name` target encoding and a tuned threshold). Blending adds only about 0.002 over the best single model.
- The weights and threshold were chosen on the same out-of-fold predictions that are scored, so 0.6633 is slightly optimistic.
- The final model predicts 23.1% of the test customers as leaving, close to the 21.2% rate in the training data.

**Stack:** pandas, scikit-learn, XGBoost, LightGBM, CatBoost

---

## 2. Flight Ticket Price Prediction

[Open notebook](./flight_price_pridiction.ipynb) | [Kaggle competition](https://www.kaggle.com/competitions/mlp-may-2026-kaggle-assignment-1)

Predicts the ticket price from the airline, route, timing, stops, class, duration and days left before departure. The data has 40,000 training rows and 10,000 test rows. After removing 389 duplicate rows, 39,611 rows remain, split 80/20 into 31,688 for training and 7,923 for validation.

**What the notebook does**
- **Data checks:** price is strongly right-skewed with two humps (Economy and Business). About 13% of `flight` values are the damaged text `0.00E+00` (a spreadsheet artefact), which is handled explicitly. Between 6% and 12% of `airline`, `departure`, `stops`, `duration` and `days_left` are missing.
- **Baseline pipeline:** `StandardScaler`, `OneHotEncoder` and `OrdinalEncoder` inside one `ColumnTransformer`, learned from the training split only.
- **Models:** 10 models (linear, distance-based and tree-based), with XGBoost, LightGBM and CatBoost tuned with `RandomizedSearchCV`.
- **Going further:** a `route` feature and leak-safe target encoding of `flight` and `route`, then a blend of the boosted trees.

**Results** (20% hold-out split, sorted by R²)

| Model | R² | RMSE | MAE |
|---|---|---|---|
| **Blend: XGBoost + LightGBM (with new features)** | **0.9810** | 3,142 | 1,732 |
| XGBoost (with new features) | 0.9810 | 3,142 | 1,742 |
| LightGBM (with new features) | 0.9801 | 3,217 | 1,794 |
| Blend: XGBoost + LightGBM + CatBoost (with new features) | 0.9792 | 3,290 | 1,848 |
| XGBoost (tuned, baseline features) | 0.9711 | 3,877 | 2,204 |
| XGBoost | 0.9703 | 3,934 | 2,321 |
| CatBoost (with new features) | 0.9700 | 3,956 | 2,325 |
| LightGBM (tuned, baseline features) | 0.9690 | 4,020 | 2,306 |
| LightGBM | 0.9660 | 4,208 | 2,472 |
| CatBoost | 0.9639 | 4,337 | 2,547 |
| Random Forest | 0.9636 | 4,354 | 2,418 |
| CatBoost (tuned, baseline features) | 0.9591 | 4,614 | 2,737 |
| Decision Tree | 0.9512 | 5,044 | 2,773 |
| Gradient Boosting | 0.9464 | 5,287 | 3,152 |
| KNN | 0.9347 | 5,835 | 3,557 |
| Linear Regression / Ridge / Lasso | 0.9040 | about 7,071 | about 4,649 |

**Takeaways**
- The new `flight` and `route` target-encoded features give the biggest gain: R² rises from 0.9711 (best tuned baseline) to 0.9810, and RMSE falls from about 3,877 to 3,142.
- Tuning helped XGBoost and LightGBM a little, but made CatBoost worse, so the tuned CatBoost is not used.
- The blend of XGBoost and LightGBM scores the same as XGBoost alone (R² 0.981050 against 0.981048), so the blend is chosen mostly for stability, not for a higher score.
- The submission uses the best of the feature-engineered models by validation R². That choice was made on the same hold-out split it is scored on, so the score is slightly optimistic.

**Stack:** pandas, scikit-learn, XGBoost, LightGBM, CatBoost

---

## 3. Heavy Equipment Selling Price Prediction

[Open notebook](./heavy_equipment_price_prediction.ipynb) | [Kaggle competition](https://www.kaggle.com/competitions/heavy-equipment-selling-price-prediction-challenge)

Predicts the resale price of used heavy equipment (bulldozers and construction machines). The data has 138,701 training rows and 15,000 test rows, with 50 columns. 35 of the 50 columns contain missing values, and 20 of them are more than 70% empty, which the notebook handles explicitly.

**What the notebook does**
- **Cleaning guided by the EDA:** the price is modelled as `log1p(TargetValue)` (skew falls from 0.97 to -0.20), and placeholder values (`ManufactureYear < 1900`, zero operating hours) are turned into missing values.
- **Encoding:** columns with a huge number of different values (`AssetID`, `Spec_FullDescriptor`, ...) use frequency encoding and out-of-fold target encoding instead of one-hot encoding.
- **Features:** date features, machine age, usage per year, numbers found inside text columns, and combined category columns (76 feature columns in total).
- **Models (7):** Ridge baseline, LightGBM and XGBoost, tuned versions of all three, and a weighted blend of the tuned LightGBM and XGBoost. All are compared on the same 5 folds.
- **Analysis:** feature importances and an error analysis (residual plots and the worst predictions).

**Results** (5-fold out-of-fold RMSLE, lower is better)

| Model | RMSLE |
|---|---|
| **Model 7: Blend of tuned LightGBM (0.45) and tuned XGBoost (0.55)** | **0.1939** |
| Model 6: XGBoost (tuned) | 0.1966 |
| Model 3: XGBoost | 0.1976 |
| Model 2: LightGBM | 0.1984 |
| Model 5: LightGBM (tuned) | 0.1985 |
| Model 1: Ridge | 0.3119 |
| Model 4: Ridge (tuned) | 0.3119 |

**Takeaways**
- Tree models beat the linear baseline by a wide margin (about 0.197 against 0.312), which supports the non-linear age, wear and category effects found in the EDA.
- Tuning gave only a small gain for XGBoost and none for LightGBM or Ridge. The default settings were already close to the best the search found.
- Blending the two tuned boosting models gives a further gain of about 0.003 over the best single model.
- The blend's residuals are centred on zero (mean -0.0007, standard deviation 0.194 on the log scale).
- Nine of the ten worst predictions are cheap machines (true price about 8,000 to 15,500) that the model prices at about 66,000 to 112,000. The tenth is a 90,000 machine priced at about 12,600. Looking at what these machines have in common is the clearest next step.

**Stack:** pandas, scikit-learn, XGBoost, LightGBM

---

## 4. Mushroom Classification

[Open notebook](./mushroom_classification.ipynb) | [Kaggle competition](https://www.kaggle.com/competitions/may-2026kaggle-assignment-3)

Predicts whether a mushroom is edible or poisonous from its physical and categorical attributes. The data has 7,000 training rows (53% edible, 47% poisonous) and 1,124 test rows.

**What the notebook does**
- **Data checks:** column types, missing values, duplicates (none) and outliers. About 46% of `odor` values are missing, and this is strongly linked to the class: of the 3,236 rows with a missing odor, 3,168 are edible and only 68 are poisonous. So missing values are kept as their own `"missing"` category instead of being filled.
- **Feature decisions:** `habitat` is dropped because train and test share no values (train has grasses, paths, urban, waste and woods; test has only leaves and meadows). `veil-type` is dropped because it is constant.
- **Models:** 8 models compared with 5-fold stratified cross-validation, then Random Forest, XGBoost and LightGBM tuned with `GridSearchCV`.

**Results** (5-fold cross-validated accuracy)

| Model | Mean CV accuracy |
|---|---|
| All 8 baseline models (Logistic Regression, KNN, Decision Tree, Random Forest, Gradient Boosting, XGBoost, LightGBM, CatBoost) | 1.0000 |
| Random Forest, XGBoost and LightGBM (tuned) | 1.0000 |

**Takeaways**
- Every model separates the classes perfectly in cross-validation, so this score cannot tell the models apart. The tuned LightGBM pipeline is used for the submission, and it also scores 100% on the training data.
- The task is very easy within the training data. Whether it stays that easy on the test set depends on how similar the test mushrooms are. The test set has different habitats, and `habitat` was dropped for that reason, but the cross-validation score cannot show how well that works.
- The submission predicts 620 poisonous and 504 edible mushrooms (55% poisonous), a higher share than the 47% in the training data.

**Stack:** pandas, scikit-learn, XGBoost, LightGBM, CatBoost

---

## What the projects have in common

- **No data leakage:** fill values, scalers and target encodings are learned from training data only and then applied to validation and test data.
- **Several model families are compared** (linear, distance-based, tree-based and boosting) before choosing a final approach.
- **Tuning** with `RandomizedSearchCV` or `GridSearchCV` on the strongest candidates. In this set of projects, tuning gave small gains at best.
- **The final model is chosen from measured scores**, usually with cross-validation, and often as a blend of models. In the flight project the biggest gain came from better features. Elsewhere, tuning and blending gave small gains.

## Getting started

### Requirements

- Python 3.10 or newer

```
pip install pandas numpy scikit-learn xgboost lightgbm catboost matplotlib seaborn jupyter
```

### Running a notebook

1. Download the competition files (`train.csv`, `test.csv` and `sample_submission.csv`) from the Kaggle links above.
2. Check where the notebook reads its data:
   - The **churn** and **flight** notebooks read `train.csv` and `test.csv` from the folder the notebook is in.
   - The **mushroom** and **heavy equipment** notebooks were run on Kaggle and read from `/kaggle/input/...`. Change `DATA_DIR` in the first data-loading cell to your own folder.
3. Run all cells from top to bottom. Each notebook writes a `submission.csv` in the current folder.

Notes:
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
