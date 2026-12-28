# Rohlik Sales Forecasting - Group 51

CENG313 Introduction to Data Science term project.
Competition: https://www.kaggle.com/competitions/rohlik-sales-forecasting-challenge-v2

Members: Nisanur Çelebi - 24118080069 (GitHub: KtoxTheNisa)

## Dataset

The dataset is from Rohlik Group, an online grocery delivery service. It covers 7 warehouses in 3 countries (Czechia, Hungary and Germany). The goal is to predict daily sales (sales_hat) for each inventory item for the 14-day test period (2024-06-03 to 2024-06-16). It consists of five files:
- `sales_train.csv`: Historical daily sales, total orders, availability, selling prices, and 7 discount types (`4,007,419` rows).
- `sales_test.csv`: The 14-day forecasting period without sales and availability (47,021 rows).
- `inventory.csv`: Product categories (`L1` to `L4`) and product IDs (`unique_id` and `product_unique_id`) for each warehouse item (`5,432` rows).
- `calendar.csv`: Daily holiday and school holiday flags for each warehouse (`23,016` rows).
- `test_weights.csv`: Product weights used to calculate the competition metric, Weighted Mean Absolute Error (WMAE) (`5,390` rows).

## Files

    src/
      __init__.py
      data.py         loading, cleaning, price normalization, merging, lag/rolling and calendar features
      models.py       baseline and tree-based models (Ridge, Decision Tree, Random Forest, LightGBM, XGBoost)
      utils.py        train/val split, rolling time folds, metrics, submission
    submissions/      Kaggle late-submission score screenshots and submission CSVs
    data/             dataset files (excluded via .gitignore)
    assignment1_eda_baseline.ipynb
    assignment2_solution.ipynb
    requirements.txt
    README.md

## How to Download Data & Run

- **Google Colab:**
  - Assignment 1: `assignment1_eda_baseline.ipynb` ([Open in Colab](https://colab.research.google.com/github/ceng313-2026/GROUP51_CENG313/blob/main/assignment1_eda_baseline.ipynb) | [View on nbviewer](https://nbviewer.org/github/ceng313-2026/GROUP51_CENG313/blob/main/assignment1_eda_baseline.ipynb))
  - Assignment 2: `assignment2_solution.ipynb` ([Open in Colab](https://colab.research.google.com/github/ceng313-2026/GROUP51_CENG313/blob/main/assignment2_solution.ipynb) | [View on nbviewer](https://nbviewer.org/github/ceng313-2026/GROUP51_CENG313/blob/main/assignment2_solution.ipynb))
  - Add your Kaggle API token to Colab secrets as `KAGGLE_API_TOKEN`; the setup cells automatically download and unzip the competition data into `data/`, and each notebook runs from top to bottom.
- **Local:** Accept the competition rules on the [Kaggle competition page](https://www.kaggle.com/competitions/rohlik-sales-forecasting-challenge-v2/data), download the files (or run `kaggle competitions download -c rohlik-sales-forecasting-challenge-v2` and extract into `data/`), install dependencies with `pip install -r requirements.txt`, and run `assignment1_eda_baseline.ipynb` or `assignment2_solution.ipynb`.

## Assignment 1: EDA and Baselines

**Cleaning.** We removed 52 rows with missing sales and total orders, filled missing holiday names with 'Unknown Holiday' in the calendar and clipped the discount columns to [0, 1] since a few values were negative. Prices are in different currencies for each country, so we added a normalized price per warehouse (`price_norm`). Then we merged sales with the inventory and calendar tables. We used the full training data, 4,007,367 rows.

**What we saw in the data.** Sales are right skewed, the mean is 108 but the median is only 39.5. Across categories from `inventory.csv`, `Fruit and vegetable` has the most rows and highest median sales (48.8), while `Bakery` has the highest mean sales (121.8). Total daily sales increase over the years and drop sharply around Christmas. Fridays have the highest sales. Holidays have lower average sales than normal days. Discounts are interesting: discounted products sell more in general, but small discounts (1-15%) are actually below no-discount products, and the real jump comes after 30%. However, different discount groups contain different products, so when we compare each product with its own average sales, relative sales increase across all discount levels. Checking the 7 discount columns one by one also showed that `type_0_discount` (2.61) and `type_2_discount` (2.20) boost sales the most.

**Validation.** The test period is the 14 days after the training data ends (2024-06-03 to 2024-06-16), so we kept the last 14 days of the training data for validation. We used WMAE with the test weights as the main metric.

**Results.**

| Model | WMAE | MAE | RMSE |
|---|---|---|---|
| Historical Mean | 33.25 | 41.32 | 140.86 |
| Historical Median | 32.76 | 41.38 | 149.46 |
| Ridge Regression | 74.92 | 113.13 | 397.69 |
| Recent Mean (28 days) | 31.27 | 34.87 | 111.13 |
| **Recent Median (28 days)** | **26.77** | **31.50** | **113.58** |

Using the last 28 days worked much better than the full history because sales grow over time. Between the two 28-day baselines, the recent median achieved the best WMAE (26.77) because it is less affected by big discount peaks than the mean. Ridge was the worst because it has no information about which product it is predicting, only price, discount and calendar features. None of these baselines change their prediction from day to day, so the weekly pattern is not used yet.

## Assignment 2: Feature Engineering and Modeling

**Features.** Building on the Assignment 1 pipeline, we added date features (`day_of_week`, `day_of_month`, `month`, `is_weekend` and cyclical `sin`/`cos` columns), warehouse closure/holiday neighbor flags (`before_holiday`, `after_holiday`, `before_shops_closed`, `after_shops_closed`), train-only category codes (`warehouse_code`, `L1_category_name_en_code`, `L2_category_name_en_code`), and 14+ day shifted historical features (`lag_14`, `lag_21`, `lag_28`, 7-day and 28-day rolling mean/median/std on `lag_14`, `ewm_lag_14`, `price_ratio` and `discount_count`). Because closed days have no rows in `sales_train.csv`, `19.82%` of row-shifted `lag_14` values pointed to more than 14 calendar days back, so we also added exact calendar-day lags (`cal_lag_14`, `cal_lag_21`, `cal_lag_28`) alongside the row-shift lags.

**Validation.** We used the last 14 days (`Fold 0`: 2024-05-20 to 2024-06-02) for model comparisons and verified consistency with a 3-fold rolling 14-day validation setup (`get_time_fold` covering 2024-04-22 to 2024-06-02).

**Results.**

| Model | Fold 0 WMAE | Fold 0 MAE | Fold 0 RMSE | Kaggle Public | Kaggle Private |
|---|---|---|---|---|---|
| Ridge (Assignment 1 basic) | 74.92 | 113.13 | 397.69 | - | - |
| Ridge (with new features) | 29.34 | 33.12 | 101.66 | - | - |
| Recent Median (28 days) | 26.77 | 31.50 | 113.58 | 28.87416 | 28.26044 |
| Decision Tree (`max_depth=12`) | 25.33 | 29.68 | 101.29 | - | - |
| XGBoost | 23.84 | 28.36 | 135.83 | - | - |
| Random Forest | 22.58 | 27.63 | 104.07 | - | - |
| Tuned LightGBM (row-shift lags) | 20.19 | 24.06 | 80.09 | - | - |
| **Tuned LightGBM (+ calendar-aligned lags)** | **19.92** | **23.67** | **79.03** | **21.44345** | **21.18669** |

Re-running linear `Ridge` with the new features lowered its WMAE from 74.92 to 29.34, showing the direct effect of feature engineering, while non-linear tree ensembles improved WMAE much further. Training `LightGBM` with L1 loss (`objective='regression_l1'`, `use_weights=False`, native `NaN` handling, `800` trees, `learning_rate=0.05`, `num_leaves=127` on a `365`-day window) reached 20.19 on Fold 0, and keeping single `LightGBM` worked better than blending with `XGBoost` (23.84). Adding exact calendar-day lags alongside row-shift lags improved all three rolling folds (3-fold mean WMAE: 28.25 baseline -> 21.03 -> **20.75**; Fold 0: **19.92**). Error analysis by discount level confirmed that the biggest drop comes on `>30%` discount days (WMAE 197.27 -> 85.14), although large promotions remain the hardest and smallest group (801 validation rows).

## Kaggle Submission History

- **2026-11-08:** Submitted `submission_baseline.csv` (`Recent Mean - 28 days` baseline) — Validation WMAE: `31.2676`, Public Score: `32.88808`, Private Score: `31.83556`.
- **2026-11-09:** Submitted `submission_recent_median.csv` (`Recent Median - 28 days` baseline) — Validation WMAE: `26.7680`, Public Score: `28.87416`, Private Score: `28.26044`.
- **2026-12-28:** Submitted `submission_final.csv` (`Tuned LightGBM` with calendar-aligned lags) — Validation WMAE: `19.9180`, Public Score: `21.44345`, Private Score: `21.18669` (improving over our best Assignment 1 baseline by ~7.1 points / 25%).
- Score screenshots are stored in `submissions/` (`kaggle_submission1.png`, `kaggle_submission2.png`, `kaggle_submission3.png`, `kaggle_submission_colab.png`).

## Progress Logs

- **2026-10-16:** First commit, setting up the suggested repository layout (`src/`, notebooks, and `README.md`).
- **2026-10-21:** Cleared initial Colab test code and switched to local VS Code environment.
- **2026-10-28:** Removed old local experiment and switched workflow back to Google Colab to run on the full dataset.
- **2026-11-05:** Added `load_data` function to `src/data.py`.
- **2026-11-06:** Added initial EDA plots, missing value checks, and discount/outlier inspection in `assignment1_eda_baseline.ipynb`.
- **2026-11-06:** Added data cleaning (`clean_calendar`, `clean_sales`), warehouse price normalization (`normalize_price`), and table merging (`merge_tables`) functions to `src/data.py`.
- **2026-11-08:** Added train/validation split (`split_train_val`), evaluation metrics (`calculate_metrics`), and historical mean/median baseline functions (`src/utils.py`, `src/models.py`).
- **2026-11-08:** Added `predict_recent_mean_baseline` (28 days) and `predict_ridge_baseline` to `src/models.py`, and expanded EDA plots in the notebook.
- **2026-11-08:** Updated `clean_calendar` (`'Unknown Holiday'` handling) and `normalize_price` (scaling test prices using train min/max) in `src/data.py`.
- **2026-11-08:** Completed full notebook run on the entire dataset (`4,007,367` rows), submitted `submission_baseline.csv` to Kaggle, and wrote initial `README.md`.
- **2026-11-09:** Updated `README.md` with dataset overview, Kaggle submission history, and progress logs; added `inventory` category and discount type checks, `predict_recent_median_baseline`, and removed `availability` from `predict_ridge_baseline`.
- **2026-12-08:** Started Assignment 2 notebook (`assignment2_solution.ipynb`) and added date/cyclical features (`add_date_features`) and category encoding (`encode_categories`) to `src/data.py`.
- **2026-12-09:** Added 14+ day lag, rolling, price ratio, discount count (`add_lag_rolling`) and holiday/closure neighbor features (`add_calendar_features`) to `src/data.py`.
- **2026-12-15:** Added rolling time-series validation (`get_time_fold` in `src/utils.py`), Pearson correlation plot, and shop-closure checks in `assignment2_solution.ipynb`.
- **2026-12-23:** Added `get_feature_cols` and `predict_decision_tree` to `src/models.py` and ran the `max_depth` underfitting/overfitting experiment.
- **2026-12-24:** Added `predict_random_forest` to `src/models.py` and compared it against the single tree and 28-day median baseline on Fold 0.
- **2026-12-25:** Added `predict_lightgbm` (`regression_l1`) to `src/models.py` and compared unweighted vs `sample_weight` training on Fold 0.
- **2026-12-26:** Re-tested `Ridge` with the new features (`predict_ridge_features`), tuned `LightGBM` parameters and training window length, and evaluated 3-fold rolling validation.
- **2026-12-27:** Added `predict_xgboost`, tested `LightGBM + XGBoost` blend weights and Top 10 split feature importances, and added `add_date_lags` to fix weekday drift across missing calendar dates.
- **2026-12-28:** Compared row-shift vs calendar-aligned lags across all 3 folds, added discount-level error analysis and 14-day product forecast plots, and generated `submissions/submission_final.csv`.
- **2026-12-29:** Added feature overview checks and markdown explanations to `assignment2_solution.ipynb`, uploaded final Kaggle late submission screenshot (`kaggle_submission3.png`), and updated `README.md`.
