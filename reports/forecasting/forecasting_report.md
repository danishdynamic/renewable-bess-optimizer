# Renewable Generation Forecasting — Day 5

## Protocol

- Forecast horizon: one hour ahead, issued after the origin-hour observation is available.
- Targets: solar_mw, total_wind_mw, and total_renewable_mw.
- Splits are chronological: 70% train, 15% validation, 15% test.
- Random Forests are fitted on train only; validation and test are not shuffled or used for fitting.
- Target-time calendar fields are known in advance. Weather, load, and generation features use only the origin time or earlier.
- Validation and test predictions are rolling one-step forecasts: observations from earlier hours may be used once they are available at a later forecast origin.
- price_eur_mwh is excluded from all model inputs. Its missing values are not imputed; negative prices remain in the source dataset.
- All time fields are UTC. No source Parquet or database table is modified.

## Source data

- Observations: 16968
- Range: 2025-01-01 00:00:00+00:00 through 2026-12-08 23:00:00+00:00
- Missing electricity prices retained: 24
- Negative electricity prices retained: 1035

## Chronological splits

- Train: 11760 targets, 2025-01-08 00:00:00+00:00 through 2026-05-12 23:00:00+00:00
- Validation: 2520 targets, 2026-05-13 00:00:00+00:00 through 2026-08-25 23:00:00+00:00
- Test: 2520 targets, 2026-08-26 00:00:00+00:00 through 2026-12-08 23:00:00+00:00

## Model configuration

- Random Forest: `{'n_estimators': 200, 'min_samples_leaf': 2, 'max_features': 1.0, 'random_state': 42, 'n_jobs': -1}`
- Random seed: 42
- Baselines: persistence at target lag 1 and seasonal naive at target lag 24.

## Validation and test metrics

| target | model | split | n | mae_mw | rmse_mw | r2 |
| --- | --- | --- | --- | --- | --- | --- |
| solar_mw | persistence | validation | 2520 | 3623.9283 | 5238.1934 | 0.9121 |
| solar_mw | seasonal_naive_24h | validation | 2520 | 2565.5782 | 4695.9637 | 0.9294 |
| solar_mw | random_forest | validation | 2520 | 795.3538 | 1349.8856 | 0.9942 |
| solar_mw | persistence | test | 2520 | 2188.5519 | 3892.7824 | 0.8918 |
| solar_mw | seasonal_naive_24h | test | 2520 | 2127.4114 | 4785.3662 | 0.8364 |
| solar_mw | random_forest | test | 2520 | 523.5639 | 1030.2130 | 0.9924 |
| total_wind_mw | persistence | validation | 2520 | 961.0492 | 1341.7738 | 0.9705 |
| total_wind_mw | seasonal_naive_24h | validation | 2520 | 6713.2204 | 8503.2549 | -0.1843 |
| total_wind_mw | random_forest | validation | 2520 | 707.9085 | 1003.6136 | 0.9835 |
| total_wind_mw | persistence | test | 2520 | 1017.4665 | 1406.4405 | 0.9859 |
| total_wind_mw | seasonal_naive_24h | test | 2520 | 8686.5436 | 11258.4340 | 0.0952 |
| total_wind_mw | random_forest | test | 2520 | 739.4821 | 1066.4356 | 0.9919 |
| total_renewable_mw | persistence | validation | 2520 | 3749.2350 | 5122.6078 | 0.9154 |
| total_renewable_mw | seasonal_naive_24h | validation | 2520 | 6499.2552 | 8421.7260 | 0.7713 |
| total_renewable_mw | random_forest | validation | 2520 | 1128.9514 | 1550.4612 | 0.9922 |
| total_renewable_mw | persistence | test | 2520 | 2542.8135 | 3867.8265 | 0.9387 |
| total_renewable_mw | seasonal_naive_24h | test | 2520 | 9018.8123 | 11561.7003 | 0.4522 |
| total_renewable_mw | random_forest | test | 2520 | 1105.7652 | 1590.8792 | 0.9896 |

## Forecast plots

![solar_mw test forecasts](solar_mw_test_forecasts.png)
![total_wind_mw test forecasts](total_wind_mw_test_forecasts.png)
![total_renewable_mw test forecasts](total_renewable_mw_test_forecasts.png)

## Interpretation notes

Validation metrics support model comparison; test metrics are the held-out final evaluation. R² can be negative when a model performs worse than predicting the test-set mean. No battery optimization or market-price forecasting is included.

## Day 5 audit findings

This audit was read-only for source data, database tables, existing model artifacts, and existing result tables. It did not retrain or overwrite models.

### Verification

- The 16,968 source observations are continuous and timezone-aware UTC.
- After lagging, 16,800 supervised rows remain. Splits are chronological and disjoint:
  - Train: 11,760 targets, 2025-01-08 00:00 UTC through 2026-05-12 23:00 UTC.
  - Validation: 2,520 targets, 2026-05-13 00:00 UTC through 2026-08-25 23:00 UTC.
  - Test: 2,520 targets, 2026-08-26 00:00 UTC through 2026-12-08 23:00 UTC.
- Every saved prediction uses `target_time - origin_time = 1 hour`. All three test models share the identical 2,520 timestamps for each target.
- Origin-time and earlier-hour weather/load/generation features contain no null values in the supervised test rows. The target timestamp, not target observations, supplies calendar fields.
- Persistence is `y(t-1)` for target `y(t)`. The seasonal-naive value is `y(t-24)`, and direct source-table checks matched every saved baseline value.
- Existing Random Forest joblib artifacts contain their feature schema, target, horizon, seed 42, and fitted estimator. Re-inference from each artifact reproduces the saved test predictions within floating-point noise (maximum absolute difference below `3e-11 MW`; no material metric difference).
- Existing tests passed for chronological split, lag alignment, target/future mutation, missing-price handling, and feature preparation. No source, model, or result file was modified by these tests.

### Solar test metrics by daylight

Daytime is defined as a target-hour observation with `shortwave_radiation_wm2 > 0`; nighttime is radiation equal to or below zero.

| Model | Period | n | MAE (MW) | RMSE (MW) | R² |
| --- | --- | ---: | ---: | ---: | ---: |
| Persistence | Daytime | 1163 | 4682.4688 | 5723.7702 | 0.8123 |
| Persistence | Nighttime | 1357 | 51.1714 | 251.4294 | -0.0355 |
| Seasonal naive (24h) | Daytime | 1163 | 4586.6536 | 7043.0459 | 0.7158 |
| Seasonal naive (24h) | Nighttime | 1357 | 19.7485 | 112.8833 | 0.7913 |
| Random Forest | Daytime | 1163 | 1109.6327 | 1513.7395 | 0.9869 |
| Random Forest | Nighttime | 1357 | 21.2809 | 84.4035 | 0.8833 |

### Solar test error by month

| Month | n | Persistence MAE / RMSE (MW) | Seasonal-naive MAE / RMSE (MW) | Random Forest MAE / RMSE (MW) |
| --- | ---: | ---: | ---: | ---: |
| 2026-08 | 144 | 3032.4038 / 4635.5869 | 3487.2226 / 6817.4816 | 629.3432 / 1100.6213 |
| 2026-09 | 720 | 3233.0313 / 5114.2395 | 2709.8670 / 5447.5914 | 636.5174 / 1153.0541 |
| 2026-10 | 744 | 2247.1313 / 3903.7608 | 2503.0057 / 5471.4436 | 609.5113 / 1181.2570 |
| 2026-11 | 720 | 1308.3132 / 2521.8907 | 1326.2429 / 3146.0619 | 380.2198 / 805.0802 |
| 2026-12 | 192 | 712.7655 / 1338.4271 | 472.2990 / 1137.2672 | 225.1482 / 445.1637 |

### Limitations

- The weather forecast is modeled from contemporaneous and historical observations in the completed feature dataset, not from truly available weather forecasts at issuance time.
- The test period is August through December 2026 and is not seasonally representative of a full year.
- Day/night grouping depends on the target-hour observed radiation value, while a strict real-time audit could instead use forecasted radiation or astronomical sunrise/sunset.
- Nighttime R² is sensitive to the small actual variance and is not a standalone measure of practical performance.
- No independent external holdout or walk-forward retraining is available beyond the fixed 70/15/15 split.
