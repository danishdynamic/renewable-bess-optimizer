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
