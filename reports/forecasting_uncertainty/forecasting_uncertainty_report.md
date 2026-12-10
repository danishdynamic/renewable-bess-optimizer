# Renewable Generation Quantile Forecasting - Day 6

## Scope

- Hourly, one-hour-ahead quantile forecasts for solar_mw, total_wind_mw, and total_renewable_mw.
- These models are separate from future 15-minute production forecasting models.
- Existing Day 5 artifacts and reports are not modified.

## Model and validation

- Estimator: HistGradientBoostingRegressor; version and quantile support verified with scikit-learn.
- Parameters: `{'loss': 'quantile', 'learning_rate': 0.05, 'max_iter': 200, 'max_leaf_nodes': 31, 'min_samples_leaf': 20, 'l2_regularization': 0.0, 'early_stopping': False, 'random_state': 42}`.
- Quantiles: P10=0.10, P50=0.50, P90=0.90.
- Train partition only: all nine target/quantile estimators are fitted on training rows.
- Validation partition: model evaluation and no fitting.
- Held-out test partition: final evaluation only.
- The 15-minute production forecasting design is intentionally out of scope.

## Chronological splits

- Train: 11760 targets, 2025-01-08 00:00:00+00:00 through 2026-05-12 23:00:00+00:00.
- Validation: 2520 targets, 2026-05-13 00:00:00+00:00 through 2026-08-25 23:00:00+00:00.
- Test: 2520 targets, 2026-08-26 00:00:00+00:00 through 2026-12-08 23:00:00+00:00.

## Quantile and interval metrics

| target | split | stage | quantile | n | pinball_loss | mae_mw | rmse_mw | coverage | coverage_gap | mean_width_mw | median_width_mw |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| solar_mw | validation | raw | p10 | 2520 | 298.197507 | nan | nan | nan | nan | nan | nan |
| solar_mw | validation | raw | p50 | 2520 | 435.598996 | 871.197992 | 1495.124330 | nan | nan | nan | nan |
| solar_mw | validation | raw | p90 | 2520 | 314.411929 | nan | nan | nan | nan | nan | nan |
| solar_mw | validation | raw | p10_p90_interval | 2520 | nan | nan | nan | 0.672222 | -0.127778 | 3288.997421 | 2373.281521 |
| solar_mw | validation | crossing_sorted | p10 | 2520 | 297.437919 | nan | nan | nan | nan | nan | nan |
| solar_mw | validation | crossing_sorted | p50 | 2520 | 431.190231 | 862.380462 | 1488.044399 | nan | nan | nan | nan |
| solar_mw | validation | crossing_sorted | p90 | 2520 | 310.917550 | nan | nan | nan | nan | nan | nan |
| solar_mw | validation | crossing_sorted | p10_p90_interval | 2520 | nan | nan | nan | 0.695238 | -0.104762 | 3310.654251 | 2389.924029 |
| solar_mw | validation | final_nonnegative | p10 | 2520 | 297.427911 | nan | nan | nan | nan | nan | nan |
| solar_mw | validation | final_nonnegative | p50 | 2520 | 431.190231 | 862.380462 | 1488.044399 | nan | nan | nan | nan |
| solar_mw | validation | final_nonnegative | p90 | 2520 | 310.917550 | nan | nan | nan | nan | nan | nan |
| solar_mw | validation | final_nonnegative | p10_p90_interval | 2520 | nan | nan | nan | 0.695238 | -0.104762 | 3310.554175 | 2389.924029 |
| solar_mw | test | raw | p10 | 2520 | 180.034705 | nan | nan | nan | nan | nan | nan |
| solar_mw | test | raw | p50 | 2520 | 286.638320 | 573.276640 | 1133.177041 | nan | nan | nan | nan |
| solar_mw | test | raw | p90 | 2520 | 171.566706 | nan | nan | nan | nan | nan | nan |
| solar_mw | test | raw | p10_p90_interval | 2520 | nan | nan | nan | 0.351190 | -0.448810 | 1931.566455 | 44.198893 |
| solar_mw | test | crossing_sorted | p10 | 2520 | 175.351863 | nan | nan | nan | nan | nan | nan |
| solar_mw | test | crossing_sorted | p50 | 2520 | 286.303161 | 572.606322 | 1133.518727 | nan | nan | nan | nan |
| solar_mw | test | crossing_sorted | p90 | 2520 | 169.646325 | nan | nan | nan | nan | nan | nan |
| solar_mw | test | crossing_sorted | p10_p90_interval | 2520 | nan | nan | nan | 0.358730 | -0.441270 | 1948.912408 | 45.979220 |
| solar_mw | test | final_nonnegative | p10 | 2520 | 175.284488 | nan | nan | nan | nan | nan | nan |
| solar_mw | test | final_nonnegative | p50 | 2520 | 286.302889 | 572.605778 | 1133.518727 | nan | nan | nan | nan |
| solar_mw | test | final_nonnegative | p90 | 2520 | 169.646325 | nan | nan | nan | nan | nan | nan |
| solar_mw | test | final_nonnegative | p10_p90_interval | 2520 | nan | nan | nan | 0.358730 | -0.441270 | 1948.238658 | 44.188906 |
| total_wind_mw | validation | raw | p10 | 2520 | 160.405976 | nan | nan | nan | nan | nan | nan |
| total_wind_mw | validation | raw | p50 | 2520 | 331.186452 | 662.372903 | 943.738162 | nan | nan | nan | nan |
| total_wind_mw | validation | raw | p90 | 2520 | 190.253440 | nan | nan | nan | nan | nan | nan |
| total_wind_mw | validation | raw | p10_p90_interval | 2520 | nan | nan | nan | 0.701190 | -0.098810 | 1997.793511 | 1818.057759 |
| total_wind_mw | validation | crossing_sorted | p10 | 2520 | 160.178966 | nan | nan | nan | nan | nan | nan |
| total_wind_mw | validation | crossing_sorted | p50 | 2520 | 331.093086 | 662.186172 | 943.571971 | nan | nan | nan | nan |
| total_wind_mw | validation | crossing_sorted | p90 | 2520 | 190.166962 | nan | nan | nan | nan | nan | nan |
| total_wind_mw | validation | crossing_sorted | p10_p90_interval | 2520 | nan | nan | nan | 0.701984 | -0.098016 | 1998.810645 | 1819.669738 |
| total_wind_mw | validation | final_nonnegative | p10 | 2520 | 160.178966 | nan | nan | nan | nan | nan | nan |
| total_wind_mw | validation | final_nonnegative | p50 | 2520 | 331.093086 | 662.186172 | 943.571971 | nan | nan | nan | nan |
| total_wind_mw | validation | final_nonnegative | p90 | 2520 | 190.166962 | nan | nan | nan | nan | nan | nan |
| total_wind_mw | validation | final_nonnegative | p10_p90_interval | 2520 | nan | nan | nan | 0.701984 | -0.098016 | 1998.810645 | 1819.669738 |
| total_wind_mw | test | raw | p10 | 2520 | 218.438586 | nan | nan | nan | nan | nan | nan |
| total_wind_mw | test | raw | p50 | 2520 | 374.654409 | 749.308817 | 1115.152601 | nan | nan | nan | nan |
| total_wind_mw | test | raw | p90 | 2520 | 228.180309 | nan | nan | nan | nan | nan | nan |
| total_wind_mw | test | raw | p10_p90_interval | 2520 | nan | nan | nan | 0.713095 | -0.086905 | 2656.127450 | 2096.274460 |
| total_wind_mw | test | crossing_sorted | p10 | 2520 | 218.176565 | nan | nan | nan | nan | nan | nan |
| total_wind_mw | test | crossing_sorted | p50 | 2520 | 374.661315 | 749.322630 | 1115.252549 | nan | nan | nan | nan |
| total_wind_mw | test | crossing_sorted | p90 | 2520 | 227.954683 | nan | nan | nan | nan | nan | nan |
| total_wind_mw | test | crossing_sorted | p10_p90_interval | 2520 | nan | nan | nan | 0.713889 | -0.086111 | 2657.329304 | 2096.274460 |
| total_wind_mw | test | final_nonnegative | p10 | 2520 | 218.176565 | nan | nan | nan | nan | nan | nan |
| total_wind_mw | test | final_nonnegative | p50 | 2520 | 374.661315 | 749.322630 | 1115.252549 | nan | nan | nan | nan |
| total_wind_mw | test | final_nonnegative | p90 | 2520 | 227.954683 | nan | nan | nan | nan | nan | nan |
| total_wind_mw | test | final_nonnegative | p10_p90_interval | 2520 | nan | nan | nan | 0.713889 | -0.086111 | 2657.329304 | 2096.274460 |
| total_renewable_mw | validation | raw | p10 | 2520 | 377.298933 | nan | nan | nan | nan | nan | nan |
| total_renewable_mw | validation | raw | p50 | 2520 | 598.965764 | 1197.931528 | 1658.381418 | nan | nan | nan | nan |
| total_renewable_mw | validation | raw | p90 | 2520 | 359.431315 | nan | nan | nan | nan | nan | nan |
| total_renewable_mw | validation | raw | p10_p90_interval | 2520 | nan | nan | nan | 0.649206 | -0.150794 | 4273.303470 | 3363.483790 |
| total_renewable_mw | validation | crossing_sorted | p10 | 2520 | 374.133419 | nan | nan | nan | nan | nan | nan |
| total_renewable_mw | validation | crossing_sorted | p50 | 2520 | 596.098157 | 1192.196314 | 1650.050471 | nan | nan | nan | nan |
| total_renewable_mw | validation | crossing_sorted | p90 | 2520 | 359.433488 | nan | nan | nan | nan | nan | nan |
| total_renewable_mw | validation | crossing_sorted | p10_p90_interval | 2520 | nan | nan | nan | 0.654365 | -0.145635 | 4288.380838 | 3371.328100 |
| total_renewable_mw | validation | final_nonnegative | p10 | 2520 | 374.133419 | nan | nan | nan | nan | nan | nan |
| total_renewable_mw | validation | final_nonnegative | p50 | 2520 | 596.098157 | 1192.196314 | 1650.050471 | nan | nan | nan | nan |
| total_renewable_mw | validation | final_nonnegative | p90 | 2520 | 359.433488 | nan | nan | nan | nan | nan | nan |
| total_renewable_mw | validation | final_nonnegative | p10_p90_interval | 2520 | nan | nan | nan | 0.654365 | -0.145635 | 4288.380838 | 3371.328100 |
| total_renewable_mw | test | raw | p10 | 2520 | 362.151081 | nan | nan | nan | nan | nan | nan |
| total_renewable_mw | test | raw | p50 | 2520 | 567.006234 | 1134.012469 | 1635.564685 | nan | nan | nan | nan |
| total_renewable_mw | test | raw | p90 | 2520 | 358.533445 | nan | nan | nan | nan | nan | nan |
| total_renewable_mw | test | raw | p10_p90_interval | 2520 | nan | nan | nan | 0.646032 | -0.153968 | 3963.890809 | 2908.298011 |
| total_renewable_mw | test | crossing_sorted | p10 | 2520 | 358.003401 | nan | nan | nan | nan | nan | nan |
| total_renewable_mw | test | crossing_sorted | p50 | 2520 | 567.928701 | 1135.857402 | 1636.559414 | nan | nan | nan | nan |
| total_renewable_mw | test | crossing_sorted | p90 | 2520 | 356.995803 | nan | nan | nan | nan | nan | nan |
| total_renewable_mw | test | crossing_sorted | p10_p90_interval | 2520 | nan | nan | nan | 0.650000 | -0.150000 | 3975.797947 | 2920.804559 |
| total_renewable_mw | test | final_nonnegative | p10 | 2520 | 358.003401 | nan | nan | nan | nan | nan | nan |
| total_renewable_mw | test | final_nonnegative | p50 | 2520 | 567.928701 | 1135.857402 | 1636.559414 | nan | nan | nan | nan |
| total_renewable_mw | test | final_nonnegative | p90 | 2520 | 356.995803 | nan | nan | nan | nan | nan | nan |
| total_renewable_mw | test | final_nonnegative | p10_p90_interval | 2520 | nan | nan | nan | 0.650000 | -0.150000 | 3975.797947 | 2920.804559 |

## Crossing and clipping summary

| target | split | n | crossing_count | crossing_rate | clipped_value_count | clipped_p10_count | clipped_p50_count | clipped_p90_count | max_clipping_adjustment_mw | day5_rf_mae_mw | day5_rf_rmse_mw | p50_mae_mw | p50_rmse_mw |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| solar_mw | validation | 2520 | 488 | 0.193651 | 18 | 18 | 0 | 0 | 28.973411 | 795.353772 | 1349.885617 | 862.380462 | 1488.044399 |
| solar_mw | test | 2520 | 302 | 0.119841 | 106 | 106 | 1 | 0 | 103.272733 | 523.563910 | 1030.212994 | 572.605778 | 1133.518727 |
| total_wind_mw | validation | 2520 | 26 | 0.010317 | 0 | 0 | 0 | 0 | 0.000000 | 707.908468 | 1003.613614 | 662.186172 | 943.571971 |
| total_wind_mw | test | 2520 | 37 | 0.014683 | 0 | 0 | 0 | 0 | 0.000000 | 739.482111 | 1066.435571 | 749.322630 | 1115.252549 |
| total_renewable_mw | validation | 2520 | 130 | 0.051587 | 0 | 0 | 0 | 0 | 0.000000 | 1128.951402 | 1550.461189 | 1192.196314 | 1650.050471 |
| total_renewable_mw | test | 2520 | 107 | 0.042460 | 0 | 0 | 0 | 0 | 0.000000 | 1105.765151 | 1590.879218 | 1135.857402 | 1636.559414 |

## Processing assumptions

- Raw predictions are reported before crossing correction.
- Quantile crossing is corrected by sorting P10, P50, and P90 at each timestamp.
- Crossing-corrected predictions are then clipped to nonnegative MW values.
- Final metrics correspond to sorted, nonnegative forecasts.
- Pinball loss uses q=0.10, q=0.50, and q=0.90.
- P10-P90 interval coverage is an empirical fraction over the same timestamps as width.

## Limitations

- Independent quantile estimators can cross and may be miscalibrated despite pinball-loss training.
- Sorting and clipping are post-processing corrections and do not alter training.
- The test period is a held-out chronological block and may not represent all seasons.
- The 80% nominal interval can differ materially from empirical coverage.
- Weather and load features come from the completed hourly feature dataset; this is not a live weather-forecast availability study.
- No battery optimization, 15-minute forecasting, ONNX export, or live inference is included.
