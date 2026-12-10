# Renewable Generation Conformal Calibration - Day 7

## Selection procedure

- One symmetric split-conformal method was selected before test evaluation.
- It uses sorted, physically post-processed P10/P90 validation intervals.
- It was not repeatedly changed based on validation or test coverage.
- Calibration parameters are estimated from validation actuals only.
- The held-out test actuals are used only after parameters are fixed.

## Finite-sample conformal definition

- For n validation rows, nonconformity score:
- `s_i = max(P10_i - y_i, y_i - P90_i, 0)`.
- Finite-sample rank: `k = ceil((n + 1) * 0.80)`.
- Expansion: `q = the k-th smallest validation score`.
- Calibrated interval:
- `P10_cal = max(0, P10_sorted_physical - q)`.
- `P90_cal = max(P10_cal, P90_sorted_physical + q)`.

## Assumptions and limitations

- Ordinary conformal coverage guarantees assume exchangeability.
- Hourly energy observations are temporally dependent and may be non-stationary.
- Therefore, these intervals are not guaranteed to achieve exact 80% coverage.
- Nonnegative clipping is applied after sorting and again to the calibrated lower bound.
- This implementation does not use test actuals to tune or modify q.
- All artifacts remain hourly: 60-minute resolution and 60-minute horizon.

## Stage metrics

| target | split | stage | n | P50 MAE (MW) | P50 RMSE (MW) | coverage | coverage gap | mean width (MW) | median width (MW) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| solar_mw | validation | raw | 2520 | 871.197992 | 1495.124330 | 0.672222 | -0.127778 | 3288.997421 | 2373.281521 |
| solar_mw | validation | sorted | 2520 | 862.380462 | 1488.044399 | 0.695238 | -0.104762 | 3310.654251 | 2389.924029 |
| solar_mw | validation | physically_postprocessed | 2520 | 862.380462 | 1488.044399 | 0.695238 | -0.104762 | 3310.554175 | 2389.924029 |
| solar_mw | validation | conformal_calibrated | 2520 | 862.380462 | 1488.044399 | 0.800397 | 0.000397 | 3549.950600 | 2666.573503 |
| solar_mw | test | raw | 2520 | 573.276640 | 1133.177041 | 0.351190 | -0.448810 | 1931.566455 | 44.198893 |
| solar_mw | test | sorted | 2520 | 572.606322 | 1133.518727 | 0.358730 | -0.441270 | 1948.912408 | 45.979220 |
| solar_mw | test | physically_postprocessed | 2520 | 572.605778 | 1133.518727 | 0.358730 | -0.441270 | 1948.238658 | 44.188906 |
| solar_mw | test | conformal_calibrated | 2520 | 572.605778 | 1133.518727 | 0.859127 | 0.059127 | 2150.835681 | 186.579716 |
| total_wind_mw | validation | raw | 2520 | 662.372903 | 943.738162 | 0.701190 | -0.098810 | 1997.793511 | 1818.057759 |
| total_wind_mw | validation | sorted | 2520 | 662.186172 | 943.571971 | 0.701984 | -0.098016 | 1998.810645 | 1819.669738 |
| total_wind_mw | validation | physically_postprocessed | 2520 | 662.186172 | 943.571971 | 0.701984 | -0.098016 | 1998.810645 | 1819.669738 |
| total_wind_mw | validation | conformal_calibrated | 2520 | 662.186172 | 943.571971 | 0.800397 | 0.000397 | 2352.431575 | 2173.290669 |
| total_wind_mw | test | raw | 2520 | 749.308817 | 1115.152601 | 0.713095 | -0.086905 | 2656.127450 | 2096.274460 |
| total_wind_mw | test | sorted | 2520 | 749.322630 | 1115.252549 | 0.713889 | -0.086111 | 2657.329304 | 2096.274460 |
| total_wind_mw | test | physically_postprocessed | 2520 | 749.322630 | 1115.252549 | 0.713889 | -0.086111 | 2657.329304 | 2096.274460 |
| total_wind_mw | test | conformal_calibrated | 2520 | 749.322630 | 1115.252549 | 0.801190 | 0.001190 | 3010.950235 | 2449.895391 |
| total_renewable_mw | validation | raw | 2520 | 1197.931528 | 1658.381418 | 0.649206 | -0.150794 | 4273.303470 | 3363.483790 |
| total_renewable_mw | validation | sorted | 2520 | 1192.196314 | 1650.050471 | 0.654365 | -0.145635 | 4288.380838 | 3371.328100 |
| total_renewable_mw | validation | physically_postprocessed | 2520 | 1192.196314 | 1650.050471 | 0.654365 | -0.145635 | 4288.380838 | 3371.328100 |
| total_renewable_mw | validation | conformal_calibrated | 2520 | 1192.196314 | 1650.050471 | 0.800397 | 0.000397 | 5188.107196 | 4271.054459 |
| total_renewable_mw | test | raw | 2520 | 1134.012469 | 1635.564685 | 0.646032 | -0.153968 | 3963.890809 | 2908.298011 |
| total_renewable_mw | test | sorted | 2520 | 1135.857402 | 1636.559414 | 0.650000 | -0.150000 | 3975.797947 | 2920.804559 |
| total_renewable_mw | test | physically_postprocessed | 2520 | 1135.857402 | 1636.559414 | 0.650000 | -0.150000 | 3975.797947 | 2920.804559 |
| total_renewable_mw | test | conformal_calibrated | 2520 | 1135.857402 | 1636.559414 | 0.795238 | -0.004762 | 4875.524305 | 3820.530918 |

## Parameters

```json
{
  "coverage": 0.8,
  "forecast_resolution_minutes": 60,
  "forecast_horizon_minutes": 60,
  "model_type": "symmetric split-conformal expansion",
  "validation_only": true,
  "targets": {
    "solar_mw": {
      "validation_n": 2520,
      "finite_sample_rank": 2017,
      "expansion_mw": 138.32473691216728,
      "score_formula": "max(p10 - actual, actual - p90, 0)",
      "validation_crossing_count": 488,
      "validation_crossing_rate": 0.19365079365079366,
      "validation_clipping_count": 18
    },
    "total_wind_mw": {
      "validation_n": 2520,
      "finite_sample_rank": 2017,
      "expansion_mw": 176.81046546200378,
      "score_formula": "max(p10 - actual, actual - p90, 0)",
      "validation_crossing_count": 26,
      "validation_crossing_rate": 0.010317460317460317,
      "validation_clipping_count": 0
    },
    "total_renewable_mw": {
      "validation_n": 2520,
      "finite_sample_rank": 2017,
      "expansion_mw": 449.8631792300357,
      "score_formula": "max(p10 - actual, actual - p90, 0)",
      "validation_crossing_count": 130,
      "validation_crossing_rate": 0.051587301587301584,
      "validation_clipping_count": 0
    }
  }
}
```
