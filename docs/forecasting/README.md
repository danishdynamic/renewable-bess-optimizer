# Forecasting documentation

## Hourly split and leakage discipline

The supervised forecast horizon is exactly one hour:
`target_time = origin_time + 60 minutes`. Source observations and features from
future target timestamps are not used. The 70/15/15 split is chronological:
train, validation, held-out test.

Only training rows fit point and quantile estimators. Validation rows evaluate
model behavior and estimate conformal calibration parameters. Held-out test rows
are used only for final evaluation.

## Day 6 quantile stages

HistGradientBoostingRegressor estimators produce P10, P50, and P90. The pipeline
preserves:

1. Raw predictions.
2. Sorted quantiles to prevent crossing.
3. Sorted, nonnegative post-processed predictions.
4. Conformal-calibrated predictions.

## Finite-sample split-conformal calibration

The selected method uses:

`s_i = max(P10_i - actual_i, actual_i - P90_i, 0)`

For `n` chronological validation observations and 80% target coverage:

`k = ceil((n + 1) * 0.80)`

The expansion is the k-th smallest validation score. The calibrated interval is:

- `P10_cal = max(0, P10_physical - q)`
- `P90_cal = max(P10_cal, P90_physical + q)`
- P50 remains sorted and nonnegative.

Calibration parameters are fixed before held-out test evaluation. Ordinary
conformal guarantees assume exchangeability, which may not hold for dependent
or non-stationary hourly energy time series.

## Reports

- Day 5: `reports/forecasting/`
- Day 6: `reports/forecasting_uncertainty/`
- Day 7 calibration: `reports/forecasting_calibration/`
