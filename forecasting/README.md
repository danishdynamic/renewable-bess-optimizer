# Forecasting module

This directory contains the hourly forecasting implementation.

- `forecast.py`: Day 5 point forecasts.
- `forecast_uncertainty.py`: Day 6 quantile forecasts.
- `calibrate_uncertainty.py`: Day 7 validation-only split-conformal calibration.
- `export_onnx.py`: ONNX conversion and numerical verification.
- `inference.py`: Reusable hourly ONNX inference.

All current artifacts use 60-minute resolution and a 60-minute horizon. They
are not 15-minute production models and do not implement battery optimization.