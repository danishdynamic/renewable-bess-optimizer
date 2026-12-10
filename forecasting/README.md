# Forecasting module

This directory contains the hourly forecasting implementation.

- `forecast.py`: Day 5 point forecasts.
- `forecast_uncertainty.py`: Day 6 quantile forecasts.
- `calibrate_uncertainty.py`: Day 7 validation-only split-conformal calibration.
- `export_onnx.py`: ONNX conversion and numerical verification.
- `inference.py`: Reusable hourly ONNX inference.

All current artifacts use 60-minute resolution and a 60-minute horizon. They
are not 15-minute production models and do not implement battery optimization.
The three Day 5 Random Forest ONNX artifacts are verified. The nine Day 6
HistGradientBoosting ONNX artifacts are unverified and rejected by normal
inference; isolated diagnostic use requires explicit diagnostic mode.

ONNX and joblib binaries are excluded from Git tracking. Generate or obtain
them separately; JSON sidecars, verification summaries, source code, and
configuration remain in the repository.