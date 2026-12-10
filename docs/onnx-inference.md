# ONNX and hourly inference

## Artifact layout

ONNX artifacts are written under `models/onnx/`. Each file has a JSON sidecar
containing target, model family/version, ordered feature names, input dtype,
shape, 60-minute resolution, 60-minute horizon, and hourly-only flags.

ONNX binaries are generated artifacts and are excluded from Git tracking.
JSON sidecars and verification CSV files are tracked audit records.

Original Day 5 and Day 6 joblib files remain reference implementations.

## Conversion and verification discipline

Random Forest conversion is prioritized. HistGradientBoosting conversion is
tested independently. Conversion success means only that an ONNX graph was
created; it does not mean predictions are numerically verified.

ONNX verification compares against the original estimator using the validation
feature matrix. The Random Forest maximum absolute tolerance is 0.02 MW.
HistGradientBoosting uses a 1e-4 MW maximum absolute tolerance. Conversion
failure or failed equivalence is documented rather than forced.

All nine Day 6 HistGradientBoosting ONNX artifacts are marked `unverified`.
Their sidecars preserve conversion status, numerical difference metrics,
the 1e-4 MW tolerance, and a failure reason. They are not eligible for normal
ONNX inference.

`HourlyONNXInference` rejects unverified models by default and rejects artifacts
whose verification metadata is missing or internally invalid. Diagnostic
testing requires `diagnostic_mode=True` and uses `diagnostic_predict()` rather
than normal `predict()`. Diagnostic output is not a verification result and
cannot enter normal inference.

## Reusable inference

`forecasting/inference.py` exposes `HourlyONNXInference`. It validates exact
feature names and ordering, finite values, shape/type metadata, timezone-aware
UTC origin timestamps, 60-minute resolution, and 60-minute horizon.

The output includes origin and target timestamps, target name, prediction,
model family/version, horizon, resolution, and explicit hourly-only flags.

## Scope limitation

These artifacts are hourly foundations only. They are not ready for
15-minute production inference or battery dispatch.
