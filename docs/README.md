## Documentation index

- [Architecture](architecture.md)
- [Project roadmap](project-roadmap.md)
- [Forecasting documentation](forecasting/README.md)
- [ONNX and hourly inference](onnx-inference.md)

## Current modeling scope

Day 5 provides one-hour-ahead Random Forest point forecasts. Day 6 adds hourly
HistGradientBoosting P10/P50/P90 forecasts. Day 7 adds validation-only split
conformal calibration and ONNX/export foundations.

No current artifact is a 15-minute production model. Battery optimization,
15-minute scheduling, ONNX 15-minute deployment, and live inference pipelines
are intentionally outside the current scope.