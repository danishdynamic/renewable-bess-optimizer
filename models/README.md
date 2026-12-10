# Model artifacts

Binary model artifacts are generated outputs and are excluded from normal Git
tracking. They must be generated locally or obtained separately.

## Tracked audit data

The following information remains tracked:

- JSON model sidecars in `models/onnx/`.
- ONNX verification CSV summaries.
- Model configurations and feature definitions in source code.
- Calibration parameters and forecasting metrics in `reports/`.
- Model and export documentation.

## Excluded binary artifacts

The repository ignores:

- `.joblib`
- `.onnx`
- `.pkl`
- `.pt`
- `.pth`
- `.ckpt`
- `.checkpoint`
- `.safetensors`

The local `.joblib`, ONNX, and HGB/RF binaries are required by export and
inference scripts but are not part of the Git source record.

## Current hourly models

- Three verified Day 5 Random Forest ONNX point models.
- Nine unverified Day 6 HistGradientBoosting quantile ONNX models.
- Day 6 HGB and Day 5 RF joblib reference artifacts.

No artifact in this directory is a 15-minute production model.
