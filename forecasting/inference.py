import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ONNX_DIR = PROJECT_ROOT / "models" / "onnx"
FORECAST_RESOLUTION_MINUTES = 60
FORECAST_HORIZON_MINUTES = 60


class HourlyONNXInference:
    def __init__(self, onnx_path: str | Path):
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {self.onnx_path}")
        metadata_path = self.onnx_path.with_suffix(".json")
        if not metadata_path.is_file():
            raise FileNotFoundError(f"ONNX metadata not found: {metadata_path}")
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.feature_names = list(self.metadata["ordered_feature_names"])
        self.input_dtype = str(self.metadata["input_dtype"])
        self.input_shape = list(self.metadata["input_shape"])
        if self.metadata["forecast_resolution_minutes"] != FORECAST_RESOLUTION_MINUTES:
            raise ValueError("Inference metadata is not for 60-minute forecast resolution.")
        if self.metadata["forecast_horizon_minutes"] != FORECAST_HORIZON_MINUTES:
            raise ValueError("Inference metadata is not for a 60-minute forecast horizon.")
        if not self.metadata.get("hourly_model"):
            raise ValueError("Only hourly ONNX models are accepted.")
        if self.metadata.get("fifteen_minute_production_model"):
            raise ValueError("A 15-minute production model is not accepted.")
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def predict(
        self,
        features: pd.DataFrame,
        origin_time: pd.Timestamp | str,
    ) -> pd.DataFrame:
        if not isinstance(features, pd.DataFrame):
            raise TypeError("features must be a pandas DataFrame.")
        missing = [name for name in self.feature_names if name not in features.columns]
        unexpected = [name for name in features.columns if name not in self.feature_names]
        if missing:
            raise ValueError("Missing required features: " + ", ".join(missing))
        if unexpected:
            raise ValueError("Unexpected features: " + ", ".join(unexpected))
        if len(features) == 0:
            raise ValueError("features must contain at least one row.")

        ordered = features.loc[:, self.feature_names]
        values = ordered.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("features must contain only finite numeric values.")
        if values.shape[1] != len(self.feature_names):
            raise ValueError("Input feature count does not match model metadata.")
        if self.input_dtype == "float32":
            values = values.astype(np.float32)
        elif self.input_dtype == "float64":
            values = values.astype(np.float64)
        else:
            raise ValueError(f"Unsupported input dtype: {self.input_dtype}")

        session_outputs = self.session.run(None, {self.input_name: values})
        prediction = np.asarray(session_outputs[0], dtype=float).reshape(-1)
        if len(prediction) != len(features):
            raise ValueError("ONNX Runtime returned a prediction count mismatch.")

        origin = pd.Timestamp(origin_time)
        if origin.tz is None:
            raise ValueError("origin_time must be timezone-aware UTC.")
        origin = origin.tz_convert("UTC") if origin.tz is not None else origin
        target_times = pd.DatetimeIndex([origin] * len(features)) + pd.Timedelta(minutes=60)

        return pd.DataFrame({
            "origin_time": pd.DatetimeIndex([origin] * len(features)),
            "target_time": target_times,
            "prediction_mw": prediction,
            "target": self.metadata["target"],
            "model_version": self.metadata["model_version"],
            "model_family": self.metadata["model_family"],
            "forecast_resolution_minutes": FORECAST_RESOLUTION_MINUTES,
            "forecast_horizon_minutes": FORECAST_HORIZON_MINUTES,
            "hourly_model": True,
            "fifteen_minute_production_model": False,
            "input_dtype": self.input_dtype,
            "input_shape": f"[{len(features)}, {len(self.feature_names)}]",
            "ordered_feature_names": [tuple(self.feature_names)] * len(features),
        })
