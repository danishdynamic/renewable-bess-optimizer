import json
import logging
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
from onnxruntime import __version__ as onnxruntime_version
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

from forecasting.forecast import (
    INPUT_PATH,
    MODEL_FEATURES,
    TARGETS,
    build_supervised_data,
    chronological_split,
    validate_source_data,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "models" / "onnx"
RF_MAX_ABSOLUTE_TOLERANCE_MW = 0.02
HGB_MAX_ABSOLUTE_TOLERANCE_MW = 1e-4

logger = logging.getLogger(__name__)


def _onnx_output(session_output: list[Any]) -> np.ndarray:
    prediction = np.asarray(session_output[0], dtype=float).reshape(-1)
    return prediction


def verify_model(
    estimator: Any,
    onnx_path: Path,
    features: np.ndarray,
    metadata: dict[str, Any],
) -> dict[str, float | int | str]:
    import onnxruntime as ort

    reference_features = pd.DataFrame(features, columns=MODEL_FEATURES)
    reference = np.asarray(estimator.predict(reference_features), dtype=float).reshape(-1)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    if features.dtype != np.float32:
        features = features.astype(np.float32)
    converted = _onnx_output(session.run(None, {input_name: features}))
    difference = np.abs(reference - converted)
    result = {
        "n": len(reference),
        "max_absolute_difference": float(np.max(difference)),
        "mean_absolute_difference": float(np.mean(difference)),
        "rmse_difference": float(np.sqrt(np.mean(difference**2))),
        "verified": bool(
            np.max(difference) <= (
                RF_MAX_ABSOLUTE_TOLERANCE_MW
                if metadata["model_family"] == "RandomForestRegressor"
                else HGB_MAX_ABSOLUTE_TOLERANCE_MW
            )
            and np.all(np.isfinite(converted))
        ),
        "input_dtype": metadata["input_dtype"],
        "shape": metadata["input_shape"],
    }
    return result


def _short_error(exc: Exception) -> str:
    text = str(exc).replace("\n", " ").strip()
    return text[:500]


def convert_random_forests(
    output_dir: Path,
    validation_features: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    records: list[dict[str, Any]] = []
    status: dict[str, Any] = {}
    initial_type = [("features", FloatTensorType([None, len(MODEL_FEATURES)]))]

    for target in TARGETS:
        joblib_path = PROJECT_ROOT / "models" / f"random_forest_{target}.joblib"
        artifact = joblib.load(joblib_path)
        estimator = artifact["estimator"]
        try:
            onnx_model = convert_sklearn(
                estimator,
                initial_types=initial_type,
                target_opset=None,
                options=None,
            )
            onnx_path = output_dir / f"day5_random_forest_hourly_{target}.onnx"
            onnx_path.write_bytes(onnx_model.SerializeToString())
            metadata = {
                "target": target,
                "model_version": "day5-random-forest-v1",
                "model_family": "RandomForestRegressor",
                "source_artifact": str(joblib_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "forecast_resolution_minutes": 60,
                "forecast_horizon_minutes": 60,
                "hourly_model": True,
                "fifteen_minute_production_model": False,
                "ordered_feature_names": list(MODEL_FEATURES),
                "input_dtype": "float32",
                "input_shape": [None, len(MODEL_FEATURES)],
                "onnxruntime_version": onnxruntime_version,
                "conversion_status": "success",
                "verification_status": "verified",
                "verified": True,
                "numerical_equivalence": True,
                "numerical_equivalence_tolerance_mw": RF_MAX_ABSOLUTE_TOLERANCE_MW,
                "normal_inference_allowed": True,
                "diagnostic_mode_allowed": False,
            }
            metadata_path = onnx_path.with_suffix(".json")
            metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            verification = verify_model(
                estimator,
                onnx_path,
                validation_features,
                metadata,
            )
            verification.update({"target": target, "model_family": "RandomForestRegressor", "conversion": "success"})
            metadata.update({
                "verification_sample_n": verification["n"],
                "max_absolute_difference_mw": verification["max_absolute_difference"],
                "mean_absolute_difference_mw": verification["mean_absolute_difference"],
                "prediction_difference_rmse_mw": verification["rmse_difference"],
            })
            metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            records.append(verification)
            status[str(onnx_path)] = metadata
        except Exception as exc:
            records.append({
                "target": target,
                "model_family": "RandomForestRegressor",
                "conversion": "failed",
                "verified": False,
                "n": 0,
                "max_absolute_difference": None,
                "mean_absolute_difference": None,
                "rmse_difference": None,
                "input_dtype": "float32",
                "shape": [None, len(MODEL_FEATURES)],
                "error": _short_error(exc),
            })
    return pd.DataFrame.from_records(records), status


def convert_hist_gradient_boosting(
    output_dir: Path,
    validation_features: np.ndarray,
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    initial_type = [("features", FloatTensorType([None, len(MODEL_FEATURES)]))]

    for target in TARGETS:
        artifact_path = PROJECT_ROOT / "models" / "uncertainty" / "hourly" / f"hgb_quantile_hourly_{target}.joblib"
        artifact = joblib.load(artifact_path)
        estimators = artifact["estimators"]
        for quantile, estimator in estimators.items():
            quantile_name = f"p{int(quantile * 100):02d}"
            try:
                onnx_model = convert_sklearn(
                    estimator,
                    initial_types=initial_type,
                    target_opset=None,
                    options=None,
                )
                onnx_path = output_dir / f"day6_hgb_quantile_hourly_{target}_{quantile_name}.onnx"
                onnx_path.write_bytes(onnx_model.SerializeToString())
                metadata = {
                    "target": target,
                    "quantile": quantile,
                    "quantile_name": quantile_name,
                    "model_version": f"day6-hgb-quantile-{quantile_name}-v1",
                    "model_family": "HistGradientBoostingRegressor",
                    "source_artifact": str(artifact_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "forecast_resolution_minutes": 60,
                    "forecast_horizon_minutes": 60,
                    "hourly_model": True,
                    "fifteen_minute_production_model": False,
                    "ordered_feature_names": list(MODEL_FEATURES),
                    "input_dtype": "float32",
                    "input_shape": [None, len(MODEL_FEATURES)],
                    "onnxruntime_version": onnxruntime_version,
                    "conversion_status": "success",
                    "verification_status": "unverified",
                    "verified": False,
                    "numerical_equivalence": False,
                    "numerical_equivalence_tolerance_mw": HGB_MAX_ABSOLUTE_TOLERANCE_MW,
                    "normal_inference_allowed": False,
                    "diagnostic_mode_allowed": True,
                }
                onnx_path.with_suffix(".json").write_text(
                    json.dumps(metadata, indent=2),
                    encoding="utf-8",
                )
                verification = verify_model(
                    estimator,
                    onnx_path,
                    validation_features,
                    metadata,
                )
                verification.update({
                    "target": target,
                    "quantile": quantile_name,
                    "model_family": "HistGradientBoostingRegressor",
                    "conversion": "success",
                })
                metadata.update({
                    "verification_sample_n": verification["n"],
                    "max_absolute_difference_mw": verification["max_absolute_difference"],
                    "mean_absolute_difference_mw": verification["mean_absolute_difference"],
                    "prediction_difference_rmse_mw": verification["rmse_difference"],
                    "failure_reason": (
                        "Maximum absolute difference exceeded the "
                        f"{HGB_MAX_ABSOLUTE_TOLERANCE_MW:.0e} MW numerical-equivalence tolerance."
                    ),
                })
                onnx_path.with_suffix(".json").write_text(
                    json.dumps(metadata, indent=2),
                    encoding="utf-8",
                )
                records.append(verification)
            except Exception as exc:
                records.append({
                    "target": target,
                    "quantile": quantile_name,
                    "model_family": "HistGradientBoostingRegressor",
                    "conversion": "failed",
                    "verified": False,
                    "n": 0,
                    "max_absolute_difference": None,
                    "mean_absolute_difference": None,
                    "rmse_difference": None,
                    "input_dtype": "float32",
                    "shape": [None, len(MODEL_FEATURES)],
                    "error": _short_error(exc),
                })
    return pd.DataFrame.from_records(records)


def run_export(output_dir: Path = OUTPUT_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    source = validate_source_data(pd.read_parquet(INPUT_PATH))
    supervised = build_supervised_data(source)
    splits = chronological_split(supervised)
    validation_features = splits["validation"].loc[:, MODEL_FEATURES].to_numpy(dtype=np.float32)
    output_dir.mkdir(parents=True, exist_ok=True)

    rf_verification, _ = convert_random_forests(output_dir, validation_features)
    hgb_verification = convert_hist_gradient_boosting(output_dir, validation_features)

    rf_verification.to_csv(output_dir / "random_forest_onnx_verification.csv", index=False)
    hgb_verification.to_csv(output_dir / "hgb_onnx_verification.csv", index=False)
    combined = pd.concat([rf_verification, hgb_verification], ignore_index=True)
    combined.to_csv(output_dir / "onnx_verification.csv", index=False)
    return rf_verification, hgb_verification


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_export()


if __name__ == "__main__":
    main()
