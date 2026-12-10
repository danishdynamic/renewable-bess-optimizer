import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from forecasting.calibrate_uncertainty import (
    conformalize_interval,
    finite_sample_conformal_quantile,
)
from forecasting.forecast import MODEL_FEATURES
from forecasting.inference import HourlyONNXInference


class Day7CalibrationTests(unittest.TestCase):
    def test_finite_sample_conformal_quantile(self):
        scores = np.array([1.0, 2.0, 3.0, 4.0])
        expansion, rank = finite_sample_conformal_quantile(scores, coverage=0.80)
        self.assertEqual(rank, 4)
        self.assertAlmostEqual(expansion, 4.0)

    def test_symmetric_calibration_preserves_sorted_order_and_physical_limit(self):
        lower, upper = conformalize_interval(
            np.array([5.0, -2.0]),
            np.array([10.0, 3.0]),
            expansion=2.0,
        )
        self.assertTrue(np.all(lower >= 0.0))
        self.assertTrue(np.all(upper >= lower))
        self.assertAlmostEqual(lower[0], 3.0)
        self.assertAlmostEqual(upper[0], 12.0)
        self.assertAlmostEqual(lower[1], 0.0)
        self.assertAlmostEqual(upper[1], 5.0)


class Day7InferenceTests(unittest.TestCase):
    def test_unverified_hgb_is_rejected_by_default(self):
        root = Path(__file__).resolve().parents[1]
        onnx_path = root / "models" / "onnx" / "day6_hgb_quantile_hourly_solar_mw_p10.onnx"
        with self.assertRaisesRegex(ValueError, "Unverified ONNX model rejected"):
            HourlyONNXInference(onnx_path)

    def test_hgb_diagnostic_mode_cannot_bypass_normal_predict(self):
        root = Path(__file__).resolve().parents[1]
        onnx_path = root / "models" / "onnx" / "day6_hgb_quantile_hourly_solar_mw_p10.onnx"
        model = HourlyONNXInference(onnx_path, diagnostic_mode=True)
        features = pd.DataFrame(
            [np.zeros(len(MODEL_FEATURES), dtype=np.float64)],
            columns=MODEL_FEATURES,
        )
        with self.assertRaisesRegex(ValueError, "cannot use normal predict"):
            model.predict(features, "2026-12-08 23:00:00+00:00")
        diagnostic = model.diagnostic_predict(
            features,
            "2026-12-08 23:00:00+00:00",
        )
        self.assertTrue(diagnostic.loc[0, "diagnostic_output"])

    def test_missing_verification_metadata_is_rejected_even_in_diagnostic_mode(self):
        root = Path(__file__).resolve().parents[1]
        source_onnx = root / "models" / "onnx" / "day6_hgb_quantile_hourly_solar_mw_p10.onnx"
        source_metadata = source_onnx.with_suffix(".json")
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary = Path(temporary_directory)
            onnx_path = temporary / "model.onnx"
            onnx_path.write_bytes(source_onnx.read_bytes())
            metadata = json.loads(source_metadata.read_text(encoding="utf-8"))
            metadata.pop("verified")
            onnx_path.with_suffix(".json").write_text(
                json.dumps(metadata),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Missing ONNX verification metadata"):
                HourlyONNXInference(onnx_path, diagnostic_mode=True)

    def test_invalid_verification_status_is_rejected(self):
        root = Path(__file__).resolve().parents[1]
        source_onnx = root / "models" / "onnx" / "day5_random_forest_hourly_solar_mw.onnx"
        source_metadata = source_onnx.with_suffix(".json")
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary = Path(temporary_directory)
            onnx_path = temporary / "model.onnx"
            onnx_path.write_bytes(source_onnx.read_bytes())
            metadata = json.loads(source_metadata.read_text(encoding="utf-8"))
            metadata["verification_status"] = "unknown"
            onnx_path.with_suffix(".json").write_text(
                json.dumps(metadata),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "verification_status"):
                HourlyONNXInference(onnx_path)

    def test_rf_onnx_metadata_and_inference_contract(self):
        root = Path(__file__).resolve().parents[1]
        onnx_path = root / "models" / "onnx" / "day5_random_forest_hourly_solar_mw.onnx"
        metadata_path = onnx_path.with_suffix(".json")
        if not onnx_path.is_file():
            self.skipTest("No verified solar Random Forest ONNX artifact exists.")

        model = HourlyONNXInference(onnx_path)
        features = pd.DataFrame(
            [np.zeros(len(MODEL_FEATURES), dtype=np.float64)],
            columns=MODEL_FEATURES,
        )
        result = model.predict(features, "2026-12-08 23:00:00+00:00")

        self.assertEqual(len(result), 1)
        self.assertEqual(result.loc[0, "target"], "solar_mw")
        self.assertEqual(result.loc[0, "forecast_resolution_minutes"], 60)
        self.assertEqual(result.loc[0, "forecast_horizon_minutes"], 60)
        self.assertTrue(result.loc[0, "hourly_model"])
        self.assertFalse(result.loc[0, "fifteen_minute_production_model"])
        self.assertEqual(result.loc[0, "target_time"] - result.loc[0, "origin_time"], pd.Timedelta(minutes=60))
        self.assertEqual(str(result.loc[0, "origin_time"].tz), "UTC")
        self.assertTrue(metadata_path.is_file())
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.assertEqual(metadata["ordered_feature_names"], list(MODEL_FEATURES))

    def test_inference_rejects_missing_features(self):
        root = Path(__file__).resolve().parents[1]
        onnx_path = root / "models" / "onnx" / "day5_random_forest_hourly_solar_mw.onnx"
        if not onnx_path.is_file():
            self.skipTest("No solar Random Forest ONNX artifact exists.")
        model = HourlyONNXInference(onnx_path)
        with self.assertRaisesRegex(ValueError, "Missing required features"):
            model.predict(pd.DataFrame({"wrong": [1.0]}), "2026-12-08 23:00:00+00:00")

    def test_calibration_parameters_are_validation_only_and_ranked(self):
        root = Path(__file__).resolve().parents[1]
        parameter_path = root / "reports" / "forecasting_calibration" / "conformal_parameters.json"
        if not parameter_path.is_file():
            self.skipTest("Calibration parameters have not been generated.")
        parameters = json.loads(parameter_path.read_text(encoding="utf-8"))
        self.assertTrue(parameters["validation_only"])
        self.assertEqual(parameters["coverage"], 0.80)
        self.assertEqual(parameters["forecast_resolution_minutes"], 60)
        self.assertEqual(parameters["forecast_horizon_minutes"], 60)
        for target_parameters in parameters["targets"].values():
            self.assertEqual(target_parameters["finite_sample_rank"], 2017)
            self.assertGreaterEqual(target_parameters["expansion_mw"], 0.0)


if __name__ == "__main__":
    unittest.main()
