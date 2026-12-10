import json
import unittest
from pathlib import Path

import numpy as np

from forecasting.calibrate_uncertainty import (
    conformalize_interval,
    finite_sample_conformal_quantile,
)


class UncertaintyCalibrationTests(unittest.TestCase):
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
