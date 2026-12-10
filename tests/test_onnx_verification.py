import json
import unittest
from pathlib import Path

import pandas as pd


class ONNXVerificationTests(unittest.TestCase):
    def test_three_random_forest_artifacts_are_verified(self):
        root = Path(__file__).resolve().parents[1]
        verification = pd.read_csv(
            root / "models" / "onnx" / "random_forest_onnx_verification.csv"
        )
        self.assertEqual(len(verification), 3)
        self.assertTrue(verification["verified"].all())

        for _, row in verification.iterrows():
            metadata_path = (
                root
                / "models"
                / "onnx"
                / f"day5_random_forest_hourly_{row['target']}.json"
            )
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(metadata["verification_status"], "verified")
            self.assertTrue(metadata["normal_inference_allowed"])

    def test_nine_hgb_artifacts_are_unverified(self):
        root = Path(__file__).resolve().parents[1]
        verification = pd.read_csv(
            root / "models" / "onnx" / "hgb_onnx_verification.csv"
        )
        self.assertEqual(len(verification), 9)
        self.assertFalse(verification["verified"].any())
        self.assertTrue(
            (verification["numerical_equivalence_tolerance_mw"] == 1e-4).all()
        )

        for sidecar in (root / "models" / "onnx").glob(
            "day6_hgb_quantile_hourly_*.json"
        ):
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            self.assertEqual(metadata["verification_status"], "unverified")
            self.assertFalse(metadata["normal_inference_allowed"])
            self.assertTrue(metadata["failure_reason"])


if __name__ == "__main__":
    unittest.main()
