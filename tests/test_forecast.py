import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from forecasting.forecast import (
    GENERATION_COLUMNS,
    MODEL_FEATURES,
    TARGETS,
    build_supervised_data,
    chronological_split,
    run_forecasting,
    validate_source_data,
)


def make_dataset(periods=360):
    time = pd.date_range(
        "2025-01-01 00:00",
        periods=periods,
        freq="h",
        tz="UTC",
    )
    position = np.arange(periods, dtype=float)
    solar = 500 + 200 * np.sin(position / 24 * 2 * np.pi)
    onshore = 10000 + position * 0.7 + 300 * np.sin(position / 168 * 2 * np.pi)
    offshore = 2500 + position * 0.2 + 100 * np.cos(position / 72 * 2 * np.pi)
    wind = onshore + offshore

    return pd.DataFrame({
        "time": time,
        "solar_mw": solar,
        "wind_onshore_mw": onshore,
        "wind_offshore_mw": offshore,
        "total_wind_mw": wind,
        "total_renewable_mw": wind + solar,
        "price_eur_mwh": np.where(position % 17 == 0, np.nan, position - 20),
        "load_mw": 50000 + 1000 * np.sin(position / 24 * 2 * np.pi),
        "temperature_c": 10 + 5 * np.sin(position / 8760 * 2 * np.pi),
        "wind_speed_10m_ms": 5 + np.sin(position / 24 * 2 * np.pi),
        "cloud_cover_pct": 50 + 20 * np.cos(position / 48 * 2 * np.pi),
        "shortwave_radiation_wm2": np.maximum(
            0,
            300 * np.sin((position % 24 - 6) / 12 * np.pi),
        ),
        "precipitation_mm": (position % 13) / 10,
    })


class ForecastTests(unittest.TestCase):
    def setUp(self):
        self.data = make_dataset()

    def test_chronological_splits_are_ordered_and_disjoint(self):
        supervised = build_supervised_data(self.data)
        splits = chronological_split(supervised)

        self.assertEqual(list(splits), ["train", "validation", "test"])
        self.assertLess(
            splits["train"]["target_time"].max(),
            splits["validation"]["target_time"].min(),
        )
        self.assertLess(
            splits["validation"]["target_time"].max(),
            splits["test"]["target_time"].min(),
        )
        self.assertTrue(
            all(
                split["target_time"].is_monotonic_increasing
                for split in splits.values()
            )
        )

    def test_target_alignment_lag_semantics_and_past_only_features(self):
        supervised = build_supervised_data(self.data)
        row = supervised.loc[supervised["origin_time"] == self.data.loc[200, "time"]].iloc[0]

        self.assertEqual(row["target_time"], self.data.loc[201, "time"])
        self.assertEqual(row["actual_solar_mw"], self.data.loc[201, "solar_mw"])
        self.assertEqual(row["solar_mw_persistence"], self.data.loc[200, "solar_mw"])
        self.assertEqual(
            row["solar_mw_seasonal_naive_24h"],
            self.data.loc[177, "solar_mw"],
        )
        self.assertNotIn("price_eur_mwh", MODEL_FEATURES)

        modified = self.data.copy()
        modified.loc[201, "solar_mw"] = 999999
        modified.loc[201, "temperature_c"] = 999999
        modified.loc[201, "wind_speed_10m_ms"] = 999999
        modified.loc[201, "cloud_cover_pct"] = 999999
        modified.loc[201, "shortwave_radiation_wm2"] = 999999
        modified.loc[201, "precipitation_mm"] = 999999
        modified.loc[201, "load_mw"] = 999999
        changed = build_supervised_data(modified)
        changed_row = changed.loc[
            changed["origin_time"] == self.data.loc[200, "time"]
        ].iloc[0]
        self.assertEqual(
            row.loc[list(MODEL_FEATURES)].tolist(),
            changed_row.loc[list(MODEL_FEATURES)].tolist(),
        )
        self.assertNotEqual(
            row["actual_solar_mw"],
            changed_row["actual_solar_mw"],
        )

        for column in GENERATION_COLUMNS:
            for lag in (1, 2, 24, 48, 168):
                self.assertIn(f"{column}_lag_{lag}h", MODEL_FEATURES)

    def test_missing_prices_remain_null_without_dropping_forecast_rows(self):
        missing_count = int(self.data["price_eur_mwh"].isna().sum())
        supervised = build_supervised_data(self.data)

        self.assertGreater(missing_count, 0)
        self.assertEqual(len(supervised), len(self.data) - 168)
        self.assertNotIn("price_eur_mwh", MODEL_FEATURES)
        self.assertEqual(
            int(validate_source_data(self.data)["price_eur_mwh"].isna().sum()),
            missing_count,
        )

    def test_pipeline_writes_predictions_metrics_plots_and_models(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            output_dir = root / "reports" / "forecasting"
            models_dir = root / "models"
            predictions, metrics = run_forecasting(
                self.data,
                output_dir=output_dir,
                models_dir=models_dir,
            )
            repeat_predictions, _ = run_forecasting(
                self.data,
                output_dir=root / "reports" / "forecasting_repeat",
                models_dir=root / "models_repeat",
            )

            self.assertEqual(set(predictions["target"]), set(TARGETS))
            self.assertEqual(
                set(predictions["split"]),
                {"validation", "test"},
            )
            self.assertEqual(len(metrics), len(TARGETS) * 3 * 2)
            self.assertTrue(
                {"mae_mw", "rmse_mw", "r2"}.issubset(metrics.columns)
            )
            self.assertTrue(predictions["prediction_mw"].notna().all())
            self.assertTrue(
                (
                    predictions["target_time"] - predictions["origin_time"]
                ).eq(pd.Timedelta(hours=1)).all()
            )
            pd.testing.assert_frame_equal(predictions, repeat_predictions)
            self.assertTrue((output_dir / "predictions.parquet").is_file())
            self.assertTrue((output_dir / "metrics.csv").is_file())
            self.assertTrue((output_dir / "forecasting_report.md").is_file())
            self.assertEqual(len(list(output_dir.glob("*_test_forecasts.png"))), 3)
            self.assertEqual(len(list(models_dir.glob("*.joblib"))), len(TARGETS))


if __name__ == "__main__":
    unittest.main()
