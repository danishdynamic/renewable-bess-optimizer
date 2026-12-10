import tempfile
import unittest
from pathlib import Path

import pandas as pd

from forecasting.eda import (
    FEATURE_COLUMNS,
    analyze_dataset,
    run_eda,
    validate_dataset,
)


def make_dataset(index):
    rows = []
    for position, timestamp in enumerate(index):
        rows.append({
            "time": timestamp,
            "solar_mw": float(position),
            "wind_onshore_mw": float(position + 1),
            "wind_offshore_mw": float(position + 2),
            "total_wind_mw": float(2 * position + 3),
            "total_renewable_mw": float(3 * position + 3),
            "load_mw": float(50 + position),
            "price_eur_mwh": -5.0 if position == 0 else float(position),
            "temperature_c": float(5 + position),
            "wind_speed_10m_ms": float(position) / 2,
            "cloud_cover_pct": float(position * 10),
            "shortwave_radiation_wm2": float(position * 20),
            "precipitation_mm": float(position) / 10,
        })
    return pd.DataFrame(rows, columns=["time", *FEATURE_COLUMNS])


class EdaTests(unittest.TestCase):
    def setUp(self):
        self.index = pd.date_range(
            "2025-01-01 00:00",
            periods=4,
            freq="h",
            tz="UTC",
        )
        self.data = make_dataset(self.index)

    def test_requires_utc_aware_unique_timestamps(self):
        naive = self.data.copy()
        naive["time"] = naive["time"].dt.tz_localize(None)
        with self.assertRaisesRegex(ValueError, "timezone-aware UTC"):
            validate_dataset(naive)

        duplicate = pd.concat(
            [self.data, self.data.iloc[[0]]],
            ignore_index=True,
        )
        with self.assertRaisesRegex(ValueError, "duplicate timestamp"):
            validate_dataset(duplicate)

    def test_analysis_reports_gaps_missingness_and_negative_prices(self):
        data = self.data.drop(index=2).reset_index(drop=True)
        data.loc[0, "temperature_c"] = None
        analysis = analyze_dataset(data, self.index)

        self.assertEqual(len(analysis["missing_times"]), 1)
        self.assertEqual(analysis["missing_values"]["temperature_c"], 1)
        self.assertEqual(analysis["negative_price_count"], 1)
        self.assertEqual(analysis["expected_hours"], 4)

    def test_run_writes_report_and_charts_without_source_files(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            report_path = root / "reports" / "eda_report.md"
            figures_dir = root / "reports" / "figures"

            run_eda(
                self.data,
                report_path,
                figures_dir,
                expected_index=self.index,
            )

            self.assertTrue(report_path.is_file())
            self.assertIn(
                "Negative price observations: 1",
                report_path.read_text(encoding="utf-8"),
            )
            self.assertEqual(len(list(figures_dir.glob("*.png"))), 5)


if __name__ == "__main__":
    unittest.main()
