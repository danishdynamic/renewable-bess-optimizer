import unittest

import pandas as pd

from ingestion.load_open_meteo_weather import (
    EXPECTED_TIMESTAMPS,
    normalize_response,
)


def make_payload():
    count = len(EXPECTED_TIMESTAMPS)
    return {
        "utc_offset_seconds": 0,
        "hourly_units": {
            "temperature_2m": "°C",
            "wind_speed_10m": "m/s",
            "cloud_cover": "%",
            "shortwave_radiation": "W/m²",
            "precipitation": "mm",
        },
        "hourly": {
            "time": [
                timestamp.strftime("%Y-%m-%dT%H:%M")
                for timestamp in EXPECTED_TIMESTAMPS
            ],
            "temperature_2m": [12.5] * count,
            "wind_speed_10m": [3.2] * count,
            "cloud_cover": [40] * count,
            "shortwave_radiation": [125.0] * count,
            "precipitation": [0.4] * count,
        },
    }


class NormalizeResponseTests(unittest.TestCase):
    def test_maps_fields_and_preserves_utc(self):
        frame = normalize_response(make_payload())
        first = frame.iloc[0]

        self.assertEqual(len(frame), len(EXPECTED_TIMESTAMPS))
        self.assertEqual(first["time"], EXPECTED_TIMESTAMPS[0])
        self.assertEqual(first["location"], "Berlin")
        self.assertEqual(first["latitude"], 52.52)
        self.assertEqual(first["longitude"], 13.405)
        self.assertEqual(first["temperature_c"], 12.5)
        self.assertEqual(first["wind_speed_10m_ms"], 3.2)
        self.assertEqual(first["cloud_cover_pct"], 40)
        self.assertEqual(first["shortwave_radiation_wm2"], 125.0)
        self.assertEqual(first["precipitation_mm"], 0.4)

    def test_rejects_wrong_units(self):
        payload = make_payload()
        payload["hourly_units"]["wind_speed_10m"] = "km/h"

        with self.assertRaisesRegex(ValueError, "Unexpected unit"):
            normalize_response(payload)

    def test_rejects_incomplete_coverage(self):
        payload = make_payload()
        payload["hourly"]["time"][0] = "2025-01-01T01:00"

        with self.assertRaisesRegex(ValueError, "timestamps"):
            normalize_response(payload)

    def test_rejects_missing_variables(self):
        payload = make_payload()
        del payload["hourly"]["precipitation"]

        with self.assertRaisesRegex(ValueError, "missing hourly fields"):
            normalize_response(payload)

    def test_allows_null_measurements(self):
        payload = make_payload()
        payload["hourly"]["temperature_2m"][0] = None
        frame = normalize_response(payload)

        self.assertTrue(pd.isna(frame.iloc[0]["temperature_c"]))


if __name__ == "__main__":
    unittest.main()
