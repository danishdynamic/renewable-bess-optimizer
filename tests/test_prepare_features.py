import unittest

import pandas as pd

from forecasting.prepare_features import (
    OUTPUT_COLUMNS,
    build_feature_dataset,
    get_missing_value_counts,
)


def make_sources(index):
    generation_rows = []
    for timestamp in index:
        generation_rows.extend(
            [
                (timestamp, "solar", 10.0),
                (timestamp, "wind_onshore", 20.0),
                (timestamp, "wind_offshore", 5.0),
            ]
        )
    generation = pd.DataFrame(
        generation_rows,
        columns=["time", "source", "generation_mw"],
    )

    market_rows = []
    for position, timestamp in enumerate(index):
        market_rows.append((timestamp, "DE", None, 100.0))
        if position != 1:
            price = -12.5 if position == 0 else 50.0
            market_rows.append((timestamp, "DE-LU", price, None))
    market = pd.DataFrame(
        market_rows,
        columns=["time", "bidding_zone", "price_eur_mwh", "load_mw"],
    )

    weather = pd.DataFrame(
        [
            (
                timestamp,
                "Berlin",
                12.0,
                3.0,
                40.0,
                120.0,
                0.2,
            )
            for timestamp in index
        ],
        columns=[
            "time",
            "location",
            "temperature_c",
            "wind_speed_10m_ms",
            "cloud_cover_pct",
            "shortwave_radiation_wm2",
            "precipitation_mm",
        ],
    )
    return generation, market, weather


class PrepareFeatureTests(unittest.TestCase):
    def setUp(self):
        self.index = pd.date_range(
            "2025-01-01 00:00",
            periods=4,
            freq="h",
            tz="UTC",
        )
        self.generation, self.market, self.weather = make_sources(self.index)

    def test_joins_sources_and_aggregates_generation(self):
        features, _ = build_feature_dataset(
            self.generation,
            self.market,
            self.weather,
            self.index,
        )

        self.assertEqual(list(features.columns), list(OUTPUT_COLUMNS))
        self.assertEqual(len(features), len(self.index))
        self.assertEqual(str(features["time"].dt.tz), "UTC")
        self.assertEqual(features.loc[0, "solar_mw"], 10.0)
        self.assertEqual(features.loc[0, "wind_onshore_mw"], 20.0)
        self.assertEqual(features.loc[0, "wind_offshore_mw"], 5.0)
        self.assertEqual(features.loc[0, "total_wind_mw"], 25.0)
        self.assertEqual(features.loc[0, "total_renewable_mw"], 35.0)
        self.assertEqual(features.loc[0, "load_mw"], 100.0)

    def test_preserves_negative_prices_and_leaves_gap_null(self):
        features, gaps = build_feature_dataset(
            self.generation,
            self.market,
            self.weather,
            self.index,
        )

        self.assertEqual(features.loc[0, "price_eur_mwh"], -12.5)
        self.assertTrue(pd.isna(features.loc[1, "price_eur_mwh"]))
        self.assertEqual(len(gaps["electricity_price"]), 1)
        self.assertEqual(gaps["electricity_price"][0], self.index[1])

    def test_reports_missing_values_for_every_output_column(self):
        self.weather.loc[0, "temperature_c"] = None
        features, _ = build_feature_dataset(
            self.generation,
            self.market,
            self.weather,
            self.index,
        )
        missing = get_missing_value_counts(features)

        self.assertEqual(set(missing), set(OUTPUT_COLUMNS))
        self.assertEqual(missing["temperature_c"], 1)
        self.assertEqual(missing["price_eur_mwh"], 1)
        self.assertEqual(missing["time"], 0)

    def test_rejects_duplicate_source_timestamps(self):
        self.generation = pd.concat(
            [self.generation, self.generation.iloc[[0]]],
            ignore_index=True,
        )

        with self.assertRaisesRegex(ValueError, "Duplicate generation"):
            build_feature_dataset(
                self.generation,
                self.market,
                self.weather,
                self.index,
            )

    def test_does_not_assume_missing_generation_is_zero(self):
        missing_offshore = (
            (self.generation["time"] == self.index[1])
            & (self.generation["source"] == "wind_offshore")
        )
        self.generation = self.generation.loc[~missing_offshore]
        features, gaps = build_feature_dataset(
            self.generation,
            self.market,
            self.weather,
            self.index,
        )

        self.assertTrue(pd.isna(features.loc[1, "total_wind_mw"]))
        self.assertTrue(pd.isna(features.loc[1, "total_renewable_mw"]))
        self.assertEqual(len(gaps["wind_offshore"]), 1)


if __name__ == "__main__":
    unittest.main()
