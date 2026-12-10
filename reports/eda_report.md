# Renewable Energy Forecasting EDA

## Dataset overview

- Observations: 16,968
- UTC range: 2025-01-01 00:00:00+00:00 through 2026-12-08 23:00:00+00:00
- Expected hourly timestamps: 16,968
- Observed distinct timestamps: 16,968
- Missing expected timestamps: 0
- Timestamps outside expected range: 0

The source Parquet was analyzed without modification. All time-based groupings use UTC.

## Data types

| Column | Data type |
| --- | --- |
| time | datetime64[us, UTC] |
| solar_mw | float64 |
| wind_onshore_mw | float64 |
| wind_offshore_mw | float64 |
| total_wind_mw | float64 |
| total_renewable_mw | float64 |
| load_mw | float64 |
| price_eur_mwh | float64 |
| temperature_c | float64 |
| wind_speed_10m_ms | float64 |
| cloud_cover_pct | float64 |
| shortwave_radiation_wm2 | float64 |
| precipitation_mm | float64 |

## Descriptive statistics

| Feature | count | mean | std | min | 1% | 25% | 50% | 75% | 99% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| solar_mw | 16968.000 | 9285.055 | 13721.038 | 0.000 | 0.000 | 11.420 | 411.735 | 15438.880 | 48777.688 | 57671.500 |
| wind_onshore_mw | 16968.000 | 12263.447 | 9258.808 | 92.190 | 725.102 | 4919.255 | 10083.870 | 17509.315 | 39722.588 | 47590.030 |
| wind_offshore_mw | 16968.000 | 3137.198 | 2205.495 | 0.000 | 52.641 | 1145.773 | 2779.575 | 4993.360 | 7862.155 | 9021.730 |
| total_wind_mw | 16968.000 | 15400.645 | 10769.732 | 204.380 | 1121.453 | 6469.625 | 13107.375 | 22295.125 | 45254.819 | 53446.890 |
| total_renewable_mw | 16968.000 | 24685.700 | 14989.732 | 545.750 | 2044.096 | 12154.310 | 22593.645 | 35569.965 | 58934.992 | 68497.030 |
| load_mw | 16968.000 | 53415.653 | 9216.035 | 33233.270 | 35833.342 | 45862.100 | 53466.675 | 59673.225 | 73837.078 | 78241.200 |
| price_eur_mwh | 16944.000 | 108.850 | 74.253 | -499.000 | -18.611 | 77.305 | 102.995 | 138.025 | 333.503 | 936.870 |
| temperature_c | 16968.000 | 10.835 | 8.536 | -13.300 | -7.400 | 4.200 | 11.000 | 17.300 | 30.000 | 39.800 |
| wind_speed_10m_ms | 16968.000 | 2.934 | 1.359 | 0.000 | 0.350 | 1.950 | 2.800 | 3.760 | 6.580 | 9.210 |
| cloud_cover_pct | 16968.000 | 60.082 | 41.826 | 0.000 | 0.000 | 12.000 | 80.000 | 100.000 | 100.000 | 100.000 |
| shortwave_radiation_wm2 | 16968.000 | 143.638 | 214.361 | 0.000 | 0.000 | 0.000 | 8.000 | 231.000 | 786.000 | 876.000 |
| precipitation_mm | 16968.000 | 0.064 | 0.323 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.400 | 10.700 |

## Missing values

| Column | Missing values |
| --- | --- |
| time | 0.000 |
| solar_mw | 0.000 |
| wind_onshore_mw | 0.000 |
| wind_offshore_mw | 0.000 |
| total_wind_mw | 0.000 |
| total_renewable_mw | 0.000 |
| load_mw | 0.000 |
| price_eur_mwh | 24.000 |
| temperature_c | 0.000 |
| wind_speed_10m_ms | 0.000 |
| cloud_cover_pct | 0.000 |
| shortwave_radiation_wm2 | 0.000 |
| precipitation_mm | 0.000 |

## Duplicate timestamps and gaps

- Duplicate timestamps: 0 (input validation stops if duplicates are found).
- Missing expected UTC hours: 0.
- Unexpected/out-of-range timestamps: 0.

## Generation patterns

Generation values are power in MW. Daily values below are daily mean power; they are not summed energy.

### Mean generation by UTC hour

| UTC hour | solar_mw | wind_onshore_mw | wind_offshore_mw | total_wind_mw | total_renewable_mw |
| --- | --- | --- | --- | --- | --- |
| 0 | 11.195 | 13109.222 | 3304.443 | 16413.665 | 16424.860 |
| 1 | 11.183 | 12908.592 | 3280.506 | 16189.098 | 16200.281 |
| 2 | 12.440 | 12761.027 | 3264.776 | 16025.803 | 16038.243 |
| 3 | 107.537 | 12750.747 | 3256.533 | 16007.279 | 16114.816 |
| 4 | 930.696 | 12839.755 | 3244.842 | 16084.597 | 17015.293 |
| 5 | 3525.760 | 12606.793 | 3208.212 | 15815.005 | 19340.765 |
| 6 | 8557.263 | 11885.625 | 3148.504 | 15034.129 | 23591.392 |
| 7 | 15067.774 | 11263.639 | 3074.287 | 14337.926 | 29405.700 |
| 8 | 21367.599 | 10811.090 | 2957.370 | 13768.460 | 35136.059 |
| 9 | 25989.198 | 10608.732 | 2838.888 | 13447.620 | 39436.819 |
| 10 | 28455.737 | 10559.631 | 2777.347 | 13336.978 | 41792.715 |
| 11 | 28721.412 | 10568.963 | 2732.468 | 13301.431 | 42022.843 |
| 12 | 27066.793 | 10739.541 | 2740.841 | 13480.383 | 40547.176 |
| 13 | 23554.575 | 11112.590 | 2819.039 | 13931.629 | 37486.204 |
| 14 | 18292.984 | 11643.758 | 2935.099 | 14578.857 | 32871.841 |
| 15 | 12072.828 | 12283.481 | 3140.046 | 15423.526 | 27496.354 |
| 16 | 6197.994 | 12640.021 | 3247.800 | 15887.821 | 22085.815 |
| 17 | 2246.821 | 12773.293 | 3301.783 | 16075.076 | 18321.897 |
| 18 | 520.984 | 13011.862 | 3317.036 | 16328.897 | 16849.881 |
| 19 | 64.736 | 13444.409 | 3337.430 | 16781.838 | 16846.575 |
| 20 | 24.470 | 13603.539 | 3359.955 | 16963.494 | 16987.964 |
| 21 | 15.577 | 13568.538 | 3338.281 | 16906.819 | 16922.395 |
| 22 | 13.837 | 13504.953 | 3340.382 | 16845.334 | 16859.172 |
| 23 | 11.936 | 13322.926 | 3326.885 | 16649.811 | 16661.747 |

### Daily, monthly, and seasonal patterns

- Daily mean total renewable generation averaged 24685.700 MW.
- Highest daily mean: 50948.512 MW on 2026-10-24 00:00:00+00:00.
- Lowest daily mean: 3164.685 MW on 2026-12-05 00:00:00+00:00.

Monthly mean generation by year-month:

| UTC month | solar_mw | wind_onshore_mw | wind_offshore_mw | total_wind_mw | total_renewable_mw |
| --- | --- | --- | --- | --- | --- |
| 2025-01 | 2187.451 | 17708.378 | 3411.590 | 21119.968 | 23307.419 |
| 2025-02 | 4492.039 | 10751.709 | 3362.735 | 14114.444 | 18606.482 |
| 2025-03 | 9282.678 | 8736.778 | 2540.574 | 11277.352 | 20560.030 |
| 2025-04 | 12431.983 | 8109.806 | 1499.967 | 9609.773 | 22041.757 |
| 2025-05 | 13732.729 | 10574.483 | 2503.510 | 13077.993 | 26810.722 |
| 2025-06 | 14633.601 | 12056.820 | 2571.958 | 14628.778 | 29262.379 |
| 2025-07 | 12172.428 | 8283.083 | 2095.123 | 10378.207 | 22550.634 |
| 2025-08 | 13000.363 | 7349.046 | 2291.875 | 9640.922 | 22641.285 |
| 2025-09 | 8938.750 | 13488.786 | 3341.528 | 16830.314 | 25769.064 |
| 2025-10 | 4895.981 | 18411.770 | 3902.381 | 22314.151 | 27210.132 |
| 2025-11 | 3070.694 | 13820.170 | 3773.318 | 17593.488 | 20664.181 |
| 2025-12 | 2028.325 | 16786.694 | 4600.372 | 21387.066 | 23415.391 |
| 2026-01 | 2200.045 | 17495.897 | 5009.777 | 22505.675 | 24705.720 |
| 2026-02 | 3773.613 | 16600.116 | 5491.141 | 22091.258 | 25864.871 |
| 2026-03 | 9814.128 | 12229.572 | 3110.363 | 15339.935 | 25154.063 |
| 2026-04 | 13953.373 | 10947.899 | 2560.576 | 13508.475 | 27461.848 |
| 2026-05 | 15522.906 | 7358.421 | 2053.494 | 9411.915 | 24934.821 |
| 2026-06 | 16160.920 | 8837.471 | 2088.834 | 10926.305 | 27087.225 |
| 2026-07 | 16151.011 | 10907.983 | 2681.010 | 13588.993 | 29740.004 |
| 2026-08 | 14329.361 | 10213.493 | 2483.007 | 12696.500 | 27025.861 |
| 2026-09 | 11899.141 | 12998.318 | 2970.801 | 15969.120 | 27868.261 |
| 2026-10 | 6877.708 | 15472.838 | 3957.247 | 19430.085 | 26307.793 |
| 2026-11 | 3314.047 | 14319.175 | 4178.340 | 18497.515 | 21811.562 |
| 2026-12 | 1621.508 | 7458.859 | 2585.104 | 10043.962 | 11665.470 |

Mean generation by meteorological season:

| Season | solar_mw | wind_onshore_mw | wind_offshore_mw | total_wind_mw | total_renewable_mw |
| --- | --- | --- | --- | --- | --- |
| Winter | 2823.572 | 15523.835 | 4281.932 | 19805.766 | 22629.338 |
| Spring | 12448.296 | 9660.913 | 2381.861 | 12042.774 | 24491.070 |
| Summer | 14397.194 | 9598.861 | 2369.050 | 11967.912 | 26365.106 |
| Autumn | 6492.655 | 14775.914 | 3689.934 | 18465.848 | 24958.504 |

Mean generation by weekday:

| Weekday | solar_mw | wind_onshore_mw | wind_offshore_mw | total_wind_mw | total_renewable_mw |
| --- | --- | --- | --- | --- | --- |
| Monday | 9114.429 | 12349.416 | 3120.959 | 15470.375 | 24584.804 |
| Tuesday | 9424.515 | 11798.259 | 3138.412 | 14936.671 | 24361.186 |
| Wednesday | 9325.892 | 12461.552 | 3134.161 | 15595.714 | 24921.606 |
| Thursday | 9330.157 | 12874.630 | 3350.533 | 16225.162 | 25555.319 |
| Friday | 9479.399 | 12207.301 | 3127.807 | 15335.108 | 24814.506 |
| Saturday | 9454.818 | 11930.314 | 3058.958 | 14989.273 | 24444.091 |
| Sunday | 8866.177 | 12222.656 | 3029.556 | 15252.212 | 24118.390 |

Figures: `figures/generation_hourly_profiles.png` and `figures/generation_daily_monthly_seasonal.png`.

## Electricity price distribution

- Negative price observations: 1,035.
- Minimum / median / maximum: -499.000 / 102.995 / 936.870 EUR/MWh.
- 5th / 95th percentiles: -0.050 / 231.922 EUR/MWh.

Negative prices are retained as valid observations; no clipping or imputation was applied.

![Electricity price distribution](figures/electricity_price_distribution.png)

## Weather and renewable generation

Pairwise Pearson correlations use complete pairs only; they describe association, not causation.

| Generation | Weather feature | Paired observations | Pearson r |
| --- | --- | --- | --- |
| solar_mw | shortwave_radiation_wm2 | 16968.000 | 0.916 |
| solar_mw | cloud_cover_pct | 16968.000 | -0.092 |
| wind_onshore_mw | wind_speed_10m_ms | 16968.000 | 0.653 |
| wind_offshore_mw | wind_speed_10m_ms | 16968.000 | 0.345 |
| total_renewable_mw | temperature_c | 16968.000 | 0.245 |
| total_renewable_mw | precipitation_mm | 16968.000 | 0.088 |

![Weather relationships](figures/weather_generation_relationships.png)

![Feature correlation heatmap](figures/feature_correlation_heatmap.png)

## Outlier review

Potential outliers are flagged with the 1.5×IQR rule. These are review indicators only; no observations were removed or changed. Negative electricity prices are valid and were not treated as invalid.

| Feature | q1 | q3 | lower_bound | upper_bound | outlier_count | outlier_pct |
| --- | --- | --- | --- | --- | --- | --- |
| solar_mw | 11.420 | 15438.880 | -23129.770 | 38580.070 | 1002.000 | 5.905 |
| wind_onshore_mw | 4919.255 | 17509.315 | -13965.835 | 36394.405 | 386.000 | 2.275 |
| wind_offshore_mw | 1145.773 | 4993.360 | -4625.609 | 10764.741 | 0.000 | 0.000 |
| total_wind_mw | 6469.625 | 22295.125 | -17268.625 | 46033.375 | 125.000 | 0.737 |
| total_renewable_mw | 12154.310 | 35569.965 | -22969.172 | 70693.447 | 0.000 | 0.000 |
| load_mw | 45862.100 | 59673.225 | 25145.412 | 80389.913 | 0.000 | 0.000 |
| price_eur_mwh | 77.305 | 138.025 | -13.775 | 229.105 | 1099.000 | 6.486 |
| temperature_c | 4.200 | 17.300 | -15.450 | 36.950 | 22.000 | 0.130 |
| wind_speed_10m_ms | 1.950 | 3.760 | -0.765 | 6.475 | 199.000 | 1.173 |
| cloud_cover_pct | 12.000 | 100.000 | -120.000 | 232.000 | 0.000 | 0.000 |
| shortwave_radiation_wm2 | 0.000 | 231.000 | -346.500 | 577.500 | 1173.000 | 6.913 |
| precipitation_mm | 0.000 | 0.000 | 0.000 | 0.000 | 2363.000 | 13.926 |

## Forecasting considerations

- Encode hour-of-day, day-of-week, and annual seasonality using calendar-aware or cyclical features; compare against the hourly and seasonal profiles above.
- Keep negative prices in the target and use evaluation metrics that remain meaningful for negative values.
- Preserve the price missingness mask; do not interpolate historical prices without a separately justified data policy.
- Use weather forecasts available at each prediction time, or appropriately lagged observations. Same-hour observed weather must not be used as if it were known ahead of the forecast.
- Correlations and IQR flags are exploratory evidence, not causal claims or a reason to discard data automatically.

No machine-learning model was trained.
