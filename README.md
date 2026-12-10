# Renewable Energy Forecasting & BESS Optimization Platform

## Overview

An end to end energy intelligence platform combining data engineering, machine learning, mathematical optimization and financial modelling to forecast renewable energy generation and optimize Battery Energy Storage System (BESS) operations.

The platform integrates German electricity market data, renewable generation data and weather forecasts to develop an intelligent battery dispatch strategy.

## Key Features

- **Data Engineering:** Energy and weather ingestion using Python, Apache Kafka and PySpark.
- **Time-Series Database:** Historical energy observations stored in PostgreSQL and TimescaleDB.
- **Machine Learning:** Solar generation, wind generation and electricity price forecasting.
- **Deterministic Optimization:** Battery charging and discharging optimization using Pyomo.
- **Stochastic Optimization:** Scenario based optimization under renewable generation and electricity price uncertainty.
- **Rolling Optimization:** 15 minute rolling horizon battery dispatch.
- **Financial Modelling:** BESS revenue analysis, NPV, IRR and discounted cash flow calculations using QuantLib.
- **Interactive Dashboard:** React.js and FastAPI application for forecasting and optimization results.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Streaming | Apache Kafka |
| Data Processing | Apache Spark |
| Database | PostgreSQL, TimescaleDB |
| Machine Learning | Scikit-learn, XGBoost |
| Optimization | Pyomo, HiGHS |
| Financial Modelling | QuantLib |
| Backend | FastAPI |
| Frontend | React.js |
| Deployment | Docker, Docker Compose |

## System Workflow

1. Ingest historical German energy market and weather data.
2. Process and store time series observations.
3. Train machine learning models for renewable generation and electricity price forecasting.
4. Generate forecasts for the optimization engine.
5. Optimize BESS charging and discharging schedules.
6. Evaluate uncertainty using stochastic scenarios.
7. Implement 15 minute rolling horizon optimization.
8. Calculate financial performance and display results in an interactive dashboard.

## Historical Weather Ingestion

With the project's virtual environment active and database settings configured in `.env`, run:

```powershell
.\.venv\Scripts\python.exe ingestion\load_open_meteo_weather.py
```

The script fetches hourly Berlin data from the Open-Meteo Archive API in UTC, saves the raw response under `data/raw/weather/` and a validated Parquet file under `data/processed/`, then safely upserts into the existing `weather_observations` hypertable.

## Hourly Feature Preparation

With the project's virtual environment active and database settings configured in `.env`, prepare the unified hourly dataset with:

```powershell
.\.venv\Scripts\python.exe forecasting\prepare_features.py
```

The script reads the generation, market, and Berlin weather tables in read-only mode, reports source gaps and per-column missing values, and writes `data/processed/energy_features_hourly.parquet`. Missing prices remain null; values are not interpolated.

## Renewable Forecasting EDA

With the project's virtual environment active, run the reproducible analysis with:

```powershell
.\.venv\Scripts\python.exe forecasting\eda.py
```

The script reads `data/processed/energy_features_hourly.parquet` without modifying it, then writes the findings to `reports/eda_report.md` and PNG charts to `reports/figures/`. Negative electricity prices are retained, and no models are trained.

## Renewable Generation Forecasting Baselines

Install the pinned dependencies from `requirements.txt`, then run:

```powershell
.\.venv\Scripts\python.exe forecasting\forecast.py
```

The one-hour-ahead pipeline evaluates persistence, a 24-hour seasonal-naive
forecast, and separate Random Forest regressors for solar, total wind, and
total renewable generation. It uses chronological 70%/15%/15% train,
validation, and test splits. Model features contain target-time calendar
fields and weather, load, and generation observations available at the forecast
origin or earlier; validation and test are rolling one-step forecasts, so
observations from previous hours are available to later forecast origins, but
future weather and generation are never used. Electricity price is excluded
from model inputs, so missing prices are neither imputed nor used to discard
observations.

Predictions, validation/test metrics, the written report, and forecast plots
are saved under `reports/forecasting/`. Fitted Random Forest artifacts are
saved under `models/`. The source Parquet and database tables are read-only.

## Day 6 Hourly Quantile Forecasting

Run:

```powershell
.\.venv\Scripts\python.exe forecasting\forecast_uncertainty.py
```

This adds separate HistGradientBoostingRegressor P10/P50/P90 forecasts for
solar, total wind, and total renewable hourly generation. The models use only
the existing chronological training partition and leave the validation partition
for evaluation and the held-out test partition for final evaluation only.

Raw quantile predictions are preserved before sorted-quantile crossing
correction and nonnegative clipping. Results and plots are saved under
`reports/forecasting_uncertainty/`, and hourly model artifacts are saved under
`models/uncertainty/hourly/`. These are distinct from future 15-minute
production forecasting models and do not alter Day 5 artifacts.

## Day 7 Hourly Calibration and ONNX Foundations

Run split-conformal calibration:

```powershell
.\.venv\Scripts\python.exe forecasting\calibrate_uncertainty.py
```

The calibration implementation uses sorted, nonnegative P10/P90 intervals and
the split-conformal score
`s_i = max(P10_i - actual_i, actual_i - P90_i, 0)`. Its 80% finite-sample
rank is `ceil((n + 1) * 0.80)`, with `n` and all calibration parameters derived
from the chronological validation partition only. The held-out test partition
is final evaluation. Time-series exchangeability and exact 80% coverage are not
guaranteed. Calibration outputs are separate under
`reports/forecasting_calibration/`.

Export and inspect ONNX compatibility:

```powershell
.\.venv\Scripts\python.exe forecasting\export_onnx.py
```

ONNX candidates and verification results are stored under `models/onnx/`.
Joblib artifacts remain the reference implementations. An exported file is only
documented as verified after numerical comparison against its original estimator.
Random Forest conversion is prioritized; HistGradientBoosting conversion is
evaluated independently and is not force-converted.

Reusable ONNX inference is implemented in `forecasting/inference.py`. It
validates ordered feature names, dtype, shape, timestamps, and hourly metadata.
Current artifacts explicitly declare 60-minute resolution and a 60-minute
horizon. They are hourly models and are not 15-minute production models.
Day 5 Random Forest ONNX artifacts are verified and loadable. All nine Day 6
HistGradientBoosting ONNX artifacts are marked unverified and are rejected
from normal inference. Diagnostic testing requires explicit opt-in and uses a
separate diagnostic method, not the normal prediction method.

Model binaries (`.joblib`, `.onnx`, and equivalent checkpoint formats) are
generated artifacts and are excluded from normal Git tracking. Their tracked
JSON metadata, verification records, and documentation remain in the
repository. Regenerate or obtain binaries separately; see [models/README.md](models/README.md).

## Battery Configuration

Initial simulated battery parameters:

- Energy capacity: 10 MWh
- Maximum charging power: 5 MW
- Maximum discharging power: 5 MW
- Charging efficiency: 95%
- Discharging efficiency: 95%
- Minimum state of charge: 10%
- Maximum state of charge: 90%

All parameters will be configurable.

## Project Roadmap

**Week 1:** Data engineering, energy data ingestion, streaming infrastructure, database development and initial forecasting.

**Week 2:** Machine learning, BESS optimization, stochastic scenarios, rolling dispatch, financial modelling and dashboard integration.

## Data Source & Attribution

This project uses electricity market data provided by **[Bundesnetzagentur | SMARD.de](https://smard.de)**, licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org).

* **Data Provider:** Bundesnetzagentur | SMARD.de
* **License:** [CC BY 4.0](https://creativecommons.org)
* **Modifications:** *(Optional: e.g., "Raw time-series data was cleaned, aggregated to hourly intervals, and converted to Parquet format.")*


## Project Status

🚧 In Development

## Disclaimer

This project is intended for research, educational and simulation purposes. Battery dispatch and financial results are based on model assumptions and do not represent live trading or guaranteed investment returns.