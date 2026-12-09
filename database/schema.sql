
-- Enable TimescaleDB
CREATE EXTENSION IF NOT EXISTS timescaledb;

-- 1. Renewable energy generation
CREATE TABLE IF NOT EXISTS energy_generation (
    time TIMESTAMPTZ NOT NULL,
    region TEXT NOT NULL,
    source TEXT NOT NULL,
    generation_mw DOUBLE PRECISION,
    data_source TEXT,
    PRIMARY KEY (time, region, source)
);

-- 2. Electricity market and demand
CREATE TABLE IF NOT EXISTS energy_market (
    time TIMESTAMPTZ NOT NULL,
    bidding_zone TEXT NOT NULL,
    price_eur_mwh DOUBLE PRECISION,
    load_mw DOUBLE PRECISION,
    data_source TEXT,
    PRIMARY KEY (time, bidding_zone)
);

-- 3. Weather observations
CREATE TABLE IF NOT EXISTS weather_observations (
    time TIMESTAMPTZ NOT NULL,
    location TEXT NOT NULL,
    latitude DOUBLE PRECISION,
    longitude DOUBLE PRECISION,
    temperature_c DOUBLE PRECISION,
    wind_speed_10m_ms DOUBLE PRECISION,
    cloud_cover_pct DOUBLE PRECISION,
    shortwave_radiation_wm2 DOUBLE PRECISION,
    precipitation_mm DOUBLE PRECISION,
    data_source TEXT,
    PRIMARY KEY (time, location)
);

-- 4. Battery telemetry
CREATE TABLE IF NOT EXISTS bess_telemetry (
    time TIMESTAMPTZ NOT NULL,
    asset_id TEXT NOT NULL,
    soc_mwh DOUBLE PRECISION,
    soc_pct DOUBLE PRECISION,
    charge_power_mw DOUBLE PRECISION,
    discharge_power_mw DOUBLE PRECISION,
    PRIMARY KEY (time, asset_id)
);

-- 5. Optimization dispatch results
CREATE TABLE IF NOT EXISTS bess_dispatch (
    time TIMESTAMPTZ NOT NULL,
    asset_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    forecast_price_eur_mwh DOUBLE PRECISION,
    charge_power_mw DOUBLE PRECISION,
    discharge_power_mw DOUBLE PRECISION,
    soc_mwh DOUBLE PRECISION,
    expected_revenue_eur DOUBLE PRECISION,
    PRIMARY KEY (time, asset_id, run_id)
);

-- Convert tables into TimescaleDB hypertables
SELECT create_hypertable(
    'energy_generation', 'time', if_not_exists => TRUE
);

SELECT create_hypertable(
    'energy_market', 'time', if_not_exists => TRUE
);

SELECT create_hypertable(
    'weather_observations', 'time', if_not_exists => TRUE
);

SELECT create_hypertable(
    'bess_telemetry', 'time', if_not_exists => TRUE
);

SELECT create_hypertable(
    'bess_dispatch', 'time', if_not_exists => TRUE
);

-- Useful indexes
CREATE INDEX IF NOT EXISTS idx_generation_source
ON energy_generation (source, time DESC);

CREATE INDEX IF NOT EXISTS idx_market_time
ON energy_market (time DESC);

CREATE INDEX IF NOT EXISTS idx_weather_location
ON weather_observations (location, time DESC);

CREATE INDEX IF NOT EXISTS idx_dispatch_asset
ON bess_dispatch (asset_id, time DESC);
