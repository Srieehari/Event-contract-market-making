# BTC Event Contract Market-Making Research

A production-quality Python research project for pricing and backtesting market-making strategies on 1-hour BTC binary event contracts.

Each contract asks:

> Will BTC settle above strike `K` at the end of the hour?

The system cleans 5-minute BTC OHLCV bars, generates hourly binary contracts, builds a 25-feature research matrix, estimates baseline fair values with Monte Carlo simulation, trains an ML probability correction layer, and backtests fixed-spread versus dynamic market-making strategies with inventory limits and PnL attribution.

## Architecture

```text
raw/synthetic OHLCV
  -> data validation + cleaning
  -> hourly binary contract generation
  -> 25-feature matrix
  -> 10,000-path Monte Carlo fair probabilities
  -> ML calibration layer
  -> baseline and dynamic quoting backtests
  -> metrics, attribution, and plots
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data Format

Input CSV or Parquet files should contain:

```text
timestamp, open, high, low, close, volume
```

The default config uses `data/raw/btc_5m.csv` if present. If it is missing, `prepare_data` creates realistic synthetic 5-minute BTC bars in `data/synthetic/`.

## End-to-End Run

```bash
python -m src.data.generate_synthetic_ohlcv --symbol BTC --output data/synthetic/btc_5m.parquet
python -m src.data.prepare_data --config configs/btc_hourly.yaml
python -m src.data.contracts --config configs/btc_hourly.yaml
python -m src.features.build_features --config configs/btc_hourly.yaml
python -m src.pricing.run_monte_carlo --config configs/btc_hourly.yaml
python -m src.models.train_correction_model --config configs/btc_hourly.yaml
python -m src.backtesting.run_backtest --config configs/btc_hourly.yaml
python -m src.analytics.generate_report --config configs/btc_hourly.yaml
```

## Feature Set

The 25-feature pipeline includes realized volatility over 30 minutes, 1 hour, 4 hours, and 24 hours; high-low and absolute-return volatility; 5-minute, 15-minute, 1-hour, and 4-hour momentum; return z-scores; volume z-scores and trend; candle body, wick, range expansion, and close-position features; strike distance, normalized strike distance, moneyness, implied move needed, trend regime, volatility regime, hour of day, and day of week. Time to expiry is retained as contract metadata and used by the correction model.

## Modeling

The baseline pricing engine simulates terminal BTC prices with geometric Brownian motion using rolling realized volatility. The ML correction layer uses Monte Carlo probability plus engineered features and contract metadata to learn a calibrated settlement probability. LightGBM is used when available; otherwise the project falls back to scikit-learn gradient boosting.

Evaluation is time-ordered, not random. The model report calculates Brier score, log loss, expected calibration error, and actual calibration improvement versus Monte Carlo. No improvement claim is hardcoded.

## Backtesting Assumptions

Two strategies are compared:

| Strategy | Fair value | Quoting |
| --- | --- | --- |
| `baseline_mc` | Monte Carlo probability | Fixed spread, fixed size, inventory limits |
| `ml_dynamic` | ML-corrected probability | Dynamic spreads, inventory skew, confidence sizing, volatility and adverse-selection guards |

The backtester simulates bid/ask fills, settlement PnL, fees, slippage, inventory after each contract, and quote suppression when risk controls are triggered.

## PnL Attribution

Reports separate total PnL into spread capture, inventory mark-to-market, settlement PnL, fees, slippage, and adverse-selection losses. Summary metrics include total PnL, mean PnL per contract, Sharpe ratio, max drawdown, win rate, fill rate, inventory utilization, best/worst contract, Brier score, log loss, calibration improvement, and average quoted spread.

## Outputs

Metrics are saved to `reports/backtests/metrics.csv`.

Figures are saved to `reports/figures/`:

- Equity curves
- Drawdown curves
- Monte Carlo vs ML calibration curve
- Brier score comparison
- PnL attribution chart
- Distribution of contract PnL
- Fair-value bucket outcomes

## Example Results Table

Actual values depend on the input data and config:

| strategy | total_pnl | win_rate | fill_rate | average_quoted_spread | calibration_improvement_pct |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline_mc | generated | generated | generated | generated | generated |
| ml_dynamic | generated | generated | generated | generated | generated |

## Tests

```bash
pytest
```

Coverage focuses on OHLCV cleaning, contract generation, feature calculation, Monte Carlo probability bounds, Brier/log-loss metrics, quote generation, inventory/PnL behavior, and backtest output schema.

## Limitations and Future Work

The synthetic fill model is intentionally configurable and transparent, but it is not a replacement for exchange order-book replay. Future extensions could add Kraken ingestion, order-book imbalance features, bootstrap Monte Carlo paths, transaction-cost calibration from real fills, online model updating, and live quote monitoring.
