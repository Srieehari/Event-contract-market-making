from __future__ import annotations

import numpy as np
import pandas as pd

from src.analytics.metrics import brier_score, probability_log_loss
from src.backtesting.engine import run_backtest
from src.backtesting.quoting import generate_quote
from src.data.contracts import generate_hourly_contracts
from src.data.generate_synthetic_ohlcv import generate_synthetic_ohlcv
from src.data.io import clean_ohlcv
from src.features.build_features import FEATURE_COLUMNS, build_contract_features
from src.simulation.monte_carlo import gbm_binary_probability, price_contracts


def cfg() -> dict:
    return {
        "quoting": {
            "baseline_spread": 0.06,
            "min_spread": 0.03,
            "max_spread": 0.22,
            "order_size": 5,
            "quote_min": 0.01,
            "quote_max": 0.99,
            "min_edge": 0.01,
            "inventory_skew": 0.001,
            "uncertainty_cutoff": 0.99,
            "adverse_move_threshold": 0.99,
        },
        "risk": {"max_long_contracts": 50, "max_short_contracts": 50, "max_loss_per_day": 1000, "extreme_volatility": 9},
        "fills": {"mode": "neutral", "neutral_probability": 0.5, "slippage": 0.001},
        "fees": {"fee_per_contract": 0.001},
    }


def sample_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    bars = clean_ohlcv(generate_synthetic_ohlcv(periods=500, seed=1))
    contracts = generate_hourly_contracts(bars, [0.0, 0.0025], min_history_bars=60)
    return bars, contracts


def test_ohlcv_loading_and_cleaning() -> None:
    bars = generate_synthetic_ohlcv(periods=20)
    dirty = pd.concat([bars, bars.iloc[[0]]])
    cleaned = clean_ohlcv(dirty)
    assert list(cleaned.columns) == ["timestamp", "open", "high", "low", "close", "volume"]
    assert cleaned["timestamp"].is_monotonic_increasing
    assert cleaned["timestamp"].is_unique


def test_contract_generation() -> None:
    bars, contracts = sample_data()
    assert not contracts.empty
    assert {"contract_id", "strike", "outcome"}.issubset(contracts.columns)
    assert contracts["outcome"].isin([0, 1]).all()


def test_feature_calculation() -> None:
    bars, contracts = sample_data()
    features = build_contract_features(bars, contracts)
    assert set(FEATURE_COLUMNS).issubset(features.columns)
    assert np.isfinite(features[FEATURE_COLUMNS].to_numpy()).all()


def test_monte_carlo_probability_bounds() -> None:
    p = gbm_binary_probability(100, 101, 0.5, 60, n_paths=500, rng=np.random.default_rng(1))
    assert 0 <= p <= 1


def test_metric_calculations() -> None:
    y = np.array([0, 1, 1, 0])
    p = np.array([0.1, 0.8, 0.7, 0.2])
    assert brier_score(y, p) < 0.1
    assert probability_log_loss(y, p) > 0


def test_quote_generation() -> None:
    row = type("Row", (), {"rv_1h": 0.5, "ret_15m": 0.0, "strike_offset": 0.01})()
    quote = generate_quote(0.55, row, cfg(), inventory=0, improved=True)
    assert quote.quoted
    assert 0.01 <= quote.bid < quote.ask <= 0.99


def test_inventory_pnl_and_backtest_schema() -> None:
    bars, contracts = sample_data()
    features = build_contract_features(bars, contracts)
    priced = price_contracts(bars, features, n_paths=500, volatility_window_bars=60)
    priced["ml_probability"] = priced["mc_probability"]
    trades = run_backtest(priced, cfg())
    required = {"contract_id", "strategy", "quoted", "total_pnl", "inventory_after", "spread_capture"}
    assert required.issubset(trades.columns)
    quoted = trades[trades["quoted"].fillna(False)]
    assert quoted["inventory_after"].notna().all()
