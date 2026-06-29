from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.data.io import write_table


def generate_synthetic_ohlcv(
    start: str = "2024-01-01",
    periods: int = 12000,
    start_price: float = 42000.0,
    annual_volatility: float = 0.65,
    drift: float = 0.04,
    seed: int = 42,
    freq: str = "5min",
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start=start, periods=periods, freq=freq, tz="UTC")
    dt_year = pd.Timedelta(freq).total_seconds() / (365 * 24 * 3600)
    regime = rng.choice([0.7, 1.0, 1.6], size=periods, p=[0.45, 0.4, 0.15])
    shocks = rng.normal((drift - 0.5 * annual_volatility**2) * dt_year, annual_volatility * np.sqrt(dt_year) * regime)
    jumps = rng.binomial(1, 0.002, size=periods) * rng.normal(0, 0.018, size=periods)
    close = start_price * np.exp(np.cumsum(shocks + jumps))
    open_ = np.r_[start_price, close[:-1]]
    intrabar = np.abs(rng.normal(0, annual_volatility * np.sqrt(dt_year) * 0.8, size=periods))
    high = np.maximum(open_, close) * (1 + intrabar)
    low = np.minimum(open_, close) * np.maximum(0.2, 1 - intrabar)
    base_volume = rng.lognormal(mean=6.0, sigma=0.45, size=periods)
    volume = base_volume * (1 + 35 * np.abs(np.diff(np.r_[open_[0], close]) / open_))
    return pd.DataFrame(
        {
            "timestamp": idx,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="BTC")
    parser.add_argument("--output", default="data/synthetic/btc_5m.parquet")
    parser.add_argument("--periods", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    df = generate_synthetic_ohlcv(periods=args.periods, seed=args.seed)
    write_table(df, args.output)
    print(f"Wrote {len(df):,} synthetic {args.symbol} bars to {args.output}")


if __name__ == "__main__":
    main()
