from __future__ import annotations

import numpy as np
import pandas as pd


def estimate_recent_volatility(bars: pd.DataFrame, asof: pd.Timestamp, window_bars: int) -> float:
    df = bars.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    hist = df[df["timestamp"] <= asof].tail(window_bars + 1)
    returns = np.log(hist["close"]).diff().dropna()
    if len(returns) < 5:
        return 0.60
    annualized = float(returns.std() * np.sqrt(365 * 24 * 12))
    return max(annualized, 0.01)


def gbm_binary_probability(
    spot: float,
    strike: float,
    annual_volatility: float,
    minutes_to_expiry: float,
    n_paths: int = 10000,
    rng: np.random.Generator | None = None,
) -> float:
    rng = rng or np.random.default_rng()
    t_years = max(minutes_to_expiry, 1.0) / (365 * 24 * 60)
    z = rng.standard_normal(n_paths)
    terminal = spot * np.exp((-0.5 * annual_volatility**2) * t_years + annual_volatility * np.sqrt(t_years) * z)
    return float(np.mean(terminal > strike))


def price_contracts(
    bars: pd.DataFrame,
    contracts: pd.DataFrame,
    n_paths: int = 10000,
    volatility_window_bars: int = 288,
    seed: int = 123,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = contracts.copy()
    out["start_time"] = pd.to_datetime(out["start_time"], utc=True)
    out["expiry_time"] = pd.to_datetime(out["expiry_time"], utc=True)
    probs: list[float] = []
    vols: list[float] = []
    for row in out.itertuples(index=False):
        vol = estimate_recent_volatility(bars, row.start_time, volatility_window_bars)
        minutes = (row.expiry_time - row.start_time).total_seconds() / 60
        probs.append(gbm_binary_probability(row.start_price, row.strike, vol, minutes, n_paths, rng))
        vols.append(vol)
    out["mc_probability"] = np.clip(probs, 0.001, 0.999)
    out["mc_fair_value"] = out["mc_probability"]
    out["mc_annual_volatility"] = vols
    return out
