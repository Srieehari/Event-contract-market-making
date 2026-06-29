from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.data.io import read_table, write_table
from src.utils.config import load_config, resolve_path


FEATURE_COLUMNS = [
    "rv_30m",
    "rv_1h",
    "rv_4h",
    "rv_24h",
    "hl_range_vol",
    "abs_return_vol",
    "ret_5m",
    "ret_15m",
    "ret_1h",
    "ret_4h",
    "return_zscore",
    "volume_zscore",
    "volume_trend",
    "range_expansion",
    "candle_body_size",
    "wick_ratio",
    "close_position",
    "strike_distance",
    "strike_distance_vol",
    "moneyness",
    "implied_move_needed",
    "trend_regime",
    "volatility_regime",
    "hour_of_day",
    "day_of_week",
]


def _rolling_zscore(s: pd.Series, window: int) -> pd.Series:
    mean = s.rolling(window).mean()
    std = s.rolling(window).std()
    return (s - mean) / std.replace(0, np.nan)


def build_bar_features(bars: pd.DataFrame, zscore_window: int = 48) -> pd.DataFrame:
    df = bars.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").set_index("timestamp")
    ret = np.log(df["close"]).diff()
    periods_per_year = 365 * 24 * 12
    out = pd.DataFrame(index=df.index)
    for name, window in {"rv_30m": 6, "rv_1h": 12, "rv_4h": 48, "rv_24h": 288}.items():
        out[name] = ret.rolling(window).std() * np.sqrt(periods_per_year)
    out["hl_range_vol"] = np.log(df["high"] / df["low"]).rolling(12).mean() * np.sqrt(periods_per_year / 12)
    out["abs_return_vol"] = ret.abs().rolling(12).mean() * np.sqrt(periods_per_year)
    out["ret_5m"] = df["close"].pct_change(1)
    out["ret_15m"] = df["close"].pct_change(3)
    out["ret_1h"] = df["close"].pct_change(12)
    out["ret_4h"] = df["close"].pct_change(48)
    out["return_zscore"] = _rolling_zscore(ret, zscore_window)
    out["volume_zscore"] = _rolling_zscore(df["volume"], zscore_window)
    out["volume_trend"] = df["volume"].rolling(12).mean() / df["volume"].rolling(48).mean() - 1
    candle_range = (df["high"] - df["low"]).replace(0, np.nan)
    out["range_expansion"] = candle_range / candle_range.rolling(48).mean()
    out["candle_body_size"] = (df["close"] - df["open"]).abs() / df["open"]
    upper_wick = df["high"] - df[["open", "close"]].max(axis=1)
    lower_wick = df[["open", "close"]].min(axis=1) - df["low"]
    out["wick_ratio"] = (upper_wick + lower_wick) / candle_range
    out["close_position"] = (df["close"] - df["low"]) / candle_range
    out["trend_regime"] = np.sign(out["ret_4h"].fillna(0))
    out["volatility_regime"] = pd.qcut(out["rv_24h"].rank(method="first"), 3, labels=False, duplicates="drop")
    out["spot"] = df["close"]
    return out.reset_index()


def build_contract_features(bars: pd.DataFrame, contracts: pd.DataFrame) -> pd.DataFrame:
    bar_features = build_bar_features(bars)
    contracts = contracts.copy()
    contracts["start_time"] = pd.to_datetime(contracts["start_time"], utc=True)
    contracts["expiry_time"] = pd.to_datetime(contracts["expiry_time"], utc=True)
    merged = contracts.merge(bar_features, left_on="start_time", right_on="timestamp", how="left")
    merged["strike_distance"] = (merged["strike"] - merged["start_price"]) / merged["start_price"]
    merged["strike_distance_vol"] = merged["strike_distance"] / (merged["rv_1h"] / np.sqrt(365 * 24)).replace(0, np.nan)
    merged["moneyness"] = merged["start_price"] / merged["strike"]
    merged["time_to_expiry_minutes"] = (merged["expiry_time"] - merged["start_time"]).dt.total_seconds() / 60
    merged["implied_move_needed"] = np.log(merged["strike"] / merged["start_price"])
    merged["hour_of_day"] = merged["start_time"].dt.hour
    merged["day_of_week"] = merged["start_time"].dt.dayofweek
    merged[FEATURE_COLUMNS] = merged[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)
    merged[FEATURE_COLUMNS] = merged[FEATURE_COLUMNS].fillna(merged[FEATURE_COLUMNS].median(numeric_only=True)).fillna(0)
    keep = [
        "contract_id",
        "start_time",
        "expiry_time",
        "start_price",
        "strike",
        "strike_offset",
        "time_to_expiry_minutes",
        "settlement_price",
        "outcome",
    ] + FEATURE_COLUMNS
    return merged[keep]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/btc_hourly.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    features = build_contract_features(read_table(resolve_path(cfg, "processed_ohlcv")), read_table(resolve_path(cfg, "contracts")))
    write_table(features, resolve_path(cfg, "features"))
    print(f"Wrote feature matrix with {features.shape[0]:,} rows and {len(FEATURE_COLUMNS)} features")


if __name__ == "__main__":
    main()
