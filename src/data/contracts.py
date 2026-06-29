from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.data.io import read_table, write_table
from src.utils.config import load_config, resolve_path


def generate_hourly_contracts(
    bars: pd.DataFrame,
    strike_offsets: list[float],
    min_history_bars: int = 288,
) -> pd.DataFrame:
    df = bars.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").set_index("timestamp")
    rows: list[dict[str, object]] = []
    starts = df.index[df.index.minute == 0]
    for start in starts:
        loc = df.index.searchsorted(start)
        if loc < min_history_bars:
            continue
        expiry = start + pd.Timedelta(hours=1)
        if start not in df.index or expiry not in df.index:
            continue
        start_price = float(df.loc[start, "close"])
        final_price = float(df.loc[expiry, "close"])
        for offset in strike_offsets:
            strike = start_price * (1 + float(offset))
            rows.append(
                {
                    "contract_id": f"BTC-{start:%Y%m%d%H%M}-{offset:+.4f}",
                    "start_time": start,
                    "expiry_time": expiry,
                    "start_price": start_price,
                    "strike": strike,
                    "strike_offset": float(offset),
                    "settlement_price": final_price,
                    "outcome": int(final_price > strike),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/btc_hourly.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    bars = read_table(resolve_path(cfg, "processed_ohlcv"))
    contracts = generate_hourly_contracts(
        bars,
        strike_offsets=[float(x) for x in cfg["contracts"]["strike_offsets"]],
        min_history_bars=int(cfg["contracts"].get("min_history_bars", 288)),
    )
    write_table(contracts, resolve_path(cfg, "contracts"))
    print(f"Generated {len(contracts):,} hourly binary contracts")


if __name__ == "__main__":
    main()
