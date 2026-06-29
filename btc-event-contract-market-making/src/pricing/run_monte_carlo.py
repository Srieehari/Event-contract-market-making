from __future__ import annotations

import argparse

from src.data.io import read_table, write_table
from src.simulation.monte_carlo import price_contracts
from src.utils.config import load_config, resolve_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/btc_hourly.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    mc = cfg["monte_carlo"]
    priced = price_contracts(
        read_table(resolve_path(cfg, "processed_ohlcv")),
        read_table(resolve_path(cfg, "features")),
        n_paths=int(mc.get("n_paths", 10000)),
        volatility_window_bars=int(mc.get("volatility_window_bars", 288)),
        seed=int(mc.get("seed", 123)),
    )
    write_table(priced, resolve_path(cfg, "monte_carlo"))
    print(f"Monte Carlo priced {len(priced):,} contracts")


if __name__ == "__main__":
    main()
