from __future__ import annotations

import argparse

from src.backtesting.engine import run_backtest
from src.data.io import read_table, write_table
from src.utils.config import load_config, resolve_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/btc_hourly.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    trades = run_backtest(read_table(resolve_path(cfg, "predictions")), cfg)
    write_table(trades, resolve_path(cfg, "backtest"))
    print(f"Wrote {len(trades):,} backtest rows")


if __name__ == "__main__":
    main()
