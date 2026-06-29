from __future__ import annotations

import argparse

from src.data.generate_synthetic_ohlcv import generate_synthetic_ohlcv
from src.data.io import clean_ohlcv, read_table, write_table
from src.utils.config import load_config, resolve_path


def prepare_data(config_path: str) -> None:
    cfg = load_config(config_path)
    raw = resolve_path(cfg, "raw_ohlcv")
    synthetic = resolve_path(cfg, "synthetic_ohlcv")
    source = raw if raw.exists() else synthetic
    if not source.exists():
        syn = cfg.get("synthetic", {})
        df = generate_synthetic_ohlcv(
            start=syn.get("start", "2024-01-01"),
            periods=int(syn.get("periods", 12000)),
            start_price=float(syn.get("start_price", 42000)),
            annual_volatility=float(syn.get("annual_volatility", 0.65)),
            drift=float(syn.get("drift", 0.04)),
            seed=int(syn.get("seed", 42)),
            freq=cfg.get("bar_frequency", "5min"),
        )
        write_table(df, synthetic)
        source = synthetic
    cleaned = clean_ohlcv(read_table(source), frequency=cfg.get("bar_frequency", "5min"))
    output = resolve_path(cfg, "processed_ohlcv")
    write_table(cleaned, output)
    print(f"Prepared {len(cleaned):,} bars from {source} -> {output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/btc_hourly.yaml")
    args = parser.parse_args()
    prepare_data(args.config)


if __name__ == "__main__":
    main()
