from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_OHLCV_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() in {".csv", ".txt"}:
        return pd.read_csv(path)
    raise ValueError(f"Unsupported file type: {path.suffix}")


def write_table(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".parquet":
        df.to_parquet(path, index=False)
    elif path.suffix.lower() == ".csv":
        df.to_csv(path, index=False)
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")


def validate_ohlcv_schema(df: pd.DataFrame) -> None:
    missing = [col for col in REQUIRED_OHLCV_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing OHLCV columns: {missing}")
    for col in ["open", "high", "low", "close", "volume"]:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"Column {col} must be numeric")


def clean_ohlcv(df: pd.DataFrame, frequency: str = "5min") -> pd.DataFrame:
    validate_ohlcv_schema(df)
    out = df[REQUIRED_OHLCV_COLUMNS].copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    out = out.dropna(subset=REQUIRED_OHLCV_COLUMNS)
    out = out.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
    out = out.set_index("timestamp")
    expected = pd.Timedelta(frequency)
    inferred_step = out.index.to_series().diff().dropna().mode()
    if not inferred_step.empty and inferred_step.iloc[0] != expected:
        out = (
            out.resample(frequency)
            .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
            .dropna()
        )
    return out.reset_index()
