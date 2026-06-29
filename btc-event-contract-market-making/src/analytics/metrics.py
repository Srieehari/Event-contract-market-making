from __future__ import annotations

import numpy as np
import pandas as pd


def brier_score(y_true: pd.Series | np.ndarray, y_prob: pd.Series | np.ndarray) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1 - 1e-6)
    return float(np.mean((p - y) ** 2))


def probability_log_loss(y_true: pd.Series | np.ndarray, y_prob: pd.Series | np.ndarray) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def expected_calibration_error(y_true: pd.Series, y_prob: pd.Series, bins: int = 10) -> float:
    df = pd.DataFrame({"y": y_true, "p": y_prob}).dropna()
    df["bin"] = pd.cut(df["p"], np.linspace(0, 1, bins + 1), include_lowest=True)
    grouped = df.groupby("bin", observed=False)
    weights = grouped.size() / len(df)
    return float((weights * (grouped["y"].mean() - grouped["p"].mean()).abs()).sum())


def sharpe_ratio(returns: pd.Series) -> float:
    if returns.std(ddof=0) == 0:
        return 0.0
    return float(np.sqrt(252) * returns.mean() / returns.std(ddof=0))


def max_drawdown(equity: pd.Series) -> float:
    running_max = equity.cummax()
    return float((equity - running_max).min())
