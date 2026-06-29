from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.analytics.metrics import brier_score, max_drawdown, probability_log_loss, sharpe_ratio
from src.data.io import read_table
from src.utils.config import load_config, resolve_path


def summarize_backtest(trades: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    filled = trades[trades["quoted"].fillna(False)].copy()
    rows = []
    for strategy, g in filled.groupby("strategy"):
        equity = g["total_pnl"].fillna(0).cumsum()
        rows.append(
            {
                "strategy": strategy,
                "total_pnl": g["total_pnl"].sum(),
                "mean_pnl_per_contract": g["total_pnl"].mean(),
                "sharpe": sharpe_ratio(g["total_pnl"].fillna(0)),
                "max_drawdown": max_drawdown(equity),
                "win_rate": (g["total_pnl"] > 0).mean(),
                "average_quoted_spread": g["quoted_spread"].mean(),
                "fill_rate": (g["fills"] > 0).mean(),
                "inventory_utilization": g["inventory_after"].abs().mean(),
                "worst_contract_loss": g["total_pnl"].min(),
                "best_contract_gain": g["total_pnl"].max(),
                "spread_capture": g["spread_capture"].sum(),
                "inventory_mtm": g["inventory_mtm"].sum(),
                "settlement_pnl": g["settlement_pnl"].sum(),
                "fees": g["fees"].sum(),
                "slippage": g["slippage"].sum(),
                "adverse_selection": g["adverse_selection"].sum(),
            }
        )
    metrics = pd.DataFrame(rows)
    cal = {
        "mc_brier": brier_score(predictions["outcome"], predictions["mc_probability"]),
        "ml_brier": brier_score(predictions["outcome"], predictions["ml_probability"]),
        "mc_log_loss": probability_log_loss(predictions["outcome"], predictions["mc_probability"]),
        "ml_log_loss": probability_log_loss(predictions["outcome"], predictions["ml_probability"]),
    }
    cal["calibration_improvement_pct"] = 100 * (cal["mc_brier"] - cal["ml_brier"]) / cal["mc_brier"]
    for key, value in cal.items():
        metrics[key] = value
    return metrics


def _savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def generate_plots(trades: pd.DataFrame, predictions: pd.DataFrame, fig_dir: Path) -> None:
    filled = trades[trades["quoted"].fillna(False)].copy()
    for strategy, g in filled.groupby("strategy"):
        plt.figure(figsize=(9, 4))
        g["total_pnl"].fillna(0).cumsum().plot(title=f"Equity Curve - {strategy}")
        _savefig(fig_dir / f"equity_{strategy}.png")
        eq = g["total_pnl"].fillna(0).cumsum()
        plt.figure(figsize=(9, 4))
        (eq - eq.cummax()).plot(title=f"Drawdown - {strategy}")
        _savefig(fig_dir / f"drawdown_{strategy}.png")
    plt.figure(figsize=(6, 5))
    for col, label in [("mc_probability", "Monte Carlo"), ("ml_probability", "ML corrected")]:
        buckets = pd.cut(predictions[col], bins=10)
        curve = predictions.groupby(buckets, observed=False).agg(pred=(col, "mean"), realized=("outcome", "mean"))
        plt.plot(curve["pred"], curve["realized"], marker="o", label=label)
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.legend()
    plt.title("Calibration Curve")
    _savefig(fig_dir / "calibration_curve.png")
    plt.figure(figsize=(6, 4))
    pd.Series({"Monte Carlo": brier_score(predictions["outcome"], predictions["mc_probability"]), "ML": brier_score(predictions["outcome"], predictions["ml_probability"])}).plot(kind="bar", title="Brier Score")
    _savefig(fig_dir / "brier_comparison.png")
    attrib = filled[["spread_capture", "inventory_mtm", "settlement_pnl", "fees", "slippage", "adverse_selection"]].sum()
    plt.figure(figsize=(8, 4))
    attrib.plot(kind="bar", title="PnL Attribution")
    _savefig(fig_dir / "pnl_attribution.png")
    plt.figure(figsize=(7, 4))
    filled["total_pnl"].hist(bins=40)
    plt.title("Distribution of Contract PnL")
    _savefig(fig_dir / "contract_return_distribution.png")
    plt.figure(figsize=(7, 4))
    buckets = pd.cut(predictions["ml_probability"], bins=10)
    predictions.groupby(buckets, observed=False)["outcome"].mean().plot(kind="bar", title="Fair Value Buckets vs Outcomes")
    _savefig(fig_dir / "fair_value_buckets.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/btc_hourly.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    predictions = read_table(resolve_path(cfg, "predictions"))
    trades = read_table(resolve_path(cfg, "backtest"))
    metrics = summarize_backtest(trades, predictions)
    metrics_path = resolve_path(cfg, "metrics")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(metrics_path, index=False)
    generate_plots(trades, predictions, Path(cfg["_root"]) / "reports" / "figures")
    print(metrics.to_string(index=False))
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
