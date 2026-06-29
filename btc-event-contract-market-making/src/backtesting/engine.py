from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtesting.quoting import generate_quote


def _fill_probability(mode: str, cfg: dict) -> float:
    fills = cfg["fills"]
    return float(fills.get(f"{mode}_probability", fills.get("neutral_probability", 0.35)))


def run_strategy(df: pd.DataFrame, cfg: dict, strategy: str, seed: int = 99) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    mode = cfg["fills"].get("mode", "neutral")
    fill_prob = _fill_probability(mode, cfg)
    slippage = float(cfg["fills"].get("slippage", 0.005))
    fee = float(cfg["fees"].get("fee_per_contract", 0.01))
    inventory = 0
    daily_pnl: dict[pd.Timestamp, float] = {}
    rows: list[dict[str, object]] = []
    for row in df.sort_values("start_time").itertuples(index=False):
        day = pd.Timestamp(row.start_time).normalize()
        if daily_pnl.get(day, 0.0) <= -float(cfg["risk"].get("max_loss_per_day", 1000)):
            continue
        fair_col = "mc_probability" if strategy == "baseline_mc" else "ml_probability"
        quote = generate_quote(float(getattr(row, fair_col)), row, cfg, inventory, improved=strategy != "baseline_mc")
        if not quote.quoted:
            rows.append({"contract_id": row.contract_id, "strategy": strategy, "quoted": False, "reason": quote.reason})
            continue
        fill_bid = rng.random() < fill_prob * max(float(row.outcome), 0.25)
        fill_ask = rng.random() < fill_prob * max(1 - float(row.outcome), 0.25)
        position = 0
        cash = 0.0
        spread_capture = 0.0
        fills = 0
        if fill_bid:
            position += quote.size
            inventory += quote.size
            cash -= quote.size * (quote.bid + slippage)
            fills += quote.size
            spread_capture += quote.size * max(float(getattr(row, fair_col)) - quote.bid, 0)
        if fill_ask:
            position -= quote.size
            inventory -= quote.size
            cash += quote.size * (quote.ask - slippage)
            fills += quote.size
            spread_capture += quote.size * max(quote.ask - float(getattr(row, fair_col)), 0)
        fees = fills * fee
        settlement_pnl = position * float(row.outcome)
        slippage_cost = fills * slippage
        adverse_selection = 0.0
        if (position > 0 and row.outcome == 0) or (position < 0 and row.outcome == 1):
            adverse_selection = abs(position) * abs(float(getattr(row, fair_col)) - float(row.outcome))
        total_pnl = cash + settlement_pnl - fees
        daily_pnl[day] = daily_pnl.get(day, 0.0) + total_pnl
        rows.append(
            {
                "contract_id": row.contract_id,
                "start_time": row.start_time,
                "expiry_time": row.expiry_time,
                "strategy": strategy,
                "quoted": True,
                "bid": quote.bid,
                "ask": quote.ask,
                "quoted_spread": quote.ask - quote.bid,
                "size": quote.size,
                "fills": fills,
                "position": position,
                "inventory_after": inventory,
                "outcome": row.outcome,
                "fair_value": getattr(row, fair_col),
                "spread_capture": spread_capture,
                "inventory_mtm": position * (float(row.outcome) - float(getattr(row, fair_col))),
                "settlement_pnl": settlement_pnl,
                "fees": -fees,
                "slippage": -slippage_cost,
                "adverse_selection": -adverse_selection,
                "total_pnl": total_pnl,
                "reason": "",
            }
        )
    return pd.DataFrame(rows)


def run_backtest(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    base = run_strategy(df, cfg, "baseline_mc", seed=101)
    improved = run_strategy(df, cfg, "ml_dynamic", seed=202)
    return pd.concat([base, improved], ignore_index=True)
