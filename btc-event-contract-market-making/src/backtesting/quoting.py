from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Quote:
    bid: float
    ask: float
    size: int
    quoted: bool
    reason: str = ""


def clamp_price(x: float, lo: float, hi: float) -> float:
    return float(np.clip(x, lo, hi))


def generate_quote(
    fair_value: float,
    row: object,
    cfg: dict,
    inventory: int = 0,
    improved: bool = False,
) -> Quote:
    q = cfg["quoting"]
    risk = cfg["risk"]
    quote_min = float(q.get("quote_min", 0.01))
    quote_max = float(q.get("quote_max", 0.99))
    fair = clamp_price(fair_value, quote_min, quote_max)
    vol = float(getattr(row, "rv_1h", getattr(row, "mc_annual_volatility", 0.5)))
    recent_move = abs(float(getattr(row, "ret_15m", 0.0)))
    if improved:
        if vol > float(risk.get("extreme_volatility", 0.95)):
            return Quote(0, 0, 0, False, "extreme_volatility")
        if recent_move > float(q.get("adverse_move_threshold", 0.012)):
            return Quote(0, 0, 0, False, "adverse_selection_guard")
        uncertainty = 1 - abs(fair - 0.5) * 2
        if uncertainty > float(q.get("uncertainty_cutoff", 0.18)) and abs(float(getattr(row, "strike_offset", 0.0))) < 0.003:
            return Quote(0, 0, 0, False, "uncertain_atm")
        spread = clamp_price(float(q.get("min_spread", 0.03)) + 0.12 * min(vol, 1.0), float(q.get("min_spread", 0.03)), float(q.get("max_spread", 0.22)))
        skew = inventory * float(q.get("inventory_skew", 0.002))
        confidence = max(0.2, abs(fair - 0.5) * 2)
        size = max(1, int(float(q.get("order_size", 10)) * (1 + confidence * float(q.get("confidence_size_multiplier", 1.8)))))
    else:
        spread = float(q.get("baseline_spread", 0.06))
        skew = 0.0
        size = int(q.get("order_size", 10))
    if inventory >= int(risk.get("max_long_contracts", 150)):
        bid = 0.0
    else:
        bid = clamp_price(fair - spread / 2 - skew, quote_min, quote_max)
    if inventory <= -int(risk.get("max_short_contracts", 150)):
        ask = 1.0
    else:
        ask = clamp_price(fair + spread / 2 - skew, quote_min, quote_max)
    if ask - bid < float(q.get("min_edge", 0.01)):
        return Quote(0, 0, 0, False, "edge_too_small")
    return Quote(bid=bid, ask=ask, size=size, quoted=True)
