"""Leakage-safe empirical analogue model for research-only decisions.

The model compares a current market state with earlier states whose forward
outcomes are fully observed. It does not use future candles in current features.
"""
from __future__ import annotations

import json
import math
import os
import statistics
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from atlas5.market_data import DataError, SupabaseRest

MODEL_ID = "atlas5_empirical_analogue"
MODEL_REVISION = "0.2.0"
TIMEFRAME_MINUTES = 240
HORIZON_BARS = 6
FEATURE_LOOKBACK = 48
MIN_TRAINING_SAMPLES = 40
MAX_NEIGHBOURS = 35
DEFAULT_COST_BPS = 60.0  # conservative round-trip fees + spread + slippage


@dataclass(frozen=True)
class Bar:
    time: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass(frozen=True)
class Sample:
    time: datetime
    features: tuple[float, ...]
    outcome: float
    label: str


def _dt(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed.astimezone(timezone.utc)


def _features(bars: list[Bar], end: int) -> tuple[float, ...] | None:
    """Features at end index use bars[end] and earlier only."""
    if end < FEATURE_LOOKBACK - 1:
        return None
    closes = [b.close for b in bars[:end + 1]]
    volumes = [b.volume for b in bars[:end + 1]]
    c = closes[-1]
    r1 = c / closes[-2] - 1 if closes[-2] else 0.0
    r6 = c / closes[-7] - 1 if closes[-7] else 0.0
    r24 = c / closes[-25] - 1 if closes[-25] else 0.0
    returns = [closes[i] / closes[i - 1] - 1 for i in range(max(1, end - 23), end + 1)]
    vol = statistics.pstdev(returns) if len(returns) > 1 else 0.0
    sma24 = statistics.fmean(closes[-24:])
    sma48 = statistics.fmean(closes[-48:])
    volume_base = statistics.fmean(volumes[-24:])
    volume_ratio = volumes[-1] / volume_base if volume_base > 0 else 1.0
    return (r1, r6, r24, vol, c / sma24 - 1, sma24 / sma48 - 1, math.log(max(volume_ratio, 1e-9)))


def build_samples(bars: list[Bar], cost_bps: float = DEFAULT_COST_BPS) -> list[Sample]:
    """Create labelled examples only where the complete 24-hour forward horizon exists."""
    cost = cost_bps / 10_000
    samples: list[Sample] = []
    for i in range(FEATURE_LOOKBACK - 1, len(bars) - HORIZON_BARS):
        features = _features(bars, i)
        entry = bars[i].close
        future = bars[i + HORIZON_BARS].close
        outcome = future / entry - 1
        if outcome > cost:
            label = "up"
        elif outcome < -cost:
            label = "down"
        else:
            label = "flat"
        samples.append(Sample(bars[i].time, features, outcome, label))
    return samples


def _distance(a: tuple[float, ...], b: tuple[float, ...], scales: tuple[float, ...]) -> float:
    return math.sqrt(sum(((x - y) / s) ** 2 for x, y, s in zip(a, b, scales)))


def predict(bars: list[Bar], cost_bps: float = DEFAULT_COST_BPS) -> dict[str, Any]:
    """Walk-forward prediction: training labels must have matured before latest bar."""
    if len(bars) < FEATURE_LOOKBACK + HORIZON_BARS + MIN_TRAINING_SAMPLES:
        return {"ready": False, "reason": "insufficient_history", "bars_available": len(bars)}
    current_index = len(bars) - 1
    current = _features(bars, current_index)
    if current is None:
        return {"ready": False, "reason": "insufficient_features", "bars_available": len(bars)}
    samples = build_samples(bars, cost_bps)
    maturity = timedelta(minutes=TIMEFRAME_MINUTES * HORIZON_BARS)
    training = [s for s in samples if s.time + maturity <= bars[-1].time]
    if len(training) < MIN_TRAINING_SAMPLES:
        return {"ready": False, "reason": "insufficient_matured_labels", "bars_available": len(bars),
                "training_samples": len(training)}
    dimensions = list(zip(*(s.features for s in training)))
    scales = tuple(max(statistics.pstdev(d), 1e-6) for d in dimensions)
    ranked = sorted(
        ((_distance(current, s.features, scales), s) for s in training),
        key=lambda item: (item[0], item[1].time),
    )[:min(MAX_NEIGHBOURS, len(training))]
    # Inverse-distance weights avoid giving near-duplicates disproportionate weight.
    weighted: dict[str, float] = {"up": 0.0, "down": 0.0, "flat": 0.0}
    returns: list[tuple[float, float]] = []
    for distance, sample in ranked:
        weight = 1.0 / max(distance, 0.05)
        weighted[sample.label] += weight
        returns.append((sample.outcome, weight))
    total = sum(weighted.values())
    probs = {key: value / total for key, value in weighted.items()}
    expected = sum(value * weight for value, weight in returns) / sum(w for _, w in returns)
    gross_up = [s.outcome for _, s in ranked if s.label == "up"]
    gross_down = [s.outcome for _, s in ranked if s.label == "down"]
    action = "WAIT"
    if expected > cost_bps / 10_000 and probs["up"] > probs["down"] and probs["up"] >= 0.48:
        action = "LONG"
    elif expected < -(cost_bps / 10_000) and probs["down"] > probs["up"] and probs["down"] >= 0.48:
        action = "SHORT"
    return {
        "ready": True, "action": action,
        "probability_long": round(probs["up"], 6),
        "probability_short": round(probs["down"], 6),
        "probability_wait": round(probs["flat"], 6),
        "expected_return": round(expected, 8),
        "neighbours": len(ranked), "training_samples": len(training),
        "bars_available": len(bars), "cost_bps": cost_bps,
        "latest_bar": bars[-1].time.isoformat(),
        "median_up_return": statistics.median(gross_up) if gross_up else None,
        "median_down_return": statistics.median(gross_down) if gross_down else None,
    }


def _fetch_bars(db: SupabaseRest, pair: str, limit: int = 5000,
                page_size: int = 1000) -> list[Bar]:
    """Fetch the most recent history with bounded PostgREST pages."""
    rows: list[dict[str, Any]] = []
    offset = 0
    while offset < limit:
        page_limit = min(page_size, limit - offset)
        query = urllib.parse.urlencode({
            "venue": "eq.kraken", "pair": f"eq.{pair}",
            "interval_minutes": f"eq.{TIMEFRAME_MINUTES}",
            "select": "open_time,open,high,low,close,volume",
            "order": "open_time.desc", "limit": str(page_limit), "offset": str(offset),
        })
        url = f"{db.base}/market_candles?{query}"
        req = urllib.request.Request(url, headers={
            "apikey": db.key, "Authorization": f"Bearer {db.key}",
        })
        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                page = json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            raise DataError(f"Could not read research bars for {pair}: {exc}") from exc
        if not isinstance(page, list):
            raise DataError(f"Unexpected candle response for {pair}")
        rows.extend(page)
        if len(page) < page_limit:
            break
        offset += len(page)
    rows.reverse()
    return [Bar(_dt(row['open_time']), float(row['open']), float(row['high']),
                float(row['low']), float(row['close']), float(row['volume'])) for row in rows]

def _write_decision(db: SupabaseRest, pair: str, result: dict[str, Any]) -> None:
    latest = _dt(result["latest_bar"])
    decision_time = latest + timedelta(minutes=TIMEFRAME_MINUTES)
    probs = (result["probability_long"], result["probability_short"], result["probability_wait"])
    action = result["action"]
    thesis = (f"Empirical analogue model: {action}; estimated 24h net-of-cost direction "
              f"from {result['neighbours']} nearest historical states.")
    plan = result.get("trade_plan") or {}
    evidence = {
        "model": MODEL_ID, "revision": MODEL_REVISION,
        "expected_return_24h": result["expected_return"],
        "cost_assumption_bps_round_trip": result["cost_bps"],
        "nearest_neighbours": result["neighbours"],
        "matured_training_samples": result["training_samples"],
        "median_up_return": result["median_up_return"],
        "median_down_return": result["median_down_return"],
        "trade_plan": plan,
        "trade_backtest": result.get("trade_backtest"),
        "trade_quality_gate": result.get("trade_quality_gate"),
        "trade_plan_rejection": result.get("trade_plan_rejection"),
    }
    row = {
        "symbol": pair.split("/")[0], "timeframe": "4h",
        "decision_time": decision_time.isoformat(), "bar_open_time": latest.isoformat(),
        "action": action, "confidence": max(probs),
        "probability_long": probs[0], "probability_short": probs[1],
        "probability_wait": probs[2], "thesis": thesis,
        "evidence_for": evidence,
        "counterarguments": ["Historical analogues are not guarantees; market regimes can change.",
                             "The current sample is limited to available Kraken four-hour history."],
        "invalidation": "Re-evaluate on the next fully closed four-hour candle.",
        "what_changes_my_mind": "A new closed candle changes the nearest-neighbour distribution or expected net return.",
        "proposed_entry": plan.get("entry") if plan.get("ready") and action in {"LONG", "SHORT"} else None,
        "proposed_stop": plan.get("stop") if plan.get("ready") and action in {"LONG", "SHORT"} else None,
        "proposed_target": plan.get("target1") if plan.get("ready") and action in {"LONG", "SHORT"} else None,
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
        "prompt_version": "empirical_trade_plan_v1", "bars_available": result["bars_available"],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    body = json.dumps(row).encode()
    url = f"{db.base}/atlas5_decisions?on_conflict=symbol%2Ctimeframe%2Cdecision_time"
    req = urllib.request.Request(url, data=body, method="POST", headers={
        "apikey": db.key, "Authorization": f"Bearer {db.key}",
        "Content-Type": "application/json",
        "Prefer": "resolution=merge-duplicates,return=minimal",
    })
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            response.read()
    except Exception as exc:
        raise DataError(f"Could not persist decision for {pair}: {exc}") from exc


def trade_quality_gate(backtest: dict[str, Any], min_trades: int = 30,
                       min_profit_factor: float = 1.10,
                       max_drawdown: float = 0.35) -> dict[str, Any]:
    """Conservative promotion gate based on rolling-origin trade-path results."""
    dynamic = backtest.get("dynamic_exit") or {}
    fixed = backtest.get("fixed_target") or {}
    hold = backtest.get("hold_to_horizon") or {}
    trades = int(dynamic.get("trades") or 0)
    average = dynamic.get("average_net_return")
    pf = dynamic.get("profit_factor")
    dd = dynamic.get("max_drawdown")
    if trades < min_trades:
        reason = "insufficient_out_of_sample_trade_count"
    elif average is None or average <= 0:
        reason = "non_positive_dynamic_net_expectancy"
    elif not (pf == "infinite" or (isinstance(pf, (int, float)) and pf >= min_profit_factor)):
        reason = "profit_factor_below_promotion_threshold"
    elif dd is None or dd > max_drawdown:
        reason = "drawdown_above_promotion_threshold"
    elif fixed.get("average_net_return") is not None and average < fixed["average_net_return"]:
        reason = "dynamic_exit_underperforms_fixed_target"
    elif hold.get("average_net_return") is not None and average < hold["average_net_return"]:
        reason = "dynamic_exit_underperforms_hold_baseline"
    else:
        reason = None
    return {"ready": reason is None, "reason": reason, "trades": trades,
            "minimum_trades": min_trades, "minimum_profit_factor": min_profit_factor,
            "maximum_drawdown": max_drawdown}


def run_analysis() -> dict[str, Any]:
    from atlas5.backtest import walk_forward_backtest
    db = SupabaseRest(os.getenv("SUPABASE_URL", ""), os.getenv("SUPABASE_SERVICE_ROLE_KEY", ""))
    pairs_raw = os.getenv("ATLAS5_PAIRS") or "XBT/USD,ETH/USD,SOL/USD,SUI/USD,HYPE/USD,NEAR/USD,DOGE/USD,LINK/USD"
    pairs = [p.strip() for p in pairs_raw.split(",") if p.strip()]
    cost_bps = float(os.getenv("ATLAS5_ROUND_TRIP_COST_BPS") or str(DEFAULT_COST_BPS))
    max_bars = int(os.getenv("ATLAS5_RESEARCH_MAX_BARS") or "5000")
    output = {}
    from atlas5.trade_engine import build_trade_plan, walk_forward_trade_backtest
    for pair in pairs:
        bars = _fetch_bars(db, pair, max_bars)
        result = predict(bars, cost_bps)
        if result.get("ready"):
            if result["action"] in {"LONG", "SHORT"}:
                plan = build_trade_plan(bars, result["action"], cost_bps)
                result["trade_plan"] = plan
                if not plan.get("ready"):
                    result["action"] = "WAIT"
                    result["trade_plan_rejection"] = plan.get("reason", "plan_not_valid")
            else:
                result["trade_plan"] = {"ready": False, "reason": "directional_edge_not_established"}
            result["walk_forward"] = walk_forward_backtest(bars, cost_bps, stride_bars=24)
            result["trade_backtest"] = walk_forward_trade_backtest(bars, cost_bps, stride_bars=48)
            gate = trade_quality_gate(
                result["trade_backtest"],
                min_trades=int(os.getenv("ATLAS5_MIN_WALK_FORWARD_TRADES") or "30"),
                min_profit_factor=float(os.getenv("ATLAS5_MIN_PROFIT_FACTOR") or "1.10"),
                max_drawdown=float(os.getenv("ATLAS5_MAX_WALK_FORWARD_DRAWDOWN") or "0.35"),
            )
            result["trade_quality_gate"] = gate
            if result["action"] in {"LONG", "SHORT"} and not gate["ready"]:
                result["action"] = "WAIT"
                result["trade_plan_rejection"] = gate["reason"]
        output[pair] = result
        if result.get("ready"):
            _write_decision(db, pair, result)
    return output
