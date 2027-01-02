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
from atlas5.paper_learning import derive_paper_expert_weights

MODEL_ID = "atlas5_regime_aware_ensemble"
MODEL_REVISION = "0.4.0"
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


def _bar_index_at_time(bars: list[Bar], target: datetime) -> int | None:
    """Binary-search a time-sorted candle series without copying its timestamps."""
    low, high = 0, len(bars)
    while low < high:
        middle = (low + high) // 2
        if bars[middle].time < target:
            low = middle + 1
        else:
            high = middle
    return low if low < len(bars) and bars[low].time == target else None


def _series_contiguous(bars: list[Bar], start: int, end: int) -> bool:
    """True only when every adjacent candle spans exactly one 4H interval."""
    interval = timedelta(minutes=TIMEFRAME_MINUTES)
    return 0 <= start <= end < len(bars) and all(
        bars[index].time - bars[index - 1].time == interval
        for index in range(start + 1, end + 1)
    )


def _features(bars: list[Bar], end: int, btc_bars: list[Bar] | None = None) -> tuple[float, ...] | None:
    """Causal market-state vector from a fully contiguous closed-candle window."""
    if end < 99 or not _series_contiguous(bars, end - 99, end):
        return None
    # Every feature below has a maximum 100-candle lookback. Avoid copying
    # the full history for each rolling sample; this preserves values exactly.
    window = bars[end - 99:end + 1]
    closes = [b.close for b in window]
    highs = [b.high for b in window[-48:]]
    lows = [b.low for b in window[-48:]]
    volumes = [b.volume for b in window]
    c = closes[-1]
    def ret(period: int) -> float:
        return c / closes[-period - 1] - 1 if len(closes) > period and closes[-period - 1] else 0.0
    returns = [closes[i] / closes[i - 1] - 1 for i in range(max(1, len(closes) - 24), len(closes))]
    short_returns = returns[-6:]
    vol6 = statistics.pstdev(short_returns) if len(short_returns) > 1 else 0.0
    vol24 = statistics.pstdev(returns) if len(returns) > 1 else 0.0
    ema8 = _ema(closes[-min(len(closes), 64):], 8)
    ema21 = _ema(closes[-min(len(closes), 100):], 21)
    sma48 = statistics.fmean(closes[-48:])
    gains = [max(0.0, closes[i] - closes[i - 1]) for i in range(len(closes) - 14, len(closes))]
    losses = [max(0.0, closes[i - 1] - closes[i]) for i in range(len(closes) - 14, len(closes))]
    avg_gain = statistics.fmean(gains) if gains else 0.0
    avg_loss = statistics.fmean(losses) if losses else 0.0
    rsi = 0.5 if avg_gain + avg_loss == 0 else avg_gain / (avg_gain + avg_loss)
    volume_base = statistics.fmean(volumes[-24:])
    volume_ratio = volumes[-1] / volume_base if volume_base > 0 else 1.0
    span = max(highs) - min(lows)
    range_position = (c - min(lows)) / span if span > 0 else 0.5
    base = (
        ret(1), ret(3), ret(6), ret(12), ret(24),
        vol6, vol24, vol6 / max(vol24, 1e-9),
        c / ema8 - 1, ema8 / ema21 - 1, c / sma48 - 1,
        rsi, range_position, math.log(max(volume_ratio, 1e-9)),
    )
    if btc_bars is None:
        return base
    # Require an exact same-open-time BTC candle: never forward-fill or peek.
    btc_index = _bar_index_at_time(btc_bars, bars[end].time)
    if btc_index is None or btc_index < FEATURE_LOOKBACK - 1:
        return None
    btc = _features(btc_bars, btc_index)
    if btc is None:
        return None
    # Rolling return correlation uses only paired adjacent closed candles.
    # Requiring at least half the 24 intervals avoids manufacturing correlation
    # from sparse/misaligned markets.
    paired_asset_returns = []
    paired_btc_returns = []
    for j in range(max(1, end - 23), end + 1):
        current_btc = _bar_index_at_time(btc_bars, bars[j].time)
        previous_btc = _bar_index_at_time(btc_bars, bars[j - 1].time)
        if current_btc is None or previous_btc is None:
            continue
        asset_previous = bars[j - 1].close
        btc_previous = btc_bars[previous_btc].close
        if asset_previous <= 0 or btc_previous <= 0:
            continue
        paired_asset_returns.append(bars[j].close / asset_previous - 1)
        paired_btc_returns.append(btc_bars[current_btc].close / btc_previous - 1)
    if len(paired_asset_returns) < 12:
        return None
    asset_mean = statistics.fmean(paired_asset_returns)
    btc_mean = statistics.fmean(paired_btc_returns)
    asset_sd = statistics.pstdev(paired_asset_returns)
    btc_sd = statistics.pstdev(paired_btc_returns)
    if asset_sd <= 1e-12 or btc_sd <= 1e-12:
        correlation = 0.0
    else:
        covariance = statistics.fmean((a - asset_mean) * (b - btc_mean)
                                      for a, b in zip(paired_asset_returns, paired_btc_returns))
        correlation = max(-1.0, min(1.0, covariance / (asset_sd * btc_sd)))
    relative_return_6 = base[2] - btc[2]
    relative_return_24 = base[4] - btc[4]
    return base + (btc[2], btc[4], btc[7], btc[9], correlation,
                   relative_return_6, relative_return_24)


def _ema(values: list[float], period: int) -> float:
    if not values:
        return 0.0
    alpha = 2 / (period + 1)
    result = values[0]
    for value in values[1:]:
        result = alpha * value + (1 - alpha) * result
    return result


def _expert_prediction(current: tuple[float, ...], training: list[Sample],
                       indices: tuple[int, ...], cost_bps: float) -> dict[str, Any]:
    dimensions = [[sample.features[index] for sample in training] for index in indices]
    scales = [max(statistics.pstdev(values), 1e-6) for values in dimensions]
    ranked = sorted(
        ((_distance(tuple(current[i] for i in indices),
                    tuple(sample.features[i] for i in indices), tuple(scales)), sample)
         for sample in training),
        key=lambda item: (item[0], item[1].time),
    )[:min(MAX_NEIGHBOURS, len(training))]
    weighted = {"up": 0.0, "down": 0.0, "flat": 0.0}
    outcomes = []
    for distance, sample in ranked:
        weight = 1.0 / max(distance, 0.05)
        weighted[sample.label] += weight
        outcomes.append((sample.outcome, weight))
    total = sum(weighted.values())
    probabilities = {key: value / total for key, value in weighted.items()}
    expected = sum(value * weight for value, weight in outcomes) / sum(w for _, w in outcomes)
    cost = cost_bps / 10_000
    action = "WAIT"
    if expected > cost and probabilities["up"] > probabilities["down"] and probabilities["up"] >= 0.48:
        action = "LONG"
    elif expected < -cost and probabilities["down"] > probabilities["up"] and probabilities["down"] >= 0.48:
        action = "SHORT"
    return {"action": action, "probability_long": probabilities["up"],
            "probability_short": probabilities["down"], "probability_wait": probabilities["flat"],
            "expected_return": expected, "neighbours": len(ranked)}


def build_samples(bars: list[Bar], cost_bps: float = DEFAULT_COST_BPS,
                  btc_bars: list[Bar] | None = None) -> list[Sample]:
    """Create labelled examples only where the complete 24-hour forward horizon exists."""
    cost = cost_bps / 10_000
    samples: list[Sample] = []
    for i in range(FEATURE_LOOKBACK - 1, len(bars) - HORIZON_BARS):
        features = _features(bars, i, btc_bars)
        # The complete forward outcome must also span six real 4H intervals.
        # Kraken omits zero-trade intervals; never reinterpret the next stored
        # row as the next four-hour candle when an interval is absent.
        if features is None or not _series_contiguous(bars, i, i + HORIZON_BARS):
            continue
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


EXPERT_FEATURES = {
    # BTC context is added only for altcoin samples; index filtering below keeps
    # the same experts compatible with the original 14-feature BTC model.
    "trend": (2, 3, 4, 8, 9, 10, 17, 20),
    "momentum": (0, 1, 2, 3, 5, 7, 14, 15, 19),
    "mean_reversion": (0, 4, 10, 11, 12, 13, 16, 18, 20),
}


def ensemble_prediction(current: tuple[float, ...], training: list[Sample],
                        cost_bps: float = DEFAULT_COST_BPS,
                        expert_weights: dict[str, float] | None = None) -> dict[str, Any]:
    """Shared inference path; optional weights are supplied only by a causal evaluator."""
    experts = {name: _expert_prediction(current, training,
                                        tuple(index for index in indices if index < len(current)),
                                        cost_bps)
               for name, indices in EXPERT_FEATURES.items()}
    names = tuple(experts)
    raw = {name: max(0.0, float((expert_weights or {}).get(name, 1.0))) for name in names}
    weight_total = sum(raw.values())
    weights = {name: (raw[name] / weight_total if weight_total else 1.0 / len(names))
               for name in names}
    probabilities = {
        "up": sum(weights[name] * experts[name]["probability_long"] for name in names),
        "down": sum(weights[name] * experts[name]["probability_short"] for name in names),
        "flat": sum(weights[name] * experts[name]["probability_wait"] for name in names),
    }
    expected = sum(weights[name] * experts[name]["expected_return"] for name in names)
    long_votes = sum(weights[name] for name in names if experts[name]["action"] == "LONG")
    short_votes = sum(weights[name] for name in names if experts[name]["action"] == "SHORT")
    action = "WAIT"
    if expected > cost_bps / 10_000 and probabilities["up"] > probabilities["down"] and probabilities["up"] >= 0.48 and long_votes >= 0.60:
        action = "LONG"
    elif expected < -(cost_bps / 10_000) and probabilities["down"] > probabilities["up"] and probabilities["down"] >= 0.48 and short_votes >= 0.60:
        action = "SHORT"
    return {"experts": experts, "probabilities": probabilities, "expected_return": expected,
            "long_votes": long_votes, "short_votes": short_votes,
            "expert_agreement": max(long_votes, short_votes), "expert_weights": weights,
            "action": action}


def predict(bars: list[Bar], cost_bps: float = DEFAULT_COST_BPS,
            btc_bars: list[Bar] | None = None,
            expert_weights: dict[str, float] | None = None) -> dict[str, Any]:
    """Regime-aware three-expert ensemble using only fully matured historical labels."""
    if len(bars) < FEATURE_LOOKBACK + HORIZON_BARS + MIN_TRAINING_SAMPLES:
        return {"ready": False, "reason": "insufficient_history", "bars_available": len(bars)}
    current = _features(bars, len(bars) - 1, btc_bars)
    if current is None:
        return {"ready": False, "reason": "insufficient_features", "bars_available": len(bars)}
    samples = build_samples(bars, cost_bps, btc_bars)
    maturity = timedelta(minutes=TIMEFRAME_MINUTES * HORIZON_BARS)
    training = [sample for sample in samples if sample.time + maturity <= bars[-1].time]
    if len(training) < MIN_TRAINING_SAMPLES:
        return {"ready": False, "reason": "insufficient_matured_labels",
                "bars_available": len(bars), "training_samples": len(training)}

    ensemble = ensemble_prediction(current, training, cost_bps, expert_weights=expert_weights)
    experts = ensemble["experts"]
    probs = ensemble["probabilities"]
    expected = ensemble["expected_return"]
    long_votes = ensemble["long_votes"]
    short_votes = ensemble["short_votes"]
    action = ensemble["action"]

    ema_spread = current[9]
    volatility_regime = "EXPANDING" if current[7] > 1.25 else ("CONTRACTING" if current[7] < 0.80 else "NORMAL")
    trend_regime = "BULLISH" if ema_spread > 0.002 else ("BEARISH" if ema_spread < -0.002 else "RANGE")
    up_returns = [sample.outcome for sample in training if sample.label == "up"]
    down_returns = [sample.outcome for sample in training if sample.label == "down"]
    return {
        "ready": True, "action": action,
        "probability_long": round(probs["up"], 6),
        "probability_short": round(probs["down"], 6),
        "probability_wait": round(probs["flat"], 6),
        "expected_return": round(expected, 8),
        "neighbours": min(MAX_NEIGHBOURS, len(training)),
        "training_samples": len(training), "bars_available": len(bars), "cost_bps": cost_bps,
        "latest_bar": bars[-1].time.isoformat(),
        "median_up_return": statistics.median(up_returns) if up_returns else None,
        "median_down_return": statistics.median(down_returns) if down_returns else None,
        "model_type": "btc_context_regime_aware_three_expert_ensemble" if btc_bars is not None else "regime_aware_three_expert_ensemble",
        "btc_context": {"enabled": btc_bars is not None, "alignment": "exact_closed_4h_open_time", "features": ["btc_return_6x4h", "btc_return_24x4h", "btc_volatility_ratio", "btc_ema_spread", "btc_return_correlation_24x4h", "relative_return_6x4h", "relative_return_24x4h"]} if btc_bars is not None else {"enabled": False},
        "regime": {"trend": trend_regime, "volatility": volatility_regime},
        "expert_votes": {name: value["action"] for name, value in experts.items()},
        "expert_expected_returns": {name: round(value["expected_return"], 8) for name, value in experts.items()},
        "expert_agreement": max(long_votes, short_votes),
        "expert_weights": ensemble["expert_weights"],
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
    thesis = (f"Regime-aware ensemble: {action}; 24h net-of-cost directional estimate "
              f"with {result.get('expert_agreement', 0)}/3 expert agreement; "
              f"regime {result.get('regime', {})}.")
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
        "model_type": result.get("model_type"),
        "btc_context": result.get("btc_context"),
        "paper_learning": result.get("paper_learning"),
        "expert_weights": result.get("expert_weights"),
        "regime": result.get("regime"),
        "expert_votes": result.get("expert_votes"),
        "expert_expected_returns": result.get("expert_expected_returns"),
        "expert_agreement": result.get("expert_agreement"),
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
        "prompt_version": "regime_aware_ensemble_v1", "bars_available": result["bars_available"],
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


def _freshness_status(bars: list[Bar], now: datetime | None = None) -> dict[str, Any] | None:
    """Reject missing or stale 4H candles before producing a market decision."""
    if not bars:
        return {"ready": False, "status": "NO_CANDLES", "bars_available": 0}
    current_time = now or datetime.now(timezone.utc)
    latest_close = bars[-1].time + timedelta(minutes=TIMEFRAME_MINUTES)
    age = current_time - latest_close
    if age > timedelta(hours=6):
        return {
            "ready": False,
            "status": "STALE_4H_DATA",
            "latest_closed_4h_bar": bars[-1].time.isoformat(),
            "data_age_minutes": round(age.total_seconds() / 60),
            "bars_available": len(bars),
        }
    return None


def run_analysis() -> dict[str, Any]:
    from atlas5.backtest import walk_forward_backtest
    db = SupabaseRest(os.getenv("SUPABASE_URL", ""), os.getenv("SUPABASE_SERVICE_ROLE_KEY", ""))
    pairs_raw = os.getenv("ATLAS5_PAIRS") or "XBT/USD,ETH/USD,SOL/USD,SUI/USD,HYPE/USD,NEAR/USD,DOGE/USD,LINK/USD"
    pairs = [p.strip() for p in pairs_raw.split(",") if p.strip()]
    cost_bps = float(os.getenv("ATLAS5_ROUND_TRIP_COST_BPS") or str(DEFAULT_COST_BPS))
    max_bars = int(os.getenv("ATLAS5_RESEARCH_MAX_BARS") or "5000")
    output = {}
    from atlas5.trade_engine import build_trade_plan, walk_forward_trade_backtest
    # Load BTC once; altcoin context is aligned by exact closed-candle timestamp.
    context_bars = _fetch_bars(db, "XBT/USD", max_bars)
    btc_freshness = _freshness_status(context_bars)
    # Learn only from closed positions produced by this model revision. The
    # current decision's cutoff is its next-candle decision time.
    closed_positions = db.read_rows("atlas5_paper_positions", {
        "status": "eq.CLOSED", "model_revision": f"eq.{MODEL_REVISION}",
        "select": "decision_id,side,status,closed_at,realised_net_return",
        "order": "closed_at.desc", "limit": "500",
    })
    decision_ids = sorted({str(row["decision_id"]) for row in closed_positions if row.get("decision_id") is not None})
    learning_decisions = db.read_rows("atlas5_decisions", {
        "id": "in.(" + ",".join(decision_ids) + ")",
        "select": "id,evidence_for,model_revision",
    }) if decision_ids else []
    for pair in pairs:
        bars = _fetch_bars(db, pair, max_bars)
        freshness = _freshness_status(bars)
        if freshness:
            output[pair] = freshness
            continue
        is_btc = pair.split("/")[0] == "XBT"
        if not is_btc and btc_freshness:
            output[pair] = {"ready": False, "status": "STALE_BTC_CONTEXT",
                            "btc_context_status": btc_freshness["status"]}
            continue
        btc_context = context_bars if not is_btc else None
        current_features = _features(bars, len(bars) - 1, btc_context) if bars else None
        if current_features is not None:
            trend = "BULLISH" if current_features[9] > 0.002 else ("BEARISH" if current_features[9] < -0.002 else "RANGE")
            volatility = "EXPANDING" if current_features[7] > 1.25 else ("CONTRACTING" if current_features[7] < 0.80 else "NORMAL")
            decision_cutoff = bars[-1].time + timedelta(minutes=TIMEFRAME_MINUTES)
            learning = derive_paper_expert_weights(
                closed_positions, learning_decisions,
                {"trend": trend, "volatility": volatility}, decision_cutoff,
            )
            result = predict(bars, cost_bps, btc_context, learning["weights"])
            result["paper_learning"] = learning
        else:
            result = predict(bars, cost_bps, btc_context)
        if result.get("ready"):
            if result["action"] in {"LONG", "SHORT"}:
                plan = build_trade_plan(bars, result["action"], cost_bps)
                result["trade_plan"] = plan
                if not plan.get("ready"):
                    result["action"] = "WAIT"
                    result["trade_plan_rejection"] = plan.get("reason", "plan_not_valid")
            else:
                result["trade_plan"] = {"ready": False, "reason": "directional_edge_not_established"}
            result["walk_forward"] = walk_forward_backtest(bars, cost_bps, stride_bars=24, btc_bars=btc_context)
            result["trade_backtest"] = walk_forward_trade_backtest(bars, cost_bps, stride_bars=48, btc_bars=btc_context)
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
