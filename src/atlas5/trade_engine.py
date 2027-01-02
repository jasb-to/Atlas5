"""Empirical trade planning and adaptive position management.

All levels are derived from closed OHLC candles and matured historical analogue
paths. This module is research/paper-trading only; it never submits orders.
"""
from __future__ import annotations

import math
import statistics
from typing import Any, Sequence

def _atr(bars: Sequence[Any], period: int = 14) -> float:
    if len(bars) < period + 1:
        return 0.0
    ranges = []
    for i in range(len(bars) - period, len(bars)):
        previous = bars[i - 1].close
        ranges.append(max(bars[i].high - bars[i].low,
                          abs(bars[i].high - previous),
                          abs(bars[i].low - previous)))
    return statistics.fmean(ranges)

def _ema(values: Sequence[float], period: int) -> float:
    if not values:
        return 0.0
    alpha = 2 / (period + 1)
    result = values[0]
    for value in values[1:]:
        result = alpha * value + (1 - alpha) * result
    return result

def _features(bars: Sequence[Any], end: int) -> tuple[float, ...] | None:
    """Use the exact causal feature representation used by the decision model."""
    from atlas5.research import _features as research_features
    return research_features(list(bars), end)


def _distance(a: tuple[float, ...], b: tuple[float, ...], scales: tuple[float, ...]) -> float:
    return math.sqrt(sum(((x-y)/scale)**2 for x,y,scale in zip(a,b,scales)))

def _barrier_result(path: Sequence[Any], entry: float, side: str,
                    stop_pct: float, target_pct: float) -> tuple[str, float]:
    """Conservative OHLC path: if stop and target share a candle, stop wins."""
    for bar in path:
        if side == "LONG":
            stop_hit = bar.low <= entry * (1 - stop_pct)
            target_hit = bar.high >= entry * (1 + target_pct)
        else:
            stop_hit = bar.high >= entry * (1 + stop_pct)
            target_hit = bar.low <= entry * (1 - target_pct)
        if stop_hit:
            return "STOP", -stop_pct
        if target_hit:
            return "TARGET", target_pct
    if not path:
        return "TIME", 0.0
    final = path[-1].close / entry - 1
    return "TIME", final if side == "LONG" else -final

def build_trade_plan(bars: Sequence[Any], side: str, cost_bps: float = 60.0,
                     horizon_bars: int = 6, min_analogue_count: int = 40) -> dict[str, Any]:
    """Build an entry/stop/target plan only when historical path evidence supports it."""
    if side not in {"LONG", "SHORT"}:
        return {"ready": False, "reason": "no_directional_signal"}
    if len(bars) < 47 + horizon_bars + min_analogue_count:
        return {"ready": False, "reason": "insufficient_path_history"}
    current = _features(bars, len(bars)-1)
    if current is None:
        return {"ready": False, "reason": "insufficient_features"}
    # Only historical states whose full forward path is already visible are eligible.
    candidates = []
    from atlas5.research import _series_contiguous
    for index in range(99, len(bars) - horizon_bars):
        features = _features(bars, index)
        if features is not None and _series_contiguous(list(bars), index, index + horizon_bars):
            candidates.append((index, features))
    if len(candidates) < min_analogue_count:
        return {"ready": False, "reason": "insufficient_matured_analogues"}
    scales = tuple(max(statistics.pstdev([item[1][j] for item in candidates]), 1e-6)
                   for j in range(len(current)))
    ranked = sorted(candidates, key=lambda item: (_distance(current, item[1], scales), item[0]))[:min(60, len(candidates))]
    entry = bars[-1].close
    atr = _atr(bars)
    if atr <= 0:
        return {"ready": False, "reason": "invalid_atr"}
    recent = bars[-12:]
    if side == "LONG":
        structure_stop = min(bar.low for bar in recent) - 0.12 * atr
        stop = min(structure_stop, entry - 0.8 * atr)
        risk_pct = (entry - stop) / entry
    else:
        structure_stop = max(bar.high for bar in recent) + 0.12 * atr
        stop = max(structure_stop, entry + 0.8 * atr)
        risk_pct = (stop - entry) / entry
    if risk_pct <= 0 or risk_pct > (2.75 * atr / entry):
        return {"ready": False, "reason": "structural_stop_too_wide"}
    cost = cost_bps / 10000
    analogue_paths = [(index, bars[index+1:index+1+horizon_bars]) for index, _ in ranked]
    favorable = []
    for index, path in analogue_paths:
        sample_entry = bars[index].close
        if side == "LONG":
            excursion = max((bar.high / sample_entry - 1) for bar in path)
        else:
            excursion = max((1 - bar.low / sample_entry) for bar in path)
        if excursion > cost:
            favorable.append(excursion)
    if len(favorable) < min_analogue_count // 2:
        return {"ready": False, "reason": "insufficient_favourable_path_evidence"}
    # Candidate targets are empirical excursion quantiles, not fixed R multiples.
    ordered = sorted(favorable)
    target_candidates = sorted({ordered[min(len(ordered)-1, int((len(ordered)-1)*q))]
                                 for q in (0.30, 0.40, 0.50, 0.60)})
    scored = []
    for target_pct in target_candidates:
        if target_pct <= cost * 1.5 or target_pct >= 0.15:
            continue
        outcomes = [_barrier_result(path, bars[index].close, side, risk_pct, target_pct)
                    for index, path in analogue_paths]
        target_n = sum(outcome[0] == "TARGET" for outcome in outcomes)
        stop_n = sum(outcome[0] == "STOP" for outcome in outcomes)
        timeout_n = len(outcomes) - target_n - stop_n
        target_prob = target_n / len(outcomes)
        stop_prob = stop_n / len(outcomes)
        expected_net = statistics.fmean(value - cost for _, value in outcomes)
        scored.append((expected_net, target_prob, target_pct, stop_prob, timeout_n/len(outcomes)))
    if not scored:
        return {"ready": False, "reason": "no_cost_viable_target"}
    best = max(scored, key=lambda row: (row[0], row[1], -row[2]))
    expected_net, target_prob, target_pct, stop_prob, timeout_prob = best
    # Refuse weak targets even if a small sample's average happens to look positive.
    if expected_net <= 0 or target_prob < 0.40 or target_prob <= stop_prob:
        return {"ready": False, "reason": "target_hit_rate_or_expectancy_too_weak",
                "analogue_count": len(analogue_paths), "target_hit_probability": round(target_prob, 4),
                "stop_first_probability": round(stop_prob, 4), "expected_net_return": round(expected_net, 6)}
    target = entry * (1 + target_pct) if side == "LONG" else entry * (1 - target_pct)
    # A second, further target is informational and only shown if its own empirical
    # reach rate is material; it is not required for a trade to qualify.
    farther = [value for value in target_candidates if value > target_pct]
    target2 = None
    target2_prob = None
    if farther:
        candidate2 = min(farther)
        results2 = [_barrier_result(path, bars[index].close, side, risk_pct, candidate2)
                     for index, path in analogue_paths]
        p2 = sum(x[0] == "TARGET" for x in results2) / len(results2)
        if p2 >= 0.25:
            target2 = entry * (1 + candidate2) if side == "LONG" else entry * (1 - candidate2)
            target2_prob = round(p2, 4)
    return {
        "ready": True, "side": side, "entry": round(entry, 10),
        "entry_type": "next_candle_market_if_price_is_not_worse",
        "stop": round(stop, 10), "target1": round(target, 10),
        "target2": round(target2, 10) if target2 is not None else None,
        "risk_pct": round(risk_pct, 6), "target1_gross_pct": round(target_pct, 6),
        "target1_hit_probability": round(target_prob, 4),
        "target2_hit_probability": target2_prob,
        "stop_first_probability": round(stop_prob, 4),
        "timeout_probability": round(timeout_prob, 4),
        "expected_net_return": round(expected_net, 6),
        "expected_net_r": round(expected_net / risk_pct, 4),
        "round_trip_cost_bps": cost_bps, "analogue_count": len(analogue_paths),
        "holding_horizon_bars": horizon_bars, "atr": round(atr, 10),
        "invalidation": "Exit when traded price reaches the protective stop; a same-candle stop/target collision is scored stop-first.",
        "expiry": ("Cancel if the next four-hour open is more than 0.25 ATR above entry." if side == "LONG"
                   else "Cancel if the next four-hour open is more than 0.25 ATR below entry."),
        "method": "matured_nearest_state_OHLC_barrier_quantiles_v1",
    }

def manage_open_trade(bars: Sequence[Any], side: str, entry: float, stop: float,
                      target1: float, target2: float | None = None,
                      peak_price: float | None = None,
                      partial_taken: bool = False) -> dict[str, Any]:
    """Reassess a paper position after each closed candle; never widens its stop."""
    if side not in {"LONG", "SHORT"} or len(bars) < 20:
        return {"action": "WAIT", "reason": "insufficient_management_history"}
    from atlas5.research import _series_contiguous
    recent_window = list(bars[-20:])
    if not _series_contiguous(recent_window, 0, len(recent_window) - 1):
        return {"action": "WAIT", "reason": "gapped_management_history"}
    last = bars[-1]
    closes = [bar.close for bar in bars]
    # Use only candles before the current one to calculate the stop tested
    # against the current candle. This avoids same-candle high/low lookahead.
    atr = _atr(bars[:-1])
    prior = bars[-7:-1]
    if side == "LONG":
        peak = max(peak_price or entry, max(bar.high for bar in prior))
        structural_trail = min(bar.low for bar in prior[-5:]) - 0.12 * atr
        trailing = max(stop, structural_trail)
        ema_fast, ema_slow = _ema(closes[-12:], 5), _ema(closes[-20:], 12)
        reversal = closes[-1] < ema_fast and ema_fast < ema_slow and closes[-1] < closes[-3]
        stopped = last.low <= trailing
        target_hit = last.high >= target1
    else:
        peak = min(peak_price or entry, min(bar.low for bar in prior))
        structural_trail = max(bar.high for bar in prior[-5:]) + 0.12 * atr
        trailing = min(stop, structural_trail)
        ema_fast, ema_slow = _ema(closes[-12:], 5), _ema(closes[-20:], 12)
        reversal = closes[-1] > ema_fast and ema_fast > ema_slow and closes[-1] > closes[-3]
        stopped = last.high >= trailing
        target_hit = last.low <= target1
    if stopped:
        return {"action": "EXIT", "reason": "protective_or_trailing_stop_touched",
                "stop": round(trailing, 10), "peak_price": round(peak, 10)}
    target2_hit = (target2 is not None and
                   (last.high >= target2 if side == "LONG" else last.low <= target2))
    if partial_taken and target2_hit:
        return {"action": "EXIT", "reason": "empirical_second_target_reached",
                "exit_price": target2, "stop": round(trailing, 10),
                "peak_price": round(peak, 10)}
    if reversal:
        return {"action": "EXIT", "reason": "closed_candle_reversal_confirmed",
                "stop": round(trailing, 10), "peak_price": round(peak, 10)}
    if target_hit and not partial_taken:
        updated_peak = max(peak, last.high) if side == "LONG" else min(peak, last.low)
        updated_structure = min(bar.low for bar in bars[-5:]) - 0.12 * atr if side == "LONG" else max(bar.high for bar in bars[-5:]) + 0.12 * atr
        updated_trail = max(trailing, updated_structure) if side == "LONG" else min(trailing, updated_structure)
        return {"action": "TAKE_PARTIAL", "fraction": 0.5,
                "reason": "empirical_first_target_reached",
                "stop": round(updated_trail, 10), "peak_price": round(updated_peak, 10),
                "next_target": target2}
    updated_peak = max(peak, last.high) if side == "LONG" else min(peak, last.low)
    updated_structure = min(bar.low for bar in bars[-5:]) - 0.12 * atr if side == "LONG" else max(bar.high for bar in bars[-5:]) + 0.12 * atr
    updated_trail = max(trailing, updated_structure) if side == "LONG" else min(trailing, updated_structure)
    if target_hit and target2 is not None:
        beyond = last.close > target1 if side == "LONG" else last.close < target1
        if beyond:
            return {"action": "MANAGE", "reason": "momentum_holds_extend_to_second_target",
                    "stop": round(updated_trail, 10), "peak_price": round(updated_peak, 10),
                    "active_target": target2}
    return {"action": "MANAGE", "reason": "trend_not_invalidated",
            "stop": round(updated_trail, 10), "peak_price": round(updated_peak, 10),
            "active_target": target2 if partial_taken and target2 is not None else target1}


def _return_stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"trades": 0, "win_rate": None, "average_net_return": None,
                "compounded_net_return": 0.0, "max_drawdown": 0.0,
                "profit_factor": None}
    equity = peak = 1.0
    drawdown = 0.0
    for value in values:
        equity *= 1 + value
        peak = max(peak, equity)
        drawdown = max(drawdown, (peak-equity)/peak)
    gains = sum(v for v in values if v > 0)
    losses = abs(sum(v for v in values if v < 0))
    return {"trades": len(values),
            "win_rate": round(sum(v > 0 for v in values)/len(values), 4),
            "average_net_return": round(statistics.fmean(values), 6),
            "compounded_net_return": round(equity-1, 6),
            "max_drawdown": round(drawdown, 6),
            "profit_factor": round(gains/losses, 4) if losses else (None if not gains else "infinite")}


def simulate_managed_trade(history: Sequence[Any], future: Sequence[Any],
                           plan: dict[str, Any], cost_bps: float = 60.0) -> dict[str, Any]:
    """Simulate a next-candle entry and adaptive exits using only closed OHLC bars."""
    if not future or not plan.get("ready"):
        return {"filled": False, "reason": "missing_future_or_plan"}
    from atlas5.research import _series_contiguous
    combined = list(history) + list(future)
    if not history or not _series_contiguous(combined, len(history) - 1, len(combined) - 1):
        return {"filled": False, "reason": "gapped_future_path"}
    side = plan["side"]
    reference = float(plan["entry"])
    fill = float(future[0].open)
    atr = float(plan["atr"])
    adverse_gap = (fill-reference) if side == "LONG" else (reference-fill)
    if adverse_gap > 0.25 * atr:
        return {"filled": False, "reason": "entry_gap_exceeded"}
    risk_pct = float(plan["risk_pct"])
    target_pct = float(plan["target1_gross_pct"])
    stop = fill*(1-risk_pct) if side == "LONG" else fill*(1+risk_pct)
    initial_stop = stop
    target1 = fill*(1+target_pct) if side == "LONG" else fill*(1-target_pct)
    target2 = None
    if plan.get("target2") is not None:
        target2_pct = abs(float(plan["target2"])/reference-1)
        target2 = fill*(1+target2_pct) if side == "LONG" else fill*(1-target2_pct)
    partial_taken = False
    partial_fraction = 0.5
    partial_return = 0.0
    peak = fill
    exit_price = float(future[-1].close)
    exit_reason = "horizon_expiry"
    held = 0
    for offset, bar in enumerate(future):
        prefix = list(history) + list(future[:offset+1])
        managed = manage_open_trade(prefix, side, fill, stop, target1, target2,
                                    peak_price=peak, partial_taken=partial_taken)
        held = offset + 1
        if managed["action"] == "EXIT":
            exit_reason = managed["reason"]
            if managed["reason"] == "protective_or_trailing_stop_touched":
                stop_level = float(managed["stop"])
                gapped = (bar.open <= stop_level if side == "LONG" else bar.open >= stop_level)
                exit_price = float(bar.open if gapped else stop_level)
            else:
                exit_price = float(managed.get("exit_price") or bar.close)
            break
        stop = float(managed.get("stop", stop))
        peak = float(managed.get("peak_price", peak))
        if managed["action"] == "TAKE_PARTIAL":
            partial_taken = True
            partial_return = (target1/fill-1) if side == "LONG" else (fill/target1-1)
            exit_reason = "partial_then_dynamic_management"
        if offset == len(future)-1:
            exit_price = float(bar.close)
    remaining_return = (exit_price/fill-1) if side == "LONG" else (fill/exit_price-1)
    gross = (partial_fraction*partial_return + (1-partial_fraction)*remaining_return
             if partial_taken else remaining_return)
    net = gross - cost_bps/10000
    # Comparators use identical entry, horizon, and cost assumptions.
    fixed_exit = None
    fixed_reason = "horizon_expiry"
    for bar in future:
        stop_hit = bar.low <= initial_stop if side == "LONG" else bar.high >= initial_stop
        target_hit = bar.high >= target1 if side == "LONG" else bar.low <= target1
        if stop_hit:
            gapped = (bar.open <= initial_stop if side == "LONG" else bar.open >= initial_stop)
            fixed_exit, fixed_reason = (float(bar.open) if gapped else initial_stop), "stop"
            break
        if target_hit:
            fixed_exit, fixed_reason = target1, "target1"
            break
    if fixed_exit is None:
        fixed_exit = float(future[-1].close)
    fixed_gross = (fixed_exit/fill-1) if side == "LONG" else (fill/fixed_exit-1)
    hold_gross = (future[-1].close/fill-1) if side == "LONG" else (fill/future[-1].close-1)
    return {"filled": True, "side": side, "entry": fill, "exit": exit_price,
            "gross_return": gross, "net_return": net,
            "fixed_target_net_return": fixed_gross-cost_bps/10000,
            "hold_net_return": hold_gross-cost_bps/10000,
            "exit_reason": exit_reason, "fixed_exit_reason": fixed_reason,
            "bars_held": held, "partial_taken": partial_taken}


def walk_forward_trade_backtest(bars: Sequence[Any], cost_bps: float = 60.0,
                                stride_bars: int = 48,
                                btc_bars: Sequence[Any] | None = None) -> dict[str, Any]:
    """Untouched rolling-origin trade test; each plan sees history only up to its signal bar."""
    from atlas5.research import predict
    start = 47 + 6 + 40
    dynamic, fixed, hold = [], [], []
    reasons: dict[str, int] = {}
    for index in range(start, len(bars)-6, max(1, stride_bars)):
        history = bars[:index+1]
        forecast = predict(history, cost_bps, btc_bars)
        if not forecast.get("ready") or forecast["action"] not in {"LONG", "SHORT"}:
            continue
        plan = build_trade_plan(history, forecast["action"], cost_bps)
        if not plan.get("ready"):
            continue
        result = simulate_managed_trade(history, bars[index+1:index+7], plan, cost_bps)
        if not result.get("filled"):
            reasons[result.get("reason", "not_filled")] = reasons.get(result.get("reason", "not_filled"), 0)+1
            continue
        dynamic.append(result["net_return"])
        fixed.append(result["fixed_target_net_return"])
        hold.append(result["hold_net_return"])
    return {"method": "rolling_origin_dynamic_ohlc_v1", "stride_bars": stride_bars,
            "dynamic_exit": _return_stats(dynamic),
            "fixed_target": _return_stats(fixed),
            "hold_to_horizon": _return_stats(hold),
            "entry_rejections": reasons}
