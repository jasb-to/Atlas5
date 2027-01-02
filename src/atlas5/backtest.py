"""Rolling-origin, no-lookahead backtest for the empirical analogue model."""
from __future__ import annotations

import math
import statistics
import heapq
from datetime import timedelta
from typing import Any

from atlas5.research import (
    DEFAULT_COST_BPS, HORIZON_BARS, MAX_NEIGHBOURS, MIN_TRAINING_SAMPLES,
    TIMEFRAME_MINUTES, Bar, _distance, build_samples,
)

def walk_forward_backtest(bars: list[Bar], cost_bps: float = DEFAULT_COST_BPS,
                          stride_bars: int = HORIZON_BARS) -> dict[str, Any]:
    """Evaluate the exact three-expert ensemble with purged chronological labels."""
    from atlas5.research import _features, ensemble_prediction
    samples = build_samples(bars, cost_bps)
    maturity = timedelta(minutes=TIMEFRAME_MINUTES * HORIZON_BARS)
    cost = cost_bps / 10_000
    tested = []
    expert_results = {
        name: {"trades": 0, "net_returns": [], "correct": 0}
        for name in ("trend", "momentum", "mean_reversion")
    }
    regime_results: dict[str, dict[str, dict[str, Any]]] = {}
    for test in samples[::max(1, stride_bars)]:
        # Labels must have fully matured before the test candle closes.
        training = [sample for sample in samples if sample.time + maturity <= test.time]
        if len(training) < MIN_TRAINING_SAMPLES:
            continue
        result = ensemble_prediction(test.features, training, cost_bps)
        action = result["action"]
        net = test.outcome - cost if action == "LONG" else (-test.outcome - cost if action == "SHORT" else 0.0)
        trend_regime = "BULLISH" if test.features[9] > 0.002 else ("BEARISH" if test.features[9] < -0.002 else "RANGE")
        volatility_regime = "EXPANDING" if test.features[7] > 1.25 else ("CONTRACTING" if test.features[7] < 0.80 else "NORMAL")
        regime_key = f"{trend_regime}_{volatility_regime}"
        tested.append({"time": test.time, "action": action, "net": net, "benchmark": test.outcome,
                       "regime": regime_key})
        regime_results.setdefault(regime_key, {
            name: {"trades": 0, "net_returns": [], "correct": 0}
            for name in ("trend", "momentum", "mean_reversion")
        })
        for name, expert in result["experts"].items():
            expert_action = expert["action"]
            if expert_action == "WAIT":
                continue
            expert_net = test.outcome - cost if expert_action == "LONG" else (-test.outcome - cost)
            expert_results[name]["trades"] += 1
            expert_results[name]["net_returns"].append(expert_net)
            expert_results[name]["correct"] += int(expert_net > 0)
            regime_results[regime_key][name]["trades"] += 1
            regime_results[regime_key][name]["net_returns"].append(expert_net)
            regime_results[regime_key][name]["correct"] += int(expert_net > 0)

    trades = [row for row in tested if row["action"] != "WAIT"]
    returns = [row["net"] for row in trades]
    equity = peak = 1.0
    drawdown = 0.0
    for value in returns:
        equity *= 1 + value
        peak = max(peak, equity)
        drawdown = max(drawdown, (peak - equity) / peak)
    wins = sum(value for value in returns if value > 0)
    losses = abs(sum(value for value in returns if value < 0))
    benchmark_equity = math.prod(1 + row["benchmark"] for row in tested) if tested else 1.0
    expert_metrics = {}
    for name, metrics in expert_results.items():
        values = metrics["net_returns"]
        expert_metrics[name] = {
            "trades": metrics["trades"],
            "average_net_return": round(statistics.fmean(values), 6) if values else None,
            "win_rate": round(metrics["correct"] / len(values), 4) if values else None,
            "total_net_return": round(math.prod(1 + value for value in values) - 1, 6) if values else None,
        }
    regime_metrics = {}
    for regime, experts in regime_results.items():
        regime_metrics[regime] = {}
        for name, metrics in experts.items():
            values = metrics["net_returns"]
            regime_metrics[regime][name] = {
                "trades": metrics["trades"],
                "average_net_return": round(statistics.fmean(values), 6) if values else None,
                "win_rate": round(metrics["correct"] / len(values), 4) if values else None,
            }
    return {
        "model_type": "regime_aware_three_expert_ensemble",
        "out_of_sample_predictions": len(tested), "trades": len(trades),
        "win_rate": round(sum(value > 0 for value in returns) / len(returns), 4) if returns else None,
        "average_net_return": round(statistics.fmean(returns), 6) if returns else None,
        "compounded_net_return": round(equity - 1, 6),
        "max_drawdown": round(drawdown, 6),
        "profit_factor": round(wins / losses, 4) if losses else (None if not wins else "infinite"),
        "benchmark_buy_hold_return": round(benchmark_equity - 1, 6),
        "expert_oos": expert_metrics,
        "expert_oos_by_regime": regime_metrics,
        "test_start": tested[0]["time"].isoformat() if tested else None,
        "test_end": tested[-1]["time"].isoformat() if tested else None,
        "stride_bars": max(1, stride_bars),
    }
