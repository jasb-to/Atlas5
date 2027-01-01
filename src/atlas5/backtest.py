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
    """Each test prediction trains only on labels matured before that test time."""
    samples = build_samples(bars, cost_bps)
    maturity = timedelta(minutes=TIMEFRAME_MINUTES * HORIZON_BARS)
    cost = cost_bps / 10_000
    tested = []
    for index in range(0, len(samples), max(1, stride_bars)):
        test = samples[index]
        training = [s for s in samples if s.time + maturity <= test.time]
        if len(training) < MIN_TRAINING_SAMPLES:
            continue
        dimensions = list(zip(*(s.features for s in training)))
        scales = tuple(max(statistics.pstdev(d), 1e-6) for d in dimensions)
        nearest = heapq.nsmallest(
            MAX_NEIGHBOURS,
            ((_distance(test.features, s.features, scales), s) for s in training),
            key=lambda pair: (pair[0], pair[1].time),
        )
        weighted = {"up": 0.0, "down": 0.0, "flat": 0.0}
        outcomes = []
        for distance, sample in nearest:
            weight = 1 / max(distance, 0.05)
            weighted[sample.label] += weight
            outcomes.append((sample.outcome, weight))
        total = sum(weighted.values())
        probs = {key: value / total for key, value in weighted.items()}
        expected = sum(value * weight for value, weight in outcomes) / sum(w for _, w in outcomes)
        action = "WAIT"
        if expected > cost and probs["up"] > probs["down"] and probs["up"] >= 0.48:
            action = "LONG"
        elif expected < -cost and probs["down"] > probs["up"] and probs["down"] >= 0.48:
            action = "SHORT"
        net = test.outcome - cost if action == "LONG" else (-test.outcome - cost if action == "SHORT" else 0.0)
        tested.append({"time": test.time, "action": action, "net": net, "benchmark": test.outcome})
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
    return {
        "out_of_sample_predictions": len(tested), "trades": len(trades),
        "win_rate": round(sum(value > 0 for value in returns) / len(returns), 4) if returns else None,
        "average_net_return": round(statistics.fmean(returns), 6) if returns else None,
        "compounded_net_return": round(equity - 1, 6),
        "max_drawdown": round(drawdown, 6),
        "profit_factor": round(wins / losses, 4) if losses else (None if not wins else "infinite"),
        "benchmark_buy_hold_return": round(benchmark_equity - 1, 6),
        "test_start": tested[0]["time"].isoformat() if tested else None,
        "test_end": tested[-1]["time"].isoformat() if tested else None,
    }
