"""Causal 1H early-opportunity intelligence.

This layer is advisory only: it identifies developing directional conditions before
the slower 4H model confirms them. Forward prices are used only to label matured
historical examples, never as live features.
"""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

COST_BPS_DEFAULT = 60.0
LOOKBACK = 48
HORIZON = 12
MIN_SAMPLES = 40
MAX_NEIGHBOURS = 35


@dataclass(frozen=True)
class HourBar:
    time: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass(frozen=True)
class OpportunitySample:
    time: datetime
    features: tuple[float, ...]
    outcome: float
    label: str


def _ema(values: list[float], period: int) -> float:
    alpha = 2.0 / (period + 1)
    result = values[0]
    for value in values[1:]:
        result = alpha * value + (1 - alpha) * result
    return result


def opportunity_features(bars: list[HourBar], end: int) -> tuple[float, ...] | None:
    """Features from completed 1H bars only; no future candle is read."""
    if end < LOOKBACK - 1:
        return None
    window = bars[end - LOOKBACK + 1:end + 1]
    closes = [b.close for b in window]
    returns = [closes[i] / closes[i - 1] - 1 for i in range(1, len(closes))]
    vol = statistics.pstdev(returns[-24:]) if len(returns) >= 2 else 0.0
    vol_short = statistics.pstdev(returns[-6:]) if len(returns) >= 2 else 0.0
    highs = [b.high for b in window[-24:]]
    lows = [b.low for b in window[-24:]]
    span = max(highs) - min(lows)
    range_position = (closes[-1] - min(lows)) / span if span > 0 else 0.5
    volume_base = statistics.fmean(b.volume for b in window[-24:])
    volume_ratio = window[-1].volume / volume_base if volume_base > 0 else 1.0
    return (
        closes[-1] / closes[-2] - 1,
        closes[-1] / closes[-4] - 1,
        closes[-1] / closes[-7] - 1,
        closes[-1] / closes[-13] - 1,
        closes[-1] / closes[-25] - 1,
        closes[-1] / _ema(closes, 8) - 1,
        _ema(closes, 8) / _ema(closes, 21) - 1,
        vol_short,
        vol,
        vol_short / max(vol, 1e-9),
        range_position,
        math.log(max(volume_ratio, 1e-9)),
    )


def build_opportunity_samples(
    bars: list[HourBar], cost_bps: float = COST_BPS_DEFAULT
) -> list[OpportunitySample]:
    """Build 12-hour labels only after their entire forward horizon has matured."""
    cost = cost_bps / 10_000
    samples: list[OpportunitySample] = []
    for i in range(LOOKBACK - 1, len(bars) - HORIZON):
        features = opportunity_features(bars, i)
        if features is None:
            continue
        outcome = bars[i + HORIZON].close / bars[i].close - 1
        label = "up" if outcome > cost else "down" if outcome < -cost else "flat"
        samples.append(OpportunitySample(bars[i].time, features, outcome, label))
    return samples


def _distance(a: tuple[float, ...], b: tuple[float, ...], scales: tuple[float, ...]) -> float:
    return math.sqrt(sum(((x - y) / scale) ** 2 for x, y, scale in zip(a, b, scales)))


def assess_early_opportunity(
    bars: list[HourBar], cost_bps: float = COST_BPS_DEFAULT
) -> dict[str, Any]:
    """Return an early directional watch, not an executable trade instruction."""
    current = opportunity_features(bars, len(bars) - 1) if bars else None
    if current is None:
        return {"ready": False, "status": "INSUFFICIENT_HISTORY",
                "bars_available": len(bars)}
    samples = build_opportunity_samples(bars, cost_bps)
    # Exclude any label whose 12-hour outcome would not yet be fully known.
    cutoff = bars[-1].time
    maturity = timedelta(hours=HORIZON)
    training = [s for s in samples if s.time + maturity <= cutoff]
    if len(training) < MIN_SAMPLES:
        return {"ready": False, "status": "INSUFFICIENT_MATURED_LABELS",
                "training_samples": len(training), "bars_available": len(bars)}
    dimensions = list(zip(*(s.features for s in training)))
    scales = tuple(max(statistics.pstdev(values), 1e-6) for values in dimensions)
    ranked = sorted(
        ((_distance(current, sample.features, scales), sample) for sample in training),
        key=lambda item: (item[0], item[1].time),
    )[:min(MAX_NEIGHBOURS, len(training))]
    votes = {"up": 0.0, "down": 0.0, "flat": 0.0}
    weighted_return = 0.0
    total = 0.0
    for distance, sample in ranked:
        weight = 1.0 / max(distance, 0.05)
        votes[sample.label] += weight
        weighted_return += sample.outcome * weight
        total += weight
    probabilities = {key: value / total for key, value in votes.items()}
    expected = weighted_return / total
    # Advisory thresholds deliberately looser than 4H trade promotion gates.
    direction = "LONG" if probabilities["up"] >= 0.48 and probabilities["up"] > probabilities["down"] and expected > cost_bps / 10_000 else (
        "SHORT" if probabilities["down"] >= 0.48 and probabilities["down"] > probabilities["up"] and expected < -cost_bps / 10_000 else "NONE"
    )
    strength = max(probabilities["up"], probabilities["down"])
    return {
        "ready": True,
        "status": "EARLY_WATCH" if direction != "NONE" else "NO_EARLY_EDGE",
        "direction": direction,
        "probability_long": round(probabilities["up"], 6),
        "probability_short": round(probabilities["down"], 6),
        "probability_flat": round(probabilities["flat"], 6),
        "expected_return_12h": round(expected, 8),
        "cost_bps_round_trip": cost_bps,
        "training_samples": len(training),
        "neighbours": len(ranked),
        "latest_closed_1h_bar": bars[-1].time.isoformat(),
        "advisory_only": True,
        "execution_allowed": False,
    }
