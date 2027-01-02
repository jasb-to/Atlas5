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


def _hourly_contiguous(bars: list[HourBar], start: int, end: int) -> bool:
    """Reject windows that bridge missing hourly candles."""
    return all(
        bars[i].time - bars[i - 1].time == timedelta(hours=1)
        for i in range(start + 1, end + 1)
    )


def opportunity_features(bars: list[HourBar], end: int) -> tuple[float, ...] | None:
    """Features from completed, consecutive 1H bars only; no future candle is read."""
    if end < LOOKBACK - 1:
        return None
    start = end - LOOKBACK + 1
    if not _hourly_contiguous(bars, start, end):
        return None
    window = bars[start:end + 1]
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


def classify_forward_opportunity(
    bars: list[HourBar], index: int, cost_bps: float = COST_BPS_DEFAULT
) -> dict[str, Any] | None:
    """Classify the next 12 consecutive hours using the evaluator's barrier definition."""
    if index + HORIZON >= len(bars):
        return None
    path = bars[index + 1:index + HORIZON + 1]
    if len(path) != HORIZON or not _hourly_contiguous(bars, index, index + HORIZON):
        return None
    prior = bars[max(0, index - 24):index + 1]
    closes = [bar.close for bar in prior]
    returns = [closes[j] / closes[j - 1] - 1 for j in range(1, len(closes))]
    realised_vol = statistics.pstdev(returns) if len(returns) > 1 else 0.0
    threshold = max(0.012, 2 * cost_bps / 10_000,
                    1.5 * realised_vol * math.sqrt(HORIZON))
    start_price = bars[index].close
    up_excursion = max(bar.high for bar in path) / start_price - 1
    down_excursion = 1 - min(bar.low for bar in path) / start_price
    if up_excursion >= threshold and up_excursion >= down_excursion * 1.2:
        direction = "LONG"
        hit_hours = next(j + 1 for j, bar in enumerate(path)
                         if bar.high / start_price - 1 >= threshold)
    elif down_excursion >= threshold and down_excursion >= up_excursion * 1.2:
        direction = "SHORT"
        hit_hours = next(j + 1 for j, bar in enumerate(path)
                         if 1 - bar.low / start_price >= threshold)
    else:
        direction = "NONE"
        hit_hours = None
    close_return = path[-1].close / start_price - 1
    return {
        "direction": direction,
        "hit_hours": hit_hours,
        "label": {"LONG": "up", "SHORT": "down", "NONE": "flat"}[direction],
        "threshold": threshold,
        "up_excursion": up_excursion,
        "down_excursion": down_excursion,
        "excursion": max(up_excursion, down_excursion),
        "outcome": close_return,
    }


def build_opportunity_samples(
    bars: list[HourBar], cost_bps: float = COST_BPS_DEFAULT
) -> list[OpportunitySample]:
    """Build 12-hour labels only after their entire forward horizon has matured."""
    cost = cost_bps / 10_000
    samples: list[OpportunitySample] = []
    for i in range(LOOKBACK - 1, len(bars) - HORIZON):
        features = opportunity_features(bars, i)
        # Both the feature window and its forward label must represent real,
        # consecutive hourly intervals; never treat sparse rows as elapsed hours.
        if features is None or not _hourly_contiguous(bars, i, i + HORIZON):
            continue
        opportunity = classify_forward_opportunity(bars, i, cost_bps)
        if opportunity is None:
            continue
        # Classification and evaluation now share the same volatility-adjusted
        # excursion barrier; the close-to-close return remains the tradability filter.
        outcome = float(opportunity["outcome"])
        samples.append(OpportunitySample(bars[i].time, features, outcome,
                                         str(opportunity["label"])))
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


def run_early_warning() -> dict[str, Any]:
    """Fetch closed Kraken 1H candles and persist advisory-only observations."""
    import json
    import os
    import urllib.parse
    import urllib.request
    from datetime import timezone
    from atlas5.market_data import DataError, SupabaseRest

    db = SupabaseRest(os.getenv("SUPABASE_URL", ""), os.getenv("SUPABASE_SERVICE_ROLE_KEY", ""))
    pairs_raw = os.getenv("ATLAS5_PAIRS") or "XBT/USD,ETH/USD,SOL/USD,SUI/USD,HYPE/USD,NEAR/USD,DOGE/USD,LINK/USD"
    pairs = [pair.strip() for pair in pairs_raw.split(",") if pair.strip()]
    cost_bps = float(os.getenv("ATLAS5_ROUND_TRIP_COST_BPS") or str(COST_BPS_DEFAULT))
    output: dict[str, Any] = {}
    for pair in pairs:
        query = urllib.parse.urlencode({
            "venue": "eq.kraken", "pair": f"eq.{pair}",
            "interval_minutes": "eq.60",
            "select": "open_time,open,high,low,close,volume",
            "order": "open_time.desc", "limit": "5000",
        })
        request = urllib.request.Request(f"{db.base}/market_candles?{query}", headers={
            "apikey": db.key, "Authorization": f"Bearer {db.key}",
        })
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                rows = json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            raise DataError(f"Could not read 1H early-warning bars for {pair}: {exc}") from exc
        if not isinstance(rows, list):
            raise DataError(f"Unexpected 1H candle response for {pair}")
        rows.reverse()
        parsed = [HourBar(
            datetime.fromisoformat(row["open_time"].replace("Z", "+00:00")).astimezone(timezone.utc),
            float(row["open"]), float(row["high"]), float(row["low"]),
            float(row["close"]), float(row["volume"]),
        ) for row in rows]
        if not parsed:
            output[pair] = {"ready": False, "status": "NO_CANDLES", "bars_available": 0}
            continue
        # open_time is the candle's opening timestamp; it becomes usable one
        # hour later. Do not issue warnings from a stale market-data feed.
        candle_close_time = parsed[-1].time + timedelta(hours=1)
        data_age = datetime.now(timezone.utc) - candle_close_time
        if data_age > timedelta(hours=2):
            output[pair] = {"ready": False, "status": "STALE_1H_DATA",
                            "latest_closed_1h_bar": parsed[-1].time.isoformat(),
                            "data_age_minutes": round(data_age.total_seconds() / 60),
                            "bars_available": len(parsed)}
            continue
        result = assess_early_opportunity(parsed, cost_bps)
        output[pair] = result
        if result.get("ready"):
            latest = parsed[-1].time
            decision_time = latest + timedelta(hours=1)
            row = {
                "symbol": pair.split("/")[0], "timeframe": "1h",
                "decision_time": decision_time.isoformat(), "bar_open_time": latest.isoformat(),
                "action": "WAIT", "confidence": max(result["probability_long"], result["probability_short"], result["probability_flat"]),
                "probability_long": result["probability_long"],
                "probability_short": result["probability_short"],
                "probability_wait": result["probability_flat"],
                "thesis": f"Advisory early-opportunity scan: {result['status']} / {result['direction']}. No execution permitted.",
                "evidence_for": {"model": "atlas5_1h_early_opportunity", "revision": "0.1.0",
                                 "early_warning": result, "advisory_only": True},
                "counterarguments": ["1H early warning is advisory and is not a trade approval."],
                "invalidation": "Reassess on the next fully closed 1H candle.",
                "what_changes_my_mind": "New closed 1H evidence changes the analogue distribution.",
                "model_id": "atlas5_1h_early_opportunity", "model_revision": "0.1.0",
                "prompt_version": "causal_1h_early_warning_v1",
                "bars_available": len(parsed),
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
                raise DataError(f"Could not persist 1H early warning for {pair}: {exc}") from exc
    return output
