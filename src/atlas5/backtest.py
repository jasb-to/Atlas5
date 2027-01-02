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

def _side_summary(values: list[float]) -> dict[str, Any]:
    """Summarise one side without mixing LONG and SHORT outcomes."""
    if not values:
        return {"trades": 0, "win_rate": None, "average_net_return": None,
                "compounded_net_return": 0.0, "max_drawdown": 0.0,
                "profit_factor": None}
    equity = peak = 1.0
    drawdown = 0.0
    for value in values:
        equity *= 1 + value
        peak = max(peak, equity)
        drawdown = max(drawdown, (peak - equity) / peak)
    gains = sum(value for value in values if value > 0)
    losses = abs(sum(value for value in values if value < 0))
    return {
        "trades": len(values),
        "win_rate": round(sum(value > 0 for value in values) / len(values), 4),
        "average_net_return": round(statistics.fmean(values), 6),
        "compounded_net_return": round(equity - 1, 6),
        "max_drawdown": round(drawdown, 6),
        "profit_factor": round(gains / losses, 4) if losses else (None if not gains else "infinite"),
    }


def walk_forward_backtest(bars: list[Bar], cost_bps: float = DEFAULT_COST_BPS,
                          stride_bars: int = HORIZON_BARS,
                          btc_bars: list[Bar] | None = None) -> dict[str, Any]:
    """Evaluate the exact three-expert ensemble with purged chronological labels."""
    from atlas5.research import ensemble_prediction
    samples = build_samples(bars, cost_bps, btc_bars)
    maturity = timedelta(minutes=TIMEFRAME_MINUTES * HORIZON_BARS)
    cost = cost_bps / 10_000
    tested = []
    expert_results = {
        name: {"trades": 0, "net_returns": [], "correct": 0}
        for name in ("trend", "momentum", "mean_reversion")
    }
    regime_results: dict[str, dict[str, dict[str, Any]]] = {}
    # Meta-learning history contains only predictions whose forward outcomes
    # have already matured before the next test timestamp.
    prior_expert_returns: dict[str, dict[str, list[float]]] = {}
    adaptive_returns: list[float] = []
    adaptive_predictions = 0
    adaptive_weights_used: dict[str, list[float]] = {name: [] for name in ("trend", "momentum", "mean_reversion")}
    calibration_records: list[tuple[float, bool]] = []
    brier_scores: list[float] = []
    log_losses: list[float] = []
    for test in samples[::max(1, stride_bars)]:
        # Labels must have fully matured before the test candle closes.
        training = [sample for sample in samples if sample.time + maturity <= test.time]
        if len(training) < MIN_TRAINING_SAMPLES:
            continue
        trend_regime = "BULLISH" if test.features[9] > 0.002 else ("BEARISH" if test.features[9] < -0.002 else "RANGE")
        volatility_regime = "EXPANDING" if test.features[7] > 1.25 else ("CONTRACTING" if test.features[7] < 0.80 else "NORMAL")
        regime_key = f"{trend_regime}_{volatility_regime}"
        if len(test.features) > 18:
            btc_trend = "BULLISH" if test.features[18] > 0.002 else ("BEARISH" if test.features[18] < -0.002 else "RANGE")
            btc_volatility = "EXPANDING" if test.features[17] > 1.25 else ("CONTRACTING" if test.features[17] < 0.80 else "NORMAL")
            btc_regime = f"{btc_trend}_{btc_volatility}"
        else:
            btc_regime = "NOT_APPLICABLE"
        history_by_expert = prior_expert_returns.get(regime_key, {})
        # Empirical-Bayes style shrinkage: small samples stay equal-weighted;
        # only a sizeable, positive OOS record can move weight from 1/3.
        weights = {}
        for name in ("trend", "momentum", "mean_reversion"):
            values = history_by_expert.get(name, [])
            n = len(values)
            mean = statistics.fmean(values) if values else 0.0
            confidence = n / (n + 30.0)
            weights[name] = max(0.20, min(0.60, (1.0 / 3.0) + confidence * mean * 12.0))
        weight_sum = sum(weights.values())
        weights = {name: value / weight_sum for name, value in weights.items()}
        # Keep the equal-weight ensemble as the untouched comparator.
        baseline_result = ensemble_prediction(test.features, training, cost_bps)
        adaptive_result = ensemble_prediction(test.features, training, cost_bps, expert_weights=weights)
        baseline_action = baseline_result["action"]
        class_probabilities = baseline_result["probabilities"]
        actual_class = test.label
        probability_vector = [class_probabilities["up"], class_probabilities["down"], class_probabilities["flat"]]
        actual_vector = [1.0 if actual_class == label else 0.0 for label in ("up", "down", "flat")]
        brier_scores.append(sum((p - y) ** 2 for p, y in zip(probability_vector, actual_vector)))
        actual_probability = max(1e-12, class_probabilities[actual_class])
        log_losses.append(-math.log(actual_probability))
        predicted_class = max(("up", "down", "flat"), key=lambda label: class_probabilities[label])
        confidence = class_probabilities[predicted_class]
        calibration_records.append((confidence, predicted_class == actual_class))
        baseline_net = test.outcome - cost if baseline_action == "LONG" else (-test.outcome - cost if baseline_action == "SHORT" else 0.0)
        tested.append({"time": test.time, "action": baseline_action, "net": baseline_net,
                       "benchmark": test.outcome, "regime": regime_key, "btc_regime": btc_regime})
        adaptive_action = adaptive_result["action"]
        adaptive_net = test.outcome - cost if adaptive_action == "LONG" else (-test.outcome - cost if adaptive_action == "SHORT" else 0.0)
        adaptive_returns.append(adaptive_net)
        adaptive_predictions += 1
        for name, value in adaptive_result["expert_weights"].items():
            adaptive_weights_used[name].append(value)
        regime_results.setdefault(regime_key, {
            name: {"trades": 0, "net_returns": [], "correct": 0}
            for name in ("trend", "momentum", "mean_reversion")
        })
        for name, expert in baseline_result["experts"].items():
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
            prior_expert_returns.setdefault(regime_key, {}).setdefault(name, []).append(expert_net)

    calibration_bins = []
    for lower, upper in ((0.33, 0.40), (0.40, 0.50), (0.50, 0.60), (0.60, 0.70), (0.70, 1.01)):
        bucket = [(confidence, correct) for confidence, correct in calibration_records
                  if lower <= confidence < upper]
        calibration_bins.append({
            "confidence_range": [lower, min(1.0, upper)],
            "predictions": len(bucket),
            "mean_confidence": round(statistics.fmean(x[0] for x in bucket), 4) if bucket else None,
            "observed_accuracy": round(statistics.fmean(float(x[1]) for x in bucket), 4) if bucket else None,
        })
    trades = [row for row in tested if row["action"] != "WAIT"]
    returns = [row["net"] for row in trades]
    side_metrics = {
        side: _side_summary([row["net"] for row in trades if row["action"] == side])
        for side in ("LONG", "SHORT")
    }
    # Directional diagnostics are split by asset regime, BTC regime, and
    # chronological thirds. They do not alter inference or promotion rules.
    directional_by_regime: dict[str, dict[str, list[float]]] = {}
    directional_by_btc_regime: dict[str, dict[str, list[float]]] = {}
    for row in trades:
        directional_by_regime.setdefault(row["regime"], {"LONG": [], "SHORT": []})[row["action"]].append(row["net"])
        directional_by_btc_regime.setdefault(row["btc_regime"], {"LONG": [], "SHORT": []})[row["action"]].append(row["net"])
    def directional_summary(groups: dict[str, dict[str, list[float]]]) -> dict[str, Any]:
        return {regime: {side: _side_summary(values) for side, values in sides.items()}
                for regime, sides in groups.items()}
    chronological_splits: dict[str, Any] = {}
    split_size = max(1, math.ceil(len(trades) / 3))
    for split_index, label in enumerate(("early", "middle", "late")):
        segment = trades[split_index * split_size:(split_index + 1) * split_size]
        chronological_splits[label] = {
            "test_start": segment[0]["time"].isoformat() if segment else None,
            "test_end": segment[-1]["time"].isoformat() if segment else None,
            "by_side": {side: _side_summary([row["net"] for row in segment if row["action"] == side])
                        for side in ("LONG", "SHORT")},
        }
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
        "out_of_sample_by_side": side_metrics,
        "directional_by_asset_regime": directional_summary(directional_by_regime),
        "directional_by_btc_regime": directional_summary(directional_by_btc_regime),
        "directional_chronological_splits": chronological_splits,
        "benchmark_buy_hold_return": round(benchmark_equity - 1, 6),
        "probability_calibration": {
            "predictions": len(calibration_records),
            "multiclass_brier_score": round(statistics.fmean(brier_scores), 6) if brier_scores else None,
            "multiclass_log_loss": round(statistics.fmean(log_losses), 6) if log_losses else None,
            "top_class_reliability": calibration_bins,
            "interpretation": "Out-of-sample diagnostics only; scores do not imply calibrated probabilities.",
        },
        "expert_oos": expert_metrics,
        "expert_oos_by_regime": regime_metrics,
        "adaptive_meta_layer": {
            "method": "prior_regime_oos_shrunk_expert_weights_v1",
            "predictions": adaptive_predictions,
            "trades": sum(1 for value in adaptive_returns if value != 0.0),
            "average_net_return_per_prediction": round(statistics.fmean(adaptive_returns), 6) if adaptive_returns else None,
            "average_net_return_per_trade": round(statistics.fmean([value for value in adaptive_returns if value != 0.0]), 6) if any(value != 0.0 for value in adaptive_returns) else None,
            "compounded_net_return": round(math.prod(1 + value for value in adaptive_returns) - 1, 6) if adaptive_returns else 0.0,
            "equal_weight_baseline_average_net_return_per_prediction": round(statistics.fmean([row["net"] for row in tested]), 6) if tested else None,
            "equal_weight_baseline_compounded_net_return": round(math.prod(1 + row["net"] for row in tested) - 1, 6) if tested else 0.0,
            "mean_expert_weights": {name: round(statistics.fmean(values), 4) if values else None
                                    for name, values in adaptive_weights_used.items()},
            "minimum_regime_history": 0,
            "shrinkage_prior": "equal_weights; confidence=n/(n+30); bounded individual raw weights 0.20-0.60 then normalized",
            "note": "Diagnostic comparison only; live inference remains equal-weighted until this layer passes untouched evaluation.",
        },
        "test_start": tested[0]["time"].isoformat() if tested else None,
        "test_end": tested[-1]["time"].isoformat() if tested else None,
        "stride_bars": max(1, stride_bars),
    }
