import math
from datetime import datetime, timedelta, timezone

from atlas5.research import Bar, build_samples, predict


def synthetic_bars(count=260):
    rows = []
    price = 100.0
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for i in range(count):
        # Deterministic cyclical/trending data gives the analogue model
        # both rising and falling historical outcomes without randomness.
        step = 0.0018 * math.sin(i / 5) + 0.0007 * math.cos(i / 13)
        price *= 1 + step
        rows.append(Bar(start + timedelta(hours=4 * i), price * 0.999,
                        price * 1.004, price * 0.996, price,
                        1000 + 200 * (1 + math.sin(i / 7))))
    return rows


def test_samples_use_only_past_features_and_matured_forward_labels():
    bars = synthetic_bars()
    samples = build_samples(bars)
    assert samples
    assert samples[0].time == bars[99].time
    assert samples[-1].time == bars[-7].time
    changed_future = list(bars)
    changed_future[-1] = Bar(changed_future[-1].time, 1, 1, 1, 1, 1)
    # The earliest sample's feature vector is independent of later candles.
    assert build_samples(changed_future)[0].features == samples[0].features


def test_predict_waits_for_sufficient_history_and_returns_valid_probabilities():
    short = predict(synthetic_bars(80))
    assert short["ready"] is False
    result = predict(synthetic_bars(260))
    assert result["ready"] is True
    probabilities = [result["probability_long"], result["probability_short"],
                     result["probability_wait"]]
    assert all(0 <= value <= 1 for value in probabilities)
    assert abs(sum(probabilities) - 1) < 1e-5
    assert result["action"] in {"LONG", "SHORT", "WAIT"}
    assert result["training_samples"] >= 40
    assert result["model_type"] == "regime_aware_three_expert_ensemble"
    assert set(result["expert_votes"]) == {"trend", "momentum", "mean_reversion"}
    assert result["expert_agreement"] in {0, 1, 2, 3}
    assert result["regime"]["trend"] in {"BULLISH", "BEARISH", "RANGE"}
    assert result["regime"]["volatility"] in {"EXPANDING", "CONTRACTING", "NORMAL"}


def test_costs_are_included_in_action_threshold():
    bars = synthetic_bars()
    low_cost = predict(bars, cost_bps=0)
    high_cost = predict(bars, cost_bps=500)
    assert low_cost["ready"] and high_cost["ready"]
    assert high_cost["cost_bps"] == 500
    assert high_cost["expected_return"] == low_cost["expected_return"]


def test_trade_quality_gate_rejects_unprofitable_or_underperforming_exit():
    from atlas5.research import trade_quality_gate
    weak = {
        "dynamic_exit": {"trades": 100, "average_net_return": -0.001,
                         "profit_factor": 0.8, "max_drawdown": 0.2},
        "fixed_target": {"average_net_return": 0.001},
        "hold_to_horizon": {"average_net_return": 0.0},
    }
    assert trade_quality_gate(weak)["ready"] is False
    assert trade_quality_gate(weak)["reason"] == "non_positive_dynamic_net_expectancy"


def test_trade_quality_gate_requires_enough_oos_trades_and_beats_baselines():
    from atlas5.research import trade_quality_gate
    insufficient = {"dynamic_exit": {"trades": 10, "average_net_return": 0.01,
                                     "profit_factor": 1.5, "max_drawdown": 0.1}}
    assert trade_quality_gate(insufficient)["reason"] == "insufficient_out_of_sample_trade_count"
    strong = {
        "dynamic_exit": {"trades": 80, "average_net_return": 0.004,
                         "profit_factor": 1.25, "max_drawdown": 0.2},
        "fixed_target": {"average_net_return": 0.002},
        "hold_to_horizon": {"average_net_return": 0.001},
    }
    assert trade_quality_gate(strong)["ready"] is True


def test_btc_context_requires_exact_timestamp_and_adds_causal_features():
    from atlas5.research import _features
    alt = synthetic_bars(260)
    btc = synthetic_bars(260)
    features = _features(alt, 200, btc)
    assert features is not None and len(features) == 21
    assert features[14:18] == (_features(btc, 200)[2], _features(btc, 200)[4],
                                 _features(btc, 200)[7], _features(btc, 200)[9])
    assert features[18] > 0.99  # identical synthetic returns are highly correlated
    assert abs(features[19]) < 1e-12 and abs(features[20]) < 1e-12
    shifted = [Bar(row.time + timedelta(hours=1), row.open, row.high, row.low, row.close, row.volume) for row in btc]
    assert _features(alt, 200, shifted) is None

    # Historical training examples and current inference must use the same
    # 18-dimensional, exact-timestamp BTC-aware representation.
    samples = build_samples(alt, btc_bars=btc)
    assert samples and all(len(sample.features) == 21 for sample in samples)
    assert build_samples(alt, btc_bars=shifted) == []
    forecast = predict(alt, btc_bars=btc)
    assert forecast["ready"] is True
    assert forecast["training_samples"] == len(samples)


def test_4h_features_and_labels_reject_missing_intervals():
    from atlas5.research import _features

    data = synthetic_bars(300)
    broken = list(data)
    item = broken[150]
    broken[150] = Bar(item.time + timedelta(hours=8), item.open,
                      item.high, item.low, item.close, item.volume)

    # A gap inside the rolling feature window invalidates the feature vector.
    assert _features(broken, 200) is None
    # A gap inside the six-candle forward outcome invalidates that sample.
    samples = build_samples(broken)
    assert all(sample.time != broken[144].time for sample in samples)
    assert all(sample.time != broken[150].time for sample in samples)


def test_btc_context_rejects_gapped_btc_feature_window():
    from atlas5.research import _features

    alt = synthetic_bars(300)
    btc = synthetic_bars(300)
    broken_btc = list(btc)
    item = broken_btc[150]
    broken_btc[150] = Bar(item.time + timedelta(hours=8), item.open,
                          item.high, item.low, item.close, item.volume)
    assert _features(alt, 200, broken_btc) is None


def test_feature_lookback_optimisation_preserves_full_history_values():
    from atlas5.research import _features
    bars = synthetic_bars(260)
    btc = synthetic_bars(260)
    window = bars[101:201]
    btc_window = btc[101:201]
    assert _features(bars, 200) == _features(window, 99)
    assert _features(bars, 200, btc) == _features(window, 99, btc_window)



def test_4h_freshness_rejects_missing_and_stale_candles():
    from atlas5.research import _freshness_status

    bars = synthetic_bars(60)
    closed_at = bars[-1].time + timedelta(hours=4)
    assert _freshness_status(bars, closed_at) is None
    stale = _freshness_status(bars, closed_at + timedelta(hours=7))
    assert stale["status"] == "STALE_4H_DATA"
    assert stale["bars_available"] == len(bars)
    missing = _freshness_status([], closed_at)
    assert missing["status"] == "NO_CANDLES"


def test_4h_freshness_allows_small_scheduling_delay():
    from atlas5.research import _freshness_status

    bars = synthetic_bars(60)
    closed_at = bars[-1].time + timedelta(hours=4)
    assert _freshness_status(bars, closed_at + timedelta(minutes=90)) is None
