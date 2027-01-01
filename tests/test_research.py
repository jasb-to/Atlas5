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
    assert samples[0].time == bars[47].time
    assert samples[-1].time == bars[-25].time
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


def test_costs_are_included_in_action_threshold():
    bars = synthetic_bars()
    low_cost = predict(bars, cost_bps=0)
    high_cost = predict(bars, cost_bps=500)
    assert low_cost["ready"] and high_cost["ready"]
    assert high_cost["cost_bps"] == 500
    assert high_cost["expected_return"] == low_cost["expected_return"]
