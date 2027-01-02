from datetime import datetime, timedelta, timezone
import math

from atlas5.early_warning import (
    HourBar, assess_early_opportunity, build_opportunity_samples,
    opportunity_features,
)


def bars(count=260):
    result = []
    price = 100.0
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for i in range(count):
        price *= 1 + 0.0015 * math.sin(i / 4) + 0.0004 * math.cos(i / 11)
        result.append(HourBar(start + timedelta(hours=i), price * .999,
                              price * 1.003, price * .997, price,
                              1000 + 100 * math.sin(i / 5) ** 2))
    return result


def test_1h_features_are_causal():
    data = bars()
    original = opportunity_features(data, 100)
    changed = list(data)
    changed[101] = HourBar(changed[101].time, 1, 1, 1, 1, 1)
    assert opportunity_features(changed, 100) == original


def test_labels_require_complete_forward_horizon():
    data = bars()
    samples = build_opportunity_samples(data)
    assert samples[0].time == data[47].time
    assert samples[-1].time == data[-13].time


def test_early_warning_is_advisory_not_execution():
    result = assess_early_opportunity(bars())
    assert result["ready"] is True
    assert result["direction"] in {"LONG", "SHORT", "NONE"}
    assert result["advisory_only"] is True
    assert result["execution_allowed"] is False
    assert 0 <= result["probability_long"] <= 1
    assert 0 <= result["probability_short"] <= 1


def test_insufficient_history_does_not_emit_warning():
    result = assess_early_opportunity(bars(30))
    assert result["ready"] is False
    assert result["status"] == "INSUFFICIENT_HISTORY"


def test_feature_window_rejects_missing_hour():
    data = bars()
    broken = list(data)
    item = broken[80]
    broken[80] = HourBar(item.time + timedelta(hours=2), item.open,
                         item.high, item.low, item.close, item.volume)
    assert opportunity_features(broken, 100) is None


def test_forward_labels_do_not_bridge_missing_hours():
    data = bars()
    broken = list(data)
    item = broken[100]
    broken[100] = HourBar(item.time + timedelta(hours=2), item.open,
                          item.high, item.low, item.close, item.volume)
    samples = build_opportunity_samples(broken)
    assert all(sample.time != broken[88].time for sample in samples)
    assert all(sample.time != broken[100].time for sample in samples)



def test_capture_event_detects_significant_forward_move():
    from atlas5.capture_evaluation import _future_event

    data = bars(90)
    for i in range(61, 74):
        previous = data[i - 1].close
        price = previous * 1.003
        data[i] = HourBar(data[i].time, previous, price * 1.001,
                          previous * 0.999, price, 1200)
    event = _future_event(data, 60, 60)
    assert event is not None
    assert event["direction"] == "LONG"
    assert event["hit_hours"] is not None
    assert event["hit_hours"] <= 12
    from atlas5.early_warning import build_opportunity_samples
    sample = next(item for item in build_opportunity_samples(data, 60)
                  if item.time == data[60].time)
    assert sample.label == "up"


def test_capture_event_rejects_gapped_forward_path():
    from atlas5.capture_evaluation import _future_event

    data = bars(90)
    item = data[66]
    data[66] = HourBar(item.time + timedelta(hours=2), item.open,
                       item.high, item.low, item.close, item.volume)
    assert _future_event(data, 60, 60) is None


def test_capture_evaluation_is_walk_forward_diagnostic_only():
    from atlas5.capture_evaluation import evaluate_opportunity_capture

    result = evaluate_opportunity_capture(bars(700))
    assert result["ready"] is True
    assert result["diagnostic_only"] is True
    assert result["walk_forward"] == "expanding_chronological_no_lookahead"
    assert result["evaluation_windows"] > 0
    assert result["stride_hours"] == 1
    assert "significant_opportunity_windows" in result
    assert "opportunity_window_recall" in result
    assert "average_hours_to_threshold_hit" in result
    assert result["cost_bps_round_trip"] == 60
    assert set(result["baseline_comparison"]) == {
        "momentum_6h_sign", "momentum_12h_sign", "ema8_21_sign"
    }
    assert all("warning_precision" in metrics and "opportunity_window_recall" in metrics
               for metrics in result["baseline_comparison"].values())
