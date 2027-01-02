from atlas5.paper import _telegram


def test_telegram_is_safely_disabled_without_secrets(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    assert _telegram("test alert") is False



def test_duplicate_paper_event_does_not_resend_successful_alert(monkeypatch):
    from atlas5.paper import _event

    class FakeStore:
        def __init__(self):
            self.patches = []

        def insert(self, table, body):
            return []

        def rows(self, table, filters):
            return [{"id": 7, "alert_sent_at": "2027-01-01T00:00:00+00:00"}]

        def patch(self, table, filters, body):
            self.patches.append((table, filters, body))

    sent = []
    monkeypatch.setattr("atlas5.paper._telegram", lambda message: sent.append(message) or True)
    position = {"id": 3, "position_key": "BTC:4h:test", "symbol": "BTC", "side": "LONG"}
    db = FakeStore()

    _event(db, position, "ENTRY", "2027-01-01T00:00:00+00:00", "test", 100.0, 1.0)

    assert sent == []
    assert db.patches == []


def test_duplicate_paper_event_retries_only_when_alert_not_confirmed(monkeypatch):
    from atlas5.paper import _event

    class FakeStore:
        def __init__(self):
            self.patches = []

        def insert(self, table, body):
            return []

        def rows(self, table, filters):
            return [{"id": 7, "alert_sent_at": None}]

        def patch(self, table, filters, body):
            self.patches.append((table, filters, body))

    sent = []
    monkeypatch.setattr("atlas5.paper._telegram", lambda message: sent.append(message) or True)
    position = {"id": 3, "position_key": "BTC:4h:test", "symbol": "BTC", "side": "LONG"}
    db = FakeStore()

    _event(db, position, "ENTRY", "2027-01-01T00:00:00+00:00", "test", 100.0, 1.0)

    assert len(sent) == 1
    assert db.patches[0][2]["alert_sent_at"]



def _paper_test_bars():
    from datetime import datetime, timedelta, timezone
    from atlas5.research import Bar
    start = datetime(2027, 1, 1, tzinfo=timezone.utc)
    return [Bar(start + timedelta(hours=4*i), 100, 102, 98, 101, 1000)
            for i in range(25)]


def test_paper_restart_does_not_manage_same_closed_bar_twice(monkeypatch):
    from atlas5 import paper

    latest = _paper_test_bars()[-1]
    position = {"id": "p1", "position_key": "BTC:4h:recovery", "symbol": "BTC",
                "side": "LONG", "entry_price": 100.0, "opened_at": latest.time.isoformat(),
                "plan": {}, "last_managed_bar": latest.time.isoformat()}
    class FakeStore:
        def __init__(self): self.patches = []
        def rows(self, table, filters):
            if table == "atlas5_paper_positions" and filters.get("symbol") == "eq.BTC": return [position]
            return []
        def patch(self, table, filters, body): self.patches.append((table, filters, body))
    db = FakeStore()
    monkeypatch.setattr(paper, "Store", lambda: db)
    monkeypatch.setattr(paper, "_bars", lambda db, symbol: _paper_test_bars())
    managed = []
    events = []
    monkeypatch.setattr(paper, "manage_open_trade", lambda *a, **k: managed.append(True))
    monkeypatch.setattr(paper, "_event", lambda *a, **k: events.append(a))
    result = paper.run_paper()
    assert result["managed"] == 0
    assert managed == []
    assert db.patches == []
    assert len(events) == 1
    assert events[0][2] == "ENTRY"


def test_paper_partial_exit_books_only_remaining_fraction_and_costs(monkeypatch):
    from atlas5 import paper

    bars = _paper_test_bars()
    position = {"id": "p1", "position_key": "BTC:4h:test", "symbol": "BTC",
        "side": "LONG", "entry_price": 100.0, "current_stop": 95.0,
        "target1": 105.0, "target2": 110.0, "peak_price": 104.0,
        "partial_taken": False, "remaining_fraction": 1.0,
        "realised_net_return": 0.0, "plan": {"round_trip_cost_bps": 60},
        "last_managed_bar": None}
    class FakeStore:
        def __init__(self): self.patches = []
        def rows(self, table, filters):
            if table == "atlas5_paper_positions" and filters.get("symbol") == "eq.BTC": return [position]
            return []
        def patch(self, table, filters, body): self.patches.append(body)
    db = FakeStore()
    monkeypatch.setattr(paper, "Store", lambda: db)
    monkeypatch.setattr(paper, "_bars", lambda db, symbol: bars)
    monkeypatch.setattr(paper, "manage_open_trade", lambda *a, **k: {
        "action": "TAKE_PARTIAL", "fraction": 0.5,
        "reason": "empirical_first_target_reached", "stop": 102.0,
        "peak_price": 106.0})
    monkeypatch.setattr(paper, "_event", lambda *a, **k: None)

    result = paper.run_paper()
    update = db.patches[0]
    assert result["managed"] == 1
    assert update["status"] == "PARTIAL"
    assert update["partial_taken"] is True
    assert update["remaining_fraction"] == 0.5
    assert abs(update["realised_net_return"] - 0.022) < 1e-9
    assert update["current_stop"] == 102.0


def test_paper_reversal_closes_position_and_books_remaining_fraction(monkeypatch):
    from atlas5 import paper

    bars = _paper_test_bars()
    position = {"id": "p1", "position_key": "BTC:4h:test", "symbol": "BTC",
        "side": "LONG", "entry_price": 100.0, "current_stop": 95.0,
        "target1": 105.0, "target2": 110.0, "peak_price": 104.0,
        "partial_taken": True, "remaining_fraction": 0.5,
        "realised_net_return": 0.012, "plan": {"round_trip_cost_bps": 60},
        "last_managed_bar": None}
    class FakeStore:
        def __init__(self): self.patches = []
        def rows(self, table, filters):
            if table == "atlas5_paper_positions" and filters.get("symbol") == "eq.BTC": return [position]
            return []
        def patch(self, table, filters, body): self.patches.append(body)
    db = FakeStore()
    monkeypatch.setattr(paper, "Store", lambda: db)
    monkeypatch.setattr(paper, "_bars", lambda db, symbol: bars)
    monkeypatch.setattr(paper, "manage_open_trade", lambda *a, **k: {
        "action": "EXIT", "reason": "closed_candle_reversal_confirmed"})
    monkeypatch.setattr(paper, "_event", lambda *a, **k: None)

    result = paper.run_paper()
    update = db.patches[0]
    expected_leg = ((bars[-1].close / 100.0 - 1) - 0.006) * 0.5
    assert result["managed"] == 1
    assert update["status"] == "CLOSED"
    assert update["remaining_fraction"] == 0
    assert update["unrealised_net_return"] == 0
    assert abs(update["realised_net_return"] - (0.012 + expected_leg)) < 1e-9



def test_paper_entry_fills_at_next_candle_open_and_records_unique_position(monkeypatch):
    from atlas5 import paper

    bars = _paper_test_bars()
    decision_time = bars[-1].time.isoformat()
    decision = {"id": 42, "decision_time": decision_time,
        "action": "LONG", "model_revision": "test-v1",
        "evidence_for": {"trade_plan": {"ready": True, "entry": 100.0,
            "stop": 98.0, "target1": 104.0, "target2": 106.0, "atr": 2.0}},
        "proposed_entry": 100.0}
    class FakeStore:
        def __init__(self): self.inserted = []
        def rows(self, table, filters):
            if table == "atlas5_paper_positions": return []
            if table == "atlas5_decisions" and filters.get("symbol") == "eq.BTC": return [decision]
            return []
        def insert(self, table, body):
            self.inserted.append((table, body))
            return [{"id": "p1", **body}]
    db = FakeStore()
    monkeypatch.setattr(paper, "Store", lambda: db)
    monkeypatch.setattr(paper, "_bars", lambda db, symbol: bars)
    events = []
    monkeypatch.setattr(paper, "_event", lambda *a, **k: events.append(a))

    result = paper.run_paper()
    positions = [body for table, body in db.inserted if table == "atlas5_paper_positions"]
    assert result["opened"] == 1
    assert len(positions) == 1
    assert positions[0]["entry_price"] == bars[-1].open
    assert positions[0]["opened_at"] == decision_time
    assert positions[0]["position_key"] == "BTC:4h:" + decision_time + ":test-v1"
    assert positions[0]["state"]["fill_assumption"] == "first_subsequent_4h_open"
    assert len(events) == 1


def test_paper_rejects_entry_after_adverse_gap_exceeds_quarter_atr(monkeypatch):
    from atlas5 import paper
    from atlas5.research import Bar

    bars = _paper_test_bars()
    last = bars[-1]
    bars[-1] = Bar(last.time, 101.0, 103.0, 100.0, 102.0, 1000)
    decision = {"id": 42, "decision_time": bars[-1].time.isoformat(),
        "action": "LONG", "model_revision": "test-v1",
        "evidence_for": {"trade_plan": {"ready": True, "entry": 100.0,
            "stop": 98.0, "target1": 104.0, "target2": None, "atr": 2.0}},
        "proposed_entry": 100.0}
    class FakeStore:
        def __init__(self): self.inserts = []
        def rows(self, table, filters):
            if table == "atlas5_paper_positions": return []
            if table == "atlas5_decisions": return [decision]
            return []
        def insert(self, table, body): self.inserts.append((table, body)); return []
    db = FakeStore()
    monkeypatch.setattr(paper, "Store", lambda: db)
    monkeypatch.setattr(paper, "_bars", lambda db, symbol: bars)

    result = paper.run_paper()
    assert result["opened"] == 0
    assert result["skipped"]["BTC"] == "entry_gap_exceeded"
    assert not any(table == "atlas5_paper_positions" for table, _ in db.inserts)



def test_paper_stop_gap_exits_at_open_not_stale_stop_price(monkeypatch):
    from atlas5 import paper
    from atlas5.research import Bar

    bars = _paper_test_bars()
    last = bars[-1]
    bars[-1] = Bar(last.time, 90.0, 92.0, 88.0, 91.0, 1000)
    position = {"id": "p1", "position_key": "BTC:4h:test", "symbol": "BTC",
        "side": "LONG", "entry_price": 100.0, "current_stop": 95.0,
        "target1": 105.0, "target2": 110.0, "peak_price": 104.0,
        "partial_taken": False, "remaining_fraction": 1.0,
        "realised_net_return": 0.0, "plan": {"round_trip_cost_bps": 60},
        "last_managed_bar": None}
    class FakeStore:
        def __init__(self): self.patches = []
        def rows(self, table, filters):
            if table == "atlas5_paper_positions" and filters.get("symbol") == "eq.BTC": return [position]
            return []
        def patch(self, table, filters, body): self.patches.append(body)
    db = FakeStore()
    monkeypatch.setattr(paper, "Store", lambda: db)
    monkeypatch.setattr(paper, "_bars", lambda db, symbol: bars)
    monkeypatch.setattr(paper, "manage_open_trade", lambda *a, **k: {
        "action": "EXIT", "reason": "protective_or_trailing_stop_touched",
        "stop": 95.0})
    monkeypatch.setattr(paper, "_event", lambda *a, **k: None)

    result = paper.run_paper()
    update = db.patches[0]
    assert result["managed"] == 1
    assert update["status"] == "CLOSED"
    assert update["exit_price"] == 90.0
    assert abs(update["realised_net_return"] - (-0.106)) < 1e-9



def test_paper_skips_stale_4h_data_before_opening_or_managing(monkeypatch):
    from datetime import datetime, timedelta, timezone
    from atlas5 import paper
    from atlas5.research import Bar

    start = datetime(2026, 12, 20, tzinfo=timezone.utc)
    stale_bars = [Bar(start + timedelta(hours=4*i), 100, 101, 99, 100, 1000)
                  for i in range(25)]
    class FakeStore:
        def rows(self, table, filters):
            raise AssertionError("stale market data must be rejected before database state is read")
    monkeypatch.setattr(paper, "Store", FakeStore)
    monkeypatch.setattr(paper, "_bars", lambda db, symbol: stale_bars)

    result = paper.run_paper()
    assert result["opened"] == 0
    assert result["managed"] == 0
    assert result["skipped"]["BTC"] == "stale_4h_data"
