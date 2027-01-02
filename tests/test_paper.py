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
    position = {"id": "p1", "symbol": "BTC", "side": "LONG",
                "last_managed_bar": latest.time.isoformat()}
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
    monkeypatch.setattr(paper, "manage_open_trade", lambda *a, **k: managed.append(True))
    result = paper.run_paper()
    assert result["managed"] == 0
    assert managed == []
    assert db.patches == []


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
