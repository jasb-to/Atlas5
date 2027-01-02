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
