import json
from datetime import datetime, timezone

from atlas5.research import _fetch_bars


def test_fetch_bars_pages_newest_first_then_restores_chronological_order(monkeypatch):
    pages = [
        [
            {"open_time": "2027-01-01T08:00:00+00:00", "open": 3, "high": 4, "low": 2, "close": 3, "volume": 10},
            {"open_time": "2027-01-01T04:00:00+00:00", "open": 2, "high": 3, "low": 1, "close": 2, "volume": 10},
        ],
        [
            {"open_time": "2027-01-01T00:00:00+00:00", "open": 1, "high": 2, "low": 1, "close": 1, "volume": 10},
        ],
    ]

    class Response:
        def __init__(self, value):
            self.value = value
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return None
        def read(self):
            return json.dumps(self.value).encode()

    calls = []
    def fake_urlopen(request, timeout):
        calls.append(request.full_url)
        return Response(pages.pop(0))

    monkeypatch.setattr("atlas5.research.urllib.request.urlopen", fake_urlopen)

    class DB:
        base = "https://example.supabase.co/rest/v1"
        key = "service-key"

    bars = _fetch_bars(DB(), "XBT/USD", limit=3, page_size=2)
    assert [bar.close for bar in bars] == [1, 2, 3]
    assert len(calls) == 2
