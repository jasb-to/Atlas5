from __future__ import annotations

import pytest

from atlas5 import paper


def test_telegram_test_sends_diagnostic_without_touching_store(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "123456")
    sent = []
    monkeypatch.setattr(paper, "_telegram", lambda message: sent.append(message) or True)

    result = paper.run_telegram_test()

    assert result["telegram_test"] == "sent"
    assert result["paper_state_changed"] is False
    assert len(sent) == 1
    assert "Atlas5 TEST notification" in sent[0]
    assert "No trade was opened" in sent[0]


def test_telegram_test_requires_both_secrets(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)

    with pytest.raises(paper.PaperError, match="requires"):
        paper.run_telegram_test()


def test_telegram_test_fails_when_telegram_does_not_confirm(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "123456")
    monkeypatch.setattr(paper, "_telegram", lambda _message: False)

    with pytest.raises(paper.PaperError, match="did not confirm"):
        paper.run_telegram_test()
