from unittest.mock import MagicMock

import pytest

from tradeai_backend import ai_chat_service as service


def _engine(pending=False):
    engine = MagicMock()
    conn = engine.begin.return_value.__enter__.return_value
    session = MagicMock()
    session.mappings.return_value.first.return_value = {"id": 9, "provider": "gemini", "model": "model"}
    expired = MagicMock()
    pending_result = MagicMock()
    pending_result.first.return_value = (1,) if pending else None
    insert = MagicMock()
    insert.scalar_one.return_value = 41
    conn.execute.side_effect = [session, expired, pending_result, insert]
    return engine, conn


def test_user_message_commits_before_generation(monkeypatch):
    engine, conn = _engine()
    def generate(_engine, **kwargs):
        engine.begin.return_value.__exit__.assert_called_once()
        assert kwargs["user_message_id"] == 41
        assert kwargs["user_content"] == "Привет"
        return ("user", "assistant")
    monkeypatch.setattr(service, "_process_chat_turn_impl", generate)
    assert service.process_chat_turn(engine, session_id=9, user_content=" Привет ") == ("user", "assistant")
    assert "turn_status" in str(conn.execute.call_args.args[0])


def test_existing_pending_prevents_duplicate_request(monkeypatch):
    engine, conn = _engine(pending=True)
    generate = MagicMock()
    monkeypatch.setattr(service, "_process_chat_turn_impl", generate)
    with pytest.raises(service.ChatTurnInProgressError):
        service.process_chat_turn(engine, session_id=9, user_content="тест")
    generate.assert_not_called()
    assert conn.execute.call_count == 3


def test_failed_generation_marks_saved_message(monkeypatch):
    engine, conn = _engine()
    conn.execute.side_effect = [*conn.execute.side_effect, MagicMock()]
    monkeypatch.setattr(service, "_process_chat_turn_impl", MagicMock(side_effect=RuntimeError("failure")))
    with pytest.raises(RuntimeError, match="failure"):
        service.process_chat_turn(engine, session_id=9, user_content="тест")
    assert "turn_status" in str(conn.execute.call_args.args[0])
    assert conn.execute.call_args.args[1] == {"id": 41}
