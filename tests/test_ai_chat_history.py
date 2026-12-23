from tradeai_backend.ai_chat_service import _bounded_chat_history


def row(role, content, **metadata):
    return {"role": role, "content": content, "context_summary": metadata}


def test_history_keeps_recent_complete_turns_in_chronological_order():
    rows = [item for i in reversed(range(12)) for item in (row("assistant", f"a{i}"), row("user", f"q{i}"))]
    result = _bounded_chat_history(rows, max_bytes=1000)
    assert [(m.role, m.content) for m in result] == [
        item for i in range(12) for item in (("user", f"q{i}"), ("assistant", f"a{i}"))
    ]


def test_history_budget_keeps_contiguous_recent_pairs_and_utf8_safe():
    rows = [row("assistant", "ответ 2"), row("user", "вопрос 2"), row("assistant", "ответ 1"), row("user", "вопрос 1")]
    limit = len("ответ 2вопрос 2".encode())
    assert [m.content for m in _bounded_chat_history(rows, max_bytes=limit)] == ["вопрос 2", "ответ 2"]
    truncated = _bounded_chat_history(rows, max_bytes=8)
    assert len(truncated) == 2
    assert sum(len(m.content.encode()) for m in truncated) <= 8


def test_excludes_failed_turns_and_incomplete_rows():
    rows = [row("user", "pending"), row("assistant", "failure", history_exclude=True), row("user", "q", history_exclude=True), row("assistant", "ok"), row("user", "original")]
    assert [(m.role, m.content) for m in _bounded_chat_history(rows, max_bytes=1000)] == [("user", "original"), ("assistant", "ok")]
