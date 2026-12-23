import pytest

from tradeai_backend.ai_chat_service import _chat_language_rule, _persistent_language_request


@pytest.mark.parametrize(("message", "language"), [
    ("На весь этот чат отвечай на английском", "английском"),
    ("В этом диалоге говори на немецком языке", "немецком"),
    ("Дальше пиши по-французски", "французски"),
    ("From now on respond in Spanish", "spanish"),
    ("Всегда отвечай на русском", "русском"),
    ("Отвечай всегда на русском, кроме этого сообщения на английском", "русском"),
])
def test_explicit_chat_language_selection(message, language):
    assert _persistent_language_request(message) == language


@pytest.mark.parametrize("message", [
    "Ответь на английском", "Переведи эту фразу на французский",
    "Только в этом ответе отвечай на испанском", "Не отвечай на английском в этом чате",
])
def test_one_off_or_negative_request_does_not_change_preference(message):
    assert _persistent_language_request(message) is None


def test_stored_language_survives_subsequent_questions_and_single_answer_override():
    new_language, initial_rule = _chat_language_rule(None, "Весь этот чат отвечай на английском")
    assert new_language == "английском" and "English" in initial_rule
    for question in ["Привет"] * 10 + ["Ответь на немецком только в этом сообщении", "Продолжай"]:
        change, rule = _chat_language_rule(new_language, question)
        assert change is None
        assert "English" in rule
    change, rule = _chat_language_rule(new_language, "Теперь всегда отвечай на русском")
    assert change == "русском" and "Russian" in rule


def test_default_rule_is_russian():
    changed, rule = _chat_language_rule(None, "Привет")
    assert changed is None and "Russian" in rule
