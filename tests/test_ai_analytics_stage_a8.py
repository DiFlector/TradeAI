from __future__ import annotations

import pytest

from tradeai_backend.ai_chat_service import MODEL_ALIASES
from tradeai_shared.llm_client import (
    DeepSeekProvider,
    LLMMessage,
    LLMNotConfiguredError,
    build_provider,
    estimate_deepseek_cost_usd,
)


def test_deepseek_provider_registration_and_missing_key_error() -> None:
    prov = build_provider("deepseek")
    assert isinstance(prov, DeepSeekProvider)
    assert prov.provider_name == "deepseek"
    assert prov.chat_only is False

    unconfigured = DeepSeekProvider(api_key="")
    assert unconfigured.is_configured is False
    with pytest.raises(LLMNotConfiguredError):
        unconfigured.generate([LLMMessage(role="user", content="ping")], model="deepseek-chat")


def test_deepseek_cost_estimation() -> None:
    cost_chat = estimate_deepseek_cost_usd("deepseek-chat", prompt_tokens=100_000, completion_tokens=50_000)
    cost_reasoner = estimate_deepseek_cost_usd("deepseek-reasoner", prompt_tokens=100_000, completion_tokens=50_000)
    assert cost_chat > 0
    assert cost_reasoner > cost_chat


def test_chat_model_aliases_include_deepseek() -> None:
    assert MODEL_ALIASES["deepseek"] == ("deepseek", "deepseek-chat")
    assert MODEL_ALIASES["deepseek-chat"] == ("deepseek", "deepseek-chat")
    assert MODEL_ALIASES["deepseek-reasoner"] == ("deepseek", "deepseek-reasoner")
