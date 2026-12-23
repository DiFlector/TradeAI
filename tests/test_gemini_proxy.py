from unittest.mock import Mock

import pytest

from tradeai_shared.llm_client import GeminiProvider, LLMError, LLMMessage


def test_gemini_proxy_failure_does_not_fall_back_to_direct(monkeypatch):
    monkeypatch.setenv("GEMINI_HTTPS_PROXY", "http://gemini-proxy:7890")
    handler = Mock()
    opener = Mock()
    opener.open.side_effect = OSError("proxy unavailable")
    build = Mock(return_value=opener)
    direct = Mock()
    monkeypatch.setattr("urllib.request.ProxyHandler", handler)
    monkeypatch.setattr("urllib.request.build_opener", build)
    monkeypatch.setattr("urllib.request.urlopen", direct)

    with pytest.raises(LLMError, match="proxy unavailable"):
        GeminiProvider(api_key="test").generate([LLMMessage("user", "test")])

    handler.assert_called_once_with({"https": "http://gemini-proxy:7890"})
    direct.assert_not_called()
