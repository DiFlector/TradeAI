from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest

from tradeai_backend.auth import verify_session_token
from tradeai_mcp.client import (
    TradeAIAPIError,
    TradeAIClient,
    annotate_msk_timestamps,
    create_operator_session_token,
    redact_text,
)
from tradeai_mcp.config import MCPSettings, load_settings
from tradeai_mcp.server import TradeAIMCPServer


class MockTradeAIClient(TradeAIClient):
    """Мок HTTP-клиента без сетевых обращений для юнит-тестов MCP."""

    def __init__(self, settings: MCPSettings, routes: dict[tuple[str, str], Any] | None = None) -> None:
        super().__init__(settings)
        self.routes = routes or {}
        self.calls: list[dict[str, Any]] = []

    def request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        require_auth: bool = False,
        mutating: bool = False,
        timeout: float | None = None,
    ) -> Any:
        if mutating and self.settings.read_only:
            raise TradeAIAPIError(
                "MCP-сервер запущен в режиме TRADEAI_MCP_READ_ONLY=true: мутирующие действия запрещены.",
                status_code=403,
            )
        if (require_auth or mutating) and not self.settings.can_authenticate:
            raise TradeAIAPIError("Авторизация оператора не настроена для MCP.", status_code=401)

        self.calls.append(
            {
                "method": method.upper(),
                "path": path,
                "params": params,
                "json_body": json_body,
                "require_auth": require_auth,
                "mutating": mutating,
                "timeout": timeout,
            }
        )
        key = (method.upper(), path)
        if key not in self.routes:
            raise TradeAIAPIError(f"Unexpected route in test: {key}", status_code=404)
        outcome = self.routes[key]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _make_settings(
    tmp_path: Path,
    *,
    read_only: bool = False,
    secret: str = "test_session_secret_1234567890",
) -> MCPSettings:
    repo_root = Path("/configs").parent if Path("/configs/dry_run/freqtrade.config.json").is_file() else Path(__file__).resolve().parents[1]
    return MCPSettings(
        api_url="http://127.0.0.1:8100",
        repo_root=repo_root,
        env_file=None,
        operator_name="diflector_mcp",
        auth_session_secret=secret,
        read_only=read_only,
        timeout_sec=10.0,
        long_timeout_sec=60.0,
    )


def test_session_token_compatible_with_backend_auth() -> None:
    secret = "unit_test_hmac_secret_abcdef123456"
    token = create_operator_session_token("diflector_mcp", secret, ttl_seconds=300)
    verified_user = verify_session_token(token, secret)
    assert verified_user == "diflector_mcp"
    assert verify_session_token(token, "wrong_secret") is None


def test_load_settings_reads_only_allowed_dotenv_keys(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "AUTH_USERNAME=tester\n"
        "AUTH_SESSION_SECRET='super_secret_value_123'\n"
        "GEMINI_API_KEY=must_not_be_loaded\n",
        encoding="utf-8",
    )
    settings = load_settings(
        {
            "TRADEAI_API_URL": "http://127.0.0.1:8100/",
            "TRADEAI_ENV_FILE": str(env_file),
            "TRADEAI_REPO_ROOT": str(tmp_path),
            "TRADEAI_MCP_READ_ONLY": "true",
        }
    )
    assert settings.api_url == "http://127.0.0.1:8100"
    assert settings.operator_name == "tester_mcp"
    assert settings.auth_session_secret == "super_secret_value_123"
    assert settings.read_only is True
    assert settings.can_authenticate is True
    assert settings.can_mutate is False
    summary = settings.redacted_summary()
    assert "super_secret_value_123" not in json.dumps(summary)


def test_secret_redaction_masks_tokens_and_cookies() -> None:
    secret = "my_very_secret_hmac_key_999"
    raw = (
        f"Error with {secret} and Cookie tradeai_session=diflector_mcp:123:deadbeef; "
        "Authorization: Bearer abc123xyz"
    )
    masked = redact_text(raw, (secret,))
    assert secret not in masked
    assert "deadbeef" not in masked
    assert "abc123xyz" not in masked
    assert "***REDACTED***" in masked


def test_msk_timestamp_annotation_preserves_utc_and_adds_msk() -> None:
    payload = {
        "updated_at": "2026-12-01T18:00:00Z",
        "nested": [{"created_at": "2026-12-01T00:15:30+00:00", "name": "btc"}],
    }
    annotated = annotate_msk_timestamps(payload)
    assert annotated["updated_at"] == "2026-12-01T18:00:00Z"
    assert annotated["updated_at_msk"] == "2026-12-01 21:00:00 МСК"
    assert annotated["nested"][0]["created_at_msk"] == "2026-12-01 03:15:30 МСК"


def test_mcp_protocol_handshake_and_catalogs(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    client = MockTradeAIClient(settings)
    server = TradeAIMCPServer(settings=settings, client=client)

    init_resp = server.handle_message(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}}
    )
    assert init_resp is not None
    assert init_resp["result"]["protocolVersion"] == "2025-03-26"
    assert init_resp["result"]["serverInfo"]["name"] == "tradeai"

    # Notification (без id) не должна возвращать ответ
    assert server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    ping_resp = server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "ping"})
    assert ping_resp == {"jsonrpc": "2.0", "id": 2, "result": {}}

    tools_resp = server.handle_message({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
    tool_names = [t["name"] for t in tools_resp["result"]["tools"]]
    assert len(tool_names) == 37
    assert "tradeai_get_full_overview" in tool_names
    assert "tradeai_get_symbol_dossier" in tool_names
    assert "tradeai_get_news_trade_risk" in tool_names
    assert "tradeai_get_ai_entry_diagnostics" in tool_names
    assert "tradeai_set_kill_switch" in tool_names

    # Жёсткая проверка безопасности: нет запрещённых торговых/live/withdraw/secret инструментов
    forbidden_fragments = ("place_order", "cancel_order", "withdraw", "enable_live", "margin", "futures", "dump_env")
    for name in tool_names:
        for forbidden in forbidden_fragments:
            assert forbidden not in name

    res_resp = server.handle_message({"jsonrpc": "2.0", "id": 4, "method": "resources/list"})
    assert len(res_resp["result"]["resources"]) == 6

    prompts_resp = server.handle_message({"jsonrpc": "2.0", "id": 5, "method": "prompts/list"})
    assert len(prompts_resp["result"]["prompts"]) == 3


def test_read_only_mode_blocks_mutations_and_allows_reads(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, read_only=True)
    client = MockTradeAIClient(
        settings,
        routes={("GET", "/healthz"): {"status": "ok", "dry_run": True, "trading_mode": "spot"}},
    )
    server = TradeAIMCPServer(settings=settings, client=client)

    ok_resp = server.handle_message(
        {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "tradeai_get_health", "arguments": {}}}
    )
    assert ok_resp["result"]["isError"] is False

    blocked_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {"name": "tradeai_set_kill_switch", "arguments": {"active": True}},
        }
    )
    assert blocked_resp["result"]["isError"] is True
    assert "TRADEAI_MCP_READ_ONLY=true" in blocked_resp["result"]["content"][0]["text"]


def test_composite_full_overview_graceful_degradation(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    client = MockTradeAIClient(
        settings,
        routes={
            ("GET", "/healthz"): {"status": "ok", "dry_run": True},
            ("GET", "/api/v1/system/status"): {"status": "ok", "config_snapshot": {"secret": "hidden"}},
            ("GET", "/api/v1/settings"): {"kill_switch_active": False, "dry_run_entries_enabled": True},
            ("GET", "/api/v1/risk/admission"): {"state": "ready", "risk_ready": True, "reported_at": "2026-12-01T12:00:00Z"},
            ("GET", "/api/v1/portfolio/summary"): {"total_balance": 1000.0, "trades": []},
            ("GET", "/api/v1/news/sentiment-summary"): TradeAIAPIError("temporary 503", status_code=503),
            ("GET", "/api/v1/ai/quota"): {"items": []},
            ("GET", "/api/v1/scanner/latest"): {"run": {"id": 1}, "items": [{"symbol": "BTC/USDT", "score": 82}]},
        },
    )
    server = TradeAIMCPServer(settings=settings, client=client)

    resp = server.handle_message(
        {"jsonrpc": "2.0", "id": 20, "method": "tools/call", "params": {"name": "tradeai_get_full_overview", "arguments": {}}}
    )
    assert resp["result"]["isError"] is False
    data = json.loads(resp["result"]["content"][0]["text"])
    assert data["health"]["status"] == "ok"
    assert "config_snapshot" not in data["system_status"]
    assert data["risk_admission"]["reported_at_msk"] == "2026-12-01 15:00:00 МСК"
    assert "news_sentiment" in data["partial_errors"]
    assert data["scanner_top5"]["top_items"][0]["symbol"] == "BTC/USDT"


def test_symbol_dossier_normalizes_symbol_and_aggregates(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    client = MockTradeAIClient(
        settings,
        routes={
            ("GET", "/api/v1/scanner/symbol/BTC/USDT"): {"symbol": "BTC/USDT", "score": 75},
            ("GET", "/api/v1/ai/gate/BTC/USDT"): {"allowed": True, "mode": "veto"},
            ("GET", "/api/v1/ai/analyses"): [{"id": 1, "symbol": "BTC/USDT", "action": "HOLD"}],
            ("GET", "/api/v1/news"): [],
            ("GET", "/api/v1/market/candles"): {
                "pair": "BTC/USDT",
                "timeframe": "4h",
                "candles": [{"high": 100.0, "low": 90.0}, {"high": 105.0, "low": 95.0}],
            },
            ("GET", "/api/v1/portfolio/summary"): {
                "trades": [{"id": 1, "pair": "BTC/USDT"}, {"id": 2, "pair": "ETH/USDT"}]
            },
        },
    )
    server = TradeAIMCPServer(settings=settings, client=client)

    resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 21,
            "method": "tools/call",
            "params": {"name": "tradeai_get_symbol_dossier", "arguments": {"symbol": "btcusdt"}},
        }
    )
    assert resp["result"]["isError"] is False
    data = json.loads(resp["result"]["content"][0]["text"])
    assert data["symbol"] == "BTC/USDT"
    assert data["candles_summary"]["period_high"] == 105.0
    assert data["candles_summary"]["period_low"] == 90.0
    assert len(data["trades_for_symbol"]) == 1


def test_verify_config_guard_dry_run(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    client = MockTradeAIClient(settings)
    server = TradeAIMCPServer(settings=settings, client=client)

    resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 30,
            "method": "tools/call",
            "params": {"name": "tradeai_verify_config_guard", "arguments": {"environment": "dry_run"}},
        }
    )
    assert resp["result"]["isError"] is False
    data = json.loads(resp["result"]["content"][0]["text"])
    assert data["ok"] is True
    assert data["dry_run"] is True
    assert data["trading_mode"] == "spot"
    assert data["live_keys_present"] is False


def test_stdio_loop_handles_invalid_json_and_requests(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    client = MockTradeAIClient(settings)
    server = TradeAIMCPServer(settings=settings, client=client)

    stdin = io.StringIO(
        "not-valid-json\n"
        + json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"})
        + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "prompts/get", "params": {"name": "risk_audit"}})
        + "\n"
    )
    stdout = io.StringIO()
    stderr = io.StringIO()
    server.serve_stdio(stdin=stdin, stdout=stdout, stderr=stderr)

    lines = [json.loads(line) for line in stdout.getvalue().strip().splitlines()]
    assert len(lines) == 3
    assert lines[0]["error"]["code"] == -32700
    assert lines[1]["result"] == {}
    assert "tradeai_verify_config_guard" in lines[2]["result"]["messages"][0]["content"]["text"]


def test_update_runtime_settings_accepts_hybrid_mode(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    client = MockTradeAIClient(
        settings,
        routes={("PATCH", "/api/v1/settings"): {"ai_signal_mode": "hybrid", "dry_run": True}},
    )
    server = TradeAIMCPServer(settings=settings, client=client)
    resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 40,
            "method": "tools/call",
            "params": {"name": "tradeai_update_runtime_settings", "arguments": {"ai_signal_mode": "hybrid"}},
        }
    )
    assert resp["result"]["isError"] is False
    assert client.calls[-1]["json_body"] == {"ai_signal_mode": "hybrid"}
