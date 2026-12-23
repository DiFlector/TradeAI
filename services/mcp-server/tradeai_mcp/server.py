from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, TextIO

# Гарантируем импорт tradeai_mcp при прямом запуске `python3 -u .../tradeai_mcp/server.py`
_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_ROOT))

from tradeai_mcp import __version__
from tradeai_mcp.client import TradeAIAPIError, TradeAIClient, redact_text
from tradeai_mcp.config import MCPSettings, load_settings
from tradeai_mcp.prompts import build_prompt_registry, render_prompt
from tradeai_mcp.resources import build_resource_registry, read_resource
from tradeai_mcp.tools import build_tool_registry, execute_tool

SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL_VERSION = "2025-03-26"

SERVER_INSTRUCTIONS = (
    "TradeAI MCP предоставляет полный доступ к наблюдаемости и безопасному взаимодействию "
    "с исследовательским AI-трейдером TradeAI строго в режиме dry-run + spot. "
    "Инструменты размещения/отмены реальных ордеров и включения live отсутствуют. "
    "Все временные метки дублируются в московском времени (МСК, Europe/Moscow, UTC+3)."
)


class TradeAIMCPServer:
    """Stdio JSON-RPC 2.0 MCP-сервер для TradeAI (без внешних зависимостей)."""

    def __init__(
        self,
        settings: MCPSettings | None = None,
        client: TradeAIClient | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.client = client or TradeAIClient(self.settings)
        self.tools = build_tool_registry()
        self.resources = build_resource_registry()
        self.prompts = build_prompt_registry()

    def _error_response(
        self,
        req_id: Any,
        code: int,
        message: str,
        data: Any = None,
    ) -> dict[str, Any]:
        err: dict[str, Any] = {"code": code, "message": message}
        if data is not None:
            err["data"] = data
        return {"jsonrpc": "2.0", "id": req_id, "error": err}

    def _ok_response(self, req_id: Any, result: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def handle_message(self, message: dict[str, Any]) -> dict[str, Any] | None:
        method = message.get("method")
        req_id = message.get("id")
        params = message.get("params") if isinstance(message.get("params"), dict) else {}

        # JSON-RPC уведомления (без id) не требуют ответа.
        if req_id is None:
            return None

        if not isinstance(method, str) or not method:
            return self._error_response(req_id, -32600, "Invalid Request: missing method")

        if method == "initialize":
            client_version = params.get("protocolVersion")
            negotiated = (
                client_version
                if isinstance(client_version, str) and client_version in SUPPORTED_PROTOCOL_VERSIONS
                else DEFAULT_PROTOCOL_VERSION
            )
            return self._ok_response(
                req_id,
                {
                    "protocolVersion": negotiated,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                        "prompts": {"listChanged": False},
                    },
                    "serverInfo": {
                        "name": "tradeai",
                        "version": __version__,
                    },
                    "instructions": SERVER_INSTRUCTIONS,
                },
            )

        if method == "ping":
            return self._ok_response(req_id, {})

        if method == "tools/list":
            return self._ok_response(
                req_id,
                {"tools": [tool.to_mcp_dict() for tool in self.tools.values()]},
            )

        if method == "tools/call":
            tool_name = params.get("name")
            arguments = params.get("arguments")
            if not isinstance(tool_name, str) or not tool_name:
                return self._error_response(req_id, -32602, "Invalid params: missing tool name")
            if arguments is not None and not isinstance(arguments, dict):
                return self._error_response(req_id, -32602, "Invalid params: arguments must be an object")

            try:
                result = execute_tool(self.tools, self.client, tool_name, arguments)
                payload_text = json.dumps(result, ensure_ascii=False, indent=2)
                return self._ok_response(
                    req_id,
                    {
                        "content": [{"type": "text", "text": payload_text}],
                        "isError": False,
                    },
                )
            except KeyError as exc:
                return self._error_response(req_id, -32602, str(exc))
            except (TradeAIAPIError, ValueError) as exc:
                safe_msg = redact_text(
                    str(exc),
                    (self.settings.auth_session_secret,) if self.settings.auth_session_secret else (),
                )
                return self._ok_response(
                    req_id,
                    {
                        "content": [{"type": "text", "text": safe_msg}],
                        "isError": True,
                    },
                )
            except Exception as exc:
                safe_msg = redact_text(
                    f"Внутренняя ошибка инструмента {tool_name} ({type(exc).__name__}): {exc}",
                    (self.settings.auth_session_secret,) if self.settings.auth_session_secret else (),
                )
                return self._ok_response(
                    req_id,
                    {
                        "content": [{"type": "text", "text": safe_msg}],
                        "isError": True,
                    },
                )

        if method == "resources/list":
            return self._ok_response(
                req_id,
                {"resources": [res.to_mcp_dict() for res in self.resources.values()]},
            )

        if method == "resources/read":
            uri = params.get("uri")
            if not isinstance(uri, str) or not uri:
                return self._error_response(req_id, -32602, "Invalid params: missing resource uri")
            try:
                return self._ok_response(req_id, read_resource(self.resources, self.client, uri))
            except KeyError as exc:
                return self._error_response(req_id, -32602, str(exc))
            except TradeAIAPIError as exc:
                return self._error_response(req_id, -32000, str(exc))

        if method == "prompts/list":
            return self._ok_response(
                req_id,
                {"prompts": [p.to_mcp_dict() for p in self.prompts.values()]},
            )

        if method == "prompts/get":
            prompt_name = params.get("name")
            prompt_args = params.get("arguments")
            if not isinstance(prompt_name, str) or not prompt_name:
                return self._error_response(req_id, -32602, "Invalid params: missing prompt name")
            try:
                return self._ok_response(
                    req_id,
                    render_prompt(prompt_name, prompt_args if isinstance(prompt_args, dict) else {}),
                )
            except KeyError as exc:
                return self._error_response(req_id, -32602, str(exc))

        return self._error_response(req_id, -32601, f"Method not found: {method}")

    def serve_stdio(
        self,
        stdin: TextIO = sys.stdin,
        stdout: TextIO = sys.stdout,
        stderr: TextIO = sys.stderr,
    ) -> None:
        for raw_line in stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError as exc:
                err_resp = self._error_response(None, -32700, f"Parse error: {exc.msg}")
                stdout.write(json.dumps(err_resp, ensure_ascii=False) + "\n")
                stdout.flush()
                continue

            if not isinstance(message, dict):
                err_resp = self._error_response(None, -32600, "Invalid Request: expected JSON object")
                stdout.write(json.dumps(err_resp, ensure_ascii=False) + "\n")
                stdout.flush()
                continue

            try:
                response = self.handle_message(message)
            except Exception as exc:
                stderr.write(f"[tradeai-mcp] unexpected error: {type(exc).__name__}\n")
                stderr.flush()
                response = self._error_response(
                    message.get("id"),
                    -32603,
                    f"Internal error: {type(exc).__name__}",
                )

            if response is not None:
                stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
                stdout.flush()


def main() -> None:
    server = TradeAIMCPServer()
    server.serve_stdio()


if __name__ == "__main__":
    main()
