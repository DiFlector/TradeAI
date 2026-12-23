from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

DEFAULT_API_URL = "http://127.0.0.1:8100"
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TIMEOUT_SEC = 30.0
DEFAULT_LONG_TIMEOUT_SEC = 120.0


def _parse_bool(raw: str | None, default: bool = False) -> bool:
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_float(raw: str | None, default: float) -> float:
    if raw is None or not raw.strip():
        return default
    try:
        val = float(raw)
        return val if val > 0 else default
    except ValueError:
        return default


def parse_dotenv_keys(env_path: Path, allowed_keys: frozenset[str]) -> dict[str, str]:
    """Безопасно извлекает только явно разрешённые ключи из локального .env."""
    if not env_path.is_file():
        return {}

    extracted: dict[str, str] = {}
    try:
        content = env_path.read_text(encoding="utf-8")
    except OSError:
        return {}

    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key not in allowed_keys:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        extracted[key] = value

    return extracted


@dataclass(frozen=True)
class MCPSettings:
    api_url: str
    repo_root: Path
    env_file: Path | None
    operator_name: str
    auth_session_secret: str
    read_only: bool
    timeout_sec: float
    long_timeout_sec: float

    @property
    def can_authenticate(self) -> bool:
        return bool(self.auth_session_secret and self.operator_name)

    @property
    def can_mutate(self) -> bool:
        return not self.read_only and self.can_authenticate

    def redacted_summary(self) -> dict[str, object]:
        return {
            "api_url": self.api_url,
            "repo_root": str(self.repo_root),
            "env_file_configured": self.env_file is not None,
            "operator_name": self.operator_name,
            "auth_configured": self.can_authenticate,
            "read_only": self.read_only,
            "timeout_sec": self.timeout_sec,
            "long_timeout_sec": self.long_timeout_sec,
        }


def load_settings(env: Mapping[str, str] | None = None) -> MCPSettings:
    source = env if env is not None else os.environ
    api_url = (source.get("TRADEAI_API_URL") or DEFAULT_API_URL).strip().rstrip("/")
    repo_root = Path(source.get("TRADEAI_REPO_ROOT") or str(DEFAULT_REPO_ROOT)).resolve()

    env_file_raw = source.get("TRADEAI_ENV_FILE")
    env_file: Path | None
    if env_file_raw is not None:
        env_file = Path(env_file_raw).expanduser().resolve() if env_file_raw.strip() else None
    else:
        candidate = repo_root / ".env"
        env_file = candidate if candidate.is_file() else None

    dotenv_values = (
        parse_dotenv_keys(env_file, frozenset({"AUTH_USERNAME", "AUTH_SESSION_SECRET"}))
        if env_file is not None
        else {}
    )

    auth_username = (
        source.get("AUTH_USERNAME")
        or dotenv_values.get("AUTH_USERNAME")
        or "diflector"
    ).strip()
    raw_operator = (source.get("TRADEAI_MCP_OPERATOR") or f"{auth_username}_mcp").strip()
    # В auth.py разделитель токена — ':', поэтому убираем двоеточия из имени оператора.
    operator_name = raw_operator.replace(":", "_") or "tradeai_mcp"

    auth_session_secret = (
        source.get("AUTH_SESSION_SECRET")
        or dotenv_values.get("AUTH_SESSION_SECRET")
        or ""
    ).strip()

    read_only = _parse_bool(source.get("TRADEAI_MCP_READ_ONLY"), default=False)
    timeout_sec = _parse_float(source.get("TRADEAI_MCP_TIMEOUT_SEC"), DEFAULT_TIMEOUT_SEC)
    long_timeout_sec = _parse_float(
        source.get("TRADEAI_MCP_LONG_TIMEOUT_SEC"),
        DEFAULT_LONG_TIMEOUT_SEC,
    )

    return MCPSettings(
        api_url=api_url,
        repo_root=repo_root,
        env_file=env_file,
        operator_name=operator_name,
        auth_session_secret=auth_session_secret,
        read_only=read_only,
        timeout_sec=timeout_sec,
        long_timeout_sec=long_timeout_sec,
    )
