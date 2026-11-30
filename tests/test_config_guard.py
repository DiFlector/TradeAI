from __future__ import annotations

from pathlib import Path

import pytest

from tradeai_shared.config_guard import (
    ConfigGuardError,
    load_and_validate_config,
    redact_config,
    validate_effective_config,
)

ROOT = Path(__file__).resolve().parents[1]


def test_dry_run_and_research_configs_pass_guard() -> None:
    for env_name, rel_path in (
        ("dry_run", "configs/dry_run/freqtrade.config.json"),
        ("research", "configs/research/freqtrade.config.json"),
    ):
        _, report = load_and_validate_config([ROOT / rel_path], environment=env_name, env={})
        assert report.ok is True
        assert report.dry_run is True
        assert report.trading_mode == "spot"
        assert report.exchange_name == "bybit"
        assert report.live_keys_present is False
        assert "BTC/USDT" in report.pair_whitelist


def test_env_override_to_live_is_blocked() -> None:
    cfg = {
        "dry_run": True,
        "trading_mode": "spot",
        "exchange": {"name": "bybit", "key": "", "secret": "", "password": "", "pair_whitelist": ["BTC/USDT"]},
    }
    report = validate_effective_config(cfg, environment="dry_run", env={"FREQTRADE__DRY_RUN": "false"})
    assert report.ok is False
    assert any("dry_run" in e for e in report.errors)


def test_futures_or_margin_mode_is_blocked() -> None:
    cfg = {
        "dry_run": True,
        "trading_mode": "futures",
        "margin_mode": "isolated",
        "exchange": {"name": "bybit", "key": "", "secret": "", "password": "", "pair_whitelist": ["BTC/USDT:USDT"]},
    }
    report = validate_effective_config(cfg, environment="dry_run", env={})
    assert report.ok is False
    assert len(report.errors) >= 3


def test_live_keys_in_dry_run_are_blocked() -> None:
    cfg = {
        "dry_run": True,
        "trading_mode": "spot",
        "exchange": {
            "name": "bybit",
            "key": "fake-key",
            "secret": "",
            "password": "",
            "pair_whitelist": ["BTC/USDT"],
        },
    }
    report = validate_effective_config(cfg, environment="dry_run", env={})
    assert report.ok is False
    assert report.live_keys_present is True


def test_live_environment_is_blocked() -> None:
    with pytest.raises(ConfigGuardError):
        load_and_validate_config([ROOT / "configs/dry_run/freqtrade.config.json"], environment="live", env={})


def test_redact_config_masks_sensitive_fields() -> None:
    redacted = redact_config(
        {
            "exchange": {"name": "bybit", "key": "abc", "secret": "xyz", "password": ""},
            "api_server": {"jwt_secret_key": "topsecret", "username": "u"},
        }
    )
    assert redacted["exchange"]["key"] == "***REDACTED***"
    assert redacted["exchange"]["secret"] == "***REDACTED***"
    assert redacted["exchange"]["password"] == ""
    assert redacted["api_server"]["jwt_secret_key"] == "***REDACTED***"
    assert redacted["api_server"]["username"] == "u"
