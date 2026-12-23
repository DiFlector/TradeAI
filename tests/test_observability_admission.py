from __future__ import annotations

from datetime import datetime, timezone
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

from tradeai_backend.db import get_db_connection
from tradeai_backend.main import app, require_operator


class FakeResult:
    def __init__(self, rows):
        self.rows = rows

    def mappings(self):
        return self

    def first(self):
        return self.rows[0] if self.rows else None

    def all(self):
        return self.rows

    def __iter__(self):
        return iter(self.rows)


class FakeConnection:
    def __init__(self, rows):
        self.results = list(rows)
        self.calls = []

    def execute(self, query, params=None):
        self.calls.append((str(query), params))
        return FakeResult(self.results.pop(0))


@pytest.fixture(autouse=True)
def clear_overrides():
    yield
    app.dependency_overrides.pop(get_db_connection, None)
    app.dependency_overrides.pop(require_operator, None)


@pytest.mark.parametrize("row", [
    {"kill_switch_active": False, "dry_run_entries_enabled": True, "ai_signal_mode": "veto"},
    {"kill_switch_active": False, "dry_run_entries_enabled": True, "ai_signal_mode": "invalid"},
    None,
])
def test_admission_is_never_inferred_from_settings(row):
    conn = FakeConnection([[row] if row is not None else []])
    app.dependency_overrides[get_db_connection] = lambda: conn
    response = TestClient(app).get("/api/v1/risk/admission")
    assert response.status_code == 200
    result = response.json()
    assert result["entry_allowed"] is False
    assert result["state"] == "unknown"
    assert result["reasons"]
    if row is None:
        assert result["operator_entries_enabled"] is None
        assert result["kill_switch_active"] is None
    if row is not None and row["ai_signal_mode"] == "invalid":
        assert result["ai_signal_mode"] is None


@pytest.mark.parametrize("status", ["requested", "running", "failed"])
def test_scanner_run_pending_or_failed_does_not_return_other_results(status):
    run = {"id": 8, "exchange": "bybit", "timeframe": "4h", "pairs_scanned": 0,
           "duration_ms": 0, "status": status, "error_message": "ошибка" if status == "failed" else "",
           "created_at": datetime.now(timezone.utc)}
    conn = FakeConnection([[run]])
    app.dependency_overrides[get_db_connection] = lambda: conn
    response = TestClient(app).get("/api/v1/scanner/runs/8")
    assert response.status_code == 200
    assert response.json()["run"]["id"] == 8
    assert response.json()["run"]["status"] == status
    assert response.json()["items"] == []
    assert len(conn.calls) == 1
    assert conn.calls[0][1] == {"run_id": 8}


def test_scanner_run_results_are_bound_to_requested_run():
    now = datetime.now(timezone.utc)
    run = {"id": 8, "exchange": "bybit", "timeframe": "4h", "pairs_scanned": 1,
           "duration_ms": 10, "status": "completed", "error_message": "", "created_at": now}
    item = {"id": 1, "run_id": 8, "symbol": "BTC/USDT", "timeframe": "4h", "price": 60000,
            "change_24h_pct": None, "volume_24h_usdt": None, "spread_pct": None, "score": 50,
            "market_regime": "sideways", "tags": [], "reasons": [], "indicators": {}, "levels": {},
            "created_at": now}
    conn = FakeConnection([[run], [item]])
    app.dependency_overrides[get_db_connection] = lambda: conn
    response = TestClient(app).get("/api/v1/scanner/runs/8")
    assert response.status_code == 200
    assert response.json()["items"][0]["run_id"] == 8
    assert conn.calls[1][1] == {"run_id": 8}


def test_scanner_run_missing_returns_404():
    app.dependency_overrides[get_db_connection] = lambda: FakeConnection([[]])
    assert TestClient(app).get("/api/v1/scanner/runs/500").status_code == 404


@pytest.mark.parametrize("row", [None, {
    "kill_switch_active": False, "dry_run_entries_enabled": True, "ai_signal_mode": "off",
    "max_open_trades": 1, "max_daily_loss_pct": float("nan"), "max_drawdown_pct": 10.0,
    "auto_refresh_sec": 15, "updated_by": "system", "updated_at": None,
}])
def test_missing_or_corrupt_settings_cannot_enable_entries(row):
    app.dependency_overrides[get_db_connection] = lambda: FakeConnection([[row] if row is not None else []])
    assert TestClient(app).get("/api/v1/settings").status_code == 503


def test_settings_patch_does_not_create_permissive_defaults(monkeypatch):
    from tradeai_backend import main as main_module

    conn = FakeConnection([[]])
    class FakeEngine:
        @contextmanager
        def begin(self):
            yield conn
    monkeypatch.setattr(main_module, "get_engine", lambda: FakeEngine())
    app.dependency_overrides[require_operator] = lambda: "operator"
    result = TestClient(app).patch("/api/v1/settings", json={"dry_run_entries_enabled": True})
    assert result.status_code == 503
    assert len(conn.calls) == 1


def test_system_status_does_not_claim_kill_switch_is_off_when_row_missing(monkeypatch):
    from tradeai_backend import main as main_module
    from tradeai_shared.config_guard import SafetyReport

    report = SafetyReport(ok=True, environment="dry_run", dry_run=True, trading_mode="spot",
                          exchange_name="bybit", pair_whitelist=["BTC/USDT"], live_keys_present=False, errors=[])
    monkeypatch.setattr(main_module, "_load_safety_state", lambda: ({}, report))
    monkeypatch.setattr(main_module, "check_db_health", lambda: True)
    async def ping():
        return {"status": "healthy", "details": {}}
    monkeypatch.setattr(main_module, "ping_freqtrade", ping)
    app.dependency_overrides[get_db_connection] = lambda: FakeConnection([[], []])
    result = TestClient(app).get("/api/v1/system/status")
    assert result.status_code == 200
    assert result.json()["kill_switch_active"] is None
    assert result.json()["status"] == "degraded"
