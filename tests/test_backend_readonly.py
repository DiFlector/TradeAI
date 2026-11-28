from __future__ import annotations

from fastapi.routing import APIRoute

from tradeai_backend.main import app


def test_backend_exposes_only_readonly_get_routes() -> None:
    """Backend в MVP строго read-only: ни одного POST/PUT/PATCH/DELETE маршрута."""
    mutating_methods = {"POST", "PUT", "PATCH", "DELETE"}
    for route in app.routes:
        if isinstance(route, APIRoute):
            overlap = mutating_methods.intersection(route.methods or set())
            assert not overlap, f"Найден мутирующий маршрут {route.path}: {overlap}"
