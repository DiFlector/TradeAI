PYTHON ?= python3

.PHONY: up up-dry-run down logs ps build test verify-config verify-mcp

up:
	docker compose up -d

up-dry-run:
	docker compose --profile dry-run up -d

down:
	docker compose --profile dry-run down

logs:
	docker compose --profile dry-run logs -f --tail=100

ps:
	docker compose --profile dry-run ps

build:
	docker compose --profile dry-run build

verify-config:
	@if $(PYTHON) -c "import pydantic" >/dev/null 2>&1; then \
		PYTHONPATH=services/shared $(PYTHON) -m tradeai_shared.config_guard --config configs/dry_run/freqtrade.config.json --env dry_run && \
		PYTHONPATH=services/shared $(PYTHON) -m tradeai_shared.config_guard --config configs/research/freqtrade.config.json --env research; \
	else \
		ENV_ARGS=""; \
		for k in $$($(PYTHON) -c 'import os; print(" ".join(k for k in os.environ if k.startswith("FREQTRADE__")))'); do \
			ENV_ARGS="$$ENV_ARGS -e $$k"; \
		done; \
		CMD="python -m tradeai_shared.config_guard --config /configs/dry_run/freqtrade.config.json --env dry_run && python -m tradeai_shared.config_guard --config /configs/research/freqtrade.config.json --env research"; \
		if docker compose ps --status running --services 2>/dev/null | grep -qx backend; then \
			docker compose exec -T $$ENV_ARGS backend sh -c "$$CMD"; \
		else \
			docker compose run --rm --no-deps -T $$ENV_ARGS -v "$(CURDIR)/configs:/configs:ro" -v "$(CURDIR)/services/shared/tradeai_shared:/opt/tradeai_shared/tradeai_shared:ro" backend sh -c "$$CMD"; \
		fi; \
	fi

verify-mcp:
	printf '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}\n{"jsonrpc":"2.0","id":2,"method":"tools/list"}\n' | PYTHONPATH=services/mcp-server python3 -u services/mcp-server/tradeai_mcp/server.py

test:
	PYTHONPATH=services/shared:services/backend:services/ai-worker:services/mcp-server python3 -m pytest tests/ -v
