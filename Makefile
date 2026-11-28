.PHONY: up up-dry-run down logs ps build test verify-config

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
	PYTHONPATH=services/shared python3 -m tradeai_shared.config_guard --config configs/dry_run/freqtrade.config.json --env dry_run
	PYTHONPATH=services/shared python3 -m tradeai_shared.config_guard --config configs/research/freqtrade.config.json --env research

test:
	PYTHONPATH=services/shared:services/backend:services/ai-worker python3 -m pytest tests/ -v
