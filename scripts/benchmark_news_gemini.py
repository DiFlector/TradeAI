"""Сравнение на заранее размеченной выборке; не создаёт торговых сигналов.

Запускать в ai-worker с read-only снимком и существующим quota guard. Результаты
дописываются по одному, чтобы прерванный эксперимент не терял уже полученные ответы.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import create_engine

from tradeai_ai_worker.market_scanner import load_whitelist_pairs
from tradeai_ai_worker.news_advisory import (
    NewsAdvisory, _ground_asset, _normalize_symbol, _require_russian, build_news_prompt,
)
from tradeai_shared.llm_client import LLMMessage, invoke_llm_with_quota


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", required=True, type=Path)
    parser.add_argument("--symbols", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--retry-from", type=Path, help="JSONL предыдущего прохода; успешные статьи не повторяются")
    args = parser.parse_args()
    if not os.getenv("GEMINI_HTTPS_PROXY", "").strip():
        raise RuntimeError("Для эксперимента требуется настроенный Gemini HTTPS proxy")
    raw_sample = args.sample.read_bytes()
    sample = json.loads(raw_sample)
    symbols = {x["id"]: x for x in json.loads(args.symbols.read_text())["items"]}
    if len(sample["items"]) != 24 or set(symbols) != {x["id"] for x in sample["items"]}:
        raise RuntimeError("Выборка и входные символы не совпадают с протоколом")
    retry_ids: set[int] | None = None
    by_id: dict[int, dict] = {}
    if args.retry_from:
        prior = [json.loads(line) for line in args.retry_from.read_text().splitlines() if line.strip()]
        by_id = {row["id"]: row for row in prior}
        retry_ids = {item["id"] for item in sample["items"]
                     if by_id.get(item["id"], {}).get("status") != "ready"}
    engine = create_engine(os.environ["DATABASE_URL"])
    allowed = set(load_whitelist_pairs("/configs/dry_run/freqtrade.config.json"))
    model = "gemini-3.5-flash-lite"
    schema = json.dumps(NewsAdvisory.model_json_schema(), ensure_ascii=False)
    sample_hash = hashlib.sha256(raw_sample).hexdigest()
    ordered_items = list(sample["items"])
    if retry_ids is not None:
        # Сначала статьи, которые предыдущий проход не смог отправить из-за cooldown.
        ordered_items.sort(key=lambda item: 0 if by_id.get(item["id"], {}).get("error_type") == "LLMQuotaExceededError"
                           else 1 if not by_id.get(item["id"]) else 2)
    with args.output.open("x", encoding="utf-8") as output:
        for item in ordered_items:
            if retry_ids is not None and item["id"] not in retry_ids:
                continue
            started = time.monotonic()
            row = {"id": item["id"], "sample_sha256": sample_hash, "model": model,
                   "at_utc": datetime.now(timezone.utc).isoformat()}
            try:
                prompt = build_news_prompt(item["title"], item["summary"], symbols[item["id"]]["possible_symbols"])
                prompt[0]["content"] += "\nJSON Schema для обязательного ответа:\n" + schema
                response = invoke_llm_with_quota(
                    engine, provider_name="gemini", model=model, category="manual",
                    messages=[LLMMessage(role=p["role"], content=p["content"]) for p in prompt],
                    json_mode=True, use_web_search=False, temperature=0.1, estimated_tokens=1800,
                    max_retries=1, fallback_models=[], timeout=60,
                )
                # Учитываем токены даже если последующая проверка схемы не прошла.
                row.update(prompt_tokens=response.prompt_tokens, completion_tokens=response.completion_tokens,
                           actual_model=response.model)
                result = NewsAdvisory.model_validate_json(response.text)
                _require_russian(result)
                if result.impact == "uncertain":
                    result.significance = None
                unique = {}
                for asset in result.assets:
                    symbol = _normalize_symbol(asset.symbol, allowed)
                    if symbol and symbol not in unique:
                        asset.symbol = symbol
                        unique[symbol] = _ground_asset(asset, item["title"], item["summary"])[0]
                result.assets = list(unique.values())
                row.update(status="ready", payload=result.model_dump())
            except Exception as exc:
                row.update(status="error", error_type=type(exc).__name__)
            row["elapsed_seconds"] = round(time.monotonic() - started, 2)
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
            print(json.dumps({"id": item["id"], "status": row["status"],
                              "elapsed_seconds": row["elapsed_seconds"]}, ensure_ascii=False), flush=True)
            if row.get("error_type") in ("LLMQuotaExceededError", "LLMUnavailableError", "LLMRateLimitError"):
                break  # Соблюдаем cooldown/квоту; оставшиеся статьи не считаем отправленными.
    engine.dispose()


if __name__ == "__main__":
    main()
