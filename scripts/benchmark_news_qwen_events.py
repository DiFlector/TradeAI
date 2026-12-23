"""Исследовательская проверка нового классификатора, без записи сигналов или сделок."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from tradeai_ai_worker.market_scanner import load_whitelist_pairs
from tradeai_ai_worker.news_trade_events import analyze_news_event_locally
from tradeai_shared.news_event_policy import NEWS_EVENT_MODEL, NEWS_EVENT_VERSION, evaluate_news_event, resolve_news_event_decisions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", required=True, type=Path)
    parser.add_argument("--symbols", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    raw = args.sample.read_bytes()
    sample = json.loads(raw)
    symbols = {x["id"]: x for x in json.loads(args.symbols.read_text())["items"]}
    if len(sample["items"]) != 24 or set(symbols) != {x["id"] for x in sample["items"]}:
        raise RuntimeError("Выборка не соответствует протоколу")
    allowed = set(load_whitelist_pairs("/configs/dry_run/freqtrade.config.json"))
    with args.output.open("x", encoding="utf-8") as output:
        for item in sample["items"]:
            started = time.monotonic()
            row = {"id": item["id"], "sample_sha256": hashlib.sha256(raw).hexdigest(),
                   "model": NEWS_EVENT_MODEL, "version": NEWS_EVENT_VERSION,
                   "at_utc": datetime.now(timezone.utc).isoformat()}
            try:
                result = analyze_news_event_locally(item["title"], item["summary"],
                                                    symbols[item["id"]]["possible_symbols"])
                decisions = [d.model_dump() for d in resolve_news_event_decisions([
                    evaluate_news_event(e, title=item["title"], summary=item["summary"], allowed_symbols=allowed)
                    for e in result.events])]
                row.update(status="ready", payload=result.model_dump(), decisions=decisions)
            except Exception as exc:
                row.update(status="error", error_type=type(exc).__name__)
            row["elapsed_seconds"] = round(time.monotonic()-started, 2)
            output.write(json.dumps(row, ensure_ascii=False)+"\n")
            output.flush()
            print(json.dumps({"id": row["id"], "status": row["status"],
                              "elapsed_seconds": row["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
