"""Описательные метрики по заранее сохранённой небольшой выборке, не backtest."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from tradeai_shared.news_event_policy import (
    NewsEventAnalysis, evaluate_news_event, resolve_news_event_decisions, supports_virtual_exit,
)
from tradeai_shared.news_symbols import PAIR_ALIASES_CI


def load_jsonl(path: Path) -> dict[int, dict[str, Any]]:
    return {row["id"]: row for row in (json.loads(line) for line in path.read_text().splitlines() if line.strip())}


def score(ids: list[int], labels: dict[int, dict], predictions: dict[int, dict], *, qwen: bool) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    tone_by_label: dict[str, Counter[str]] = {}
    for news_id in ids:
        gold, record = labels[news_id], predictions.get(news_id, {})
        if record.get("status") != "ready" or not isinstance(record.get("payload"), dict):
            counts["unavailable"] += 1
            continue
        counts["ready"] += 1
        payload = record["payload"]
        tone = record.get("sentiment") if qwen else payload.get("sentiment")
        group = tone_by_label.setdefault(gold["tone"], Counter())
        group["count"] += 1
        if tone == gold["tone"]:
            counts["tone_matches"] += 1
            group["matches"] += 1
        predicted = {x.get("symbol"): x for x in payload.get("assets", []) if x.get("relation") == "direct"}
        expected = set(gold["assets"])
        counts["asset_tp"] += len(set(predicted) & expected)
        counts["asset_fp"] += len(set(predicted) - expected)
        counts["asset_fn"] += len(expected - set(predicted))
        for symbol, direction in gold["assets"].items():
            if direction not in ("positive", "negative"):
                continue
            counts["direction_gold"] += 1
            actual = predicted.get(symbol, {}).get("direction")
            if actual in ("positive", "negative"):
                counts["direction_provided"] += 1
                if actual == direction:
                    counts["direction_matches"] += 1
    return {**dict(counts), "tone_by_label": {key: dict(value) for key, value in tone_by_label.items()}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--gemini", required=True, type=Path)
    parser.add_argument("--qwen-events", type=Path, help="Снимок отдельной версии классификатора событий")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    base = args.directory
    sample = json.loads((base / "sample.json").read_text())
    labels = {x["id"]: x for x in json.loads((base / "labels.json").read_text())["items"]}
    qwen = {x["id"]: x for x in json.loads((base / "qwen_predictions.json").read_text())["items"]}
    gemini = load_jsonl(args.gemini)
    qwen_events = load_jsonl(args.qwen_events or base / "qwen_events_v1.jsonl")
    ids = [x["id"] for x in sample["items"]]
    paired = [i for i in ids if qwen.get(i, {}).get("status") == "ready" and gemini.get(i, {}).get("status") == "ready"]
    event_counts: Counter[str] = Counter()
    event_details = []
    allowed = set(PAIR_ALIASES_CI)
    for article in sample["items"]:
        record = qwen_events.get(article["id"], {})
        if record.get("status") != "ready":
            event_counts["unavailable"] += 1
            continue
        try:
            events = NewsEventAnalysis.model_validate(record["payload"]).events
            actions = resolve_news_event_decisions([
                evaluate_news_event(event, title=article["title"], summary=article["summary"], allowed_symbols=allowed)
                for event in events])
        except Exception:
            event_counts["invalid"] += 1
            continue
        event_counts["ready"] += 1
        for action in actions:
            event_counts[action.action] += 1
            if supports_virtual_exit(action, title=article["title"], summary=article["summary"]):
                event_counts["exit_candidate"] += 1
            if action.action not in ("none", "denied"):
                event_details.append({"id": article["id"], "symbol": action.symbol, "action": action.action,
                                      "event": action.event, "reason": action.reason,
                                      "reference_assets": labels[article["id"]]["assets"]})
    out = {"sample_size": len(ids), "paired_size": len(paired),
           "qwen_all": score(ids, labels, qwen, qwen=True),
           "gemini_all": score(ids, labels, gemini, qwen=False),
           "qwen_paired": score(paired, labels, qwen, qwen=True),
           "gemini_paired": score(paired, labels, gemini, qwen=False),
           "qwen_event_development": dict(event_counts), "qwen_event_details": event_details}
    if args.output.exists():
        raise RuntimeError("Не перезаписываем сохранённые результаты")
    args.output.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
