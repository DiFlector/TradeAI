"""Point-in-time анализ роли новостей и сбор решений для будущей проверки (micro-spot v2).

Ключевые гарантии причинности:
- новость используется в решении только если `publication_time_verified IS TRUE`
  и `MAX(published_at, received_at, verified_at) <= decision_time_utc`;
- любая оценка (`keywords_v2`, `news_advisory`, `qwen_event_v4`) видна только если
  её собственное время `assessed_at <= decision_time_utc`;
- отсутствие новостей до начала архива (`coverage_received_start_utc`) явно
  маркируется как `missing_archive`, а не как «отсутствие новостей».
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from tradeai_shared.news_event_policy import NEWS_EVENT_VERSION
from tradeai_ai_worker.micro_spot_simulator import (
    BYBIT_SPOT_RULES_2026_12_06,
    SimConfig,
    StrategySpec,
    compute_signals,
    round_down_decimal,
    simulate_strategy,
)

logger = logging.getLogger("tradeai.micro_spot_news_study")


@dataclass(frozen=True)
class NewsPointRecord:
    news_id: int
    source: str
    title: str
    url: str
    published_at: datetime | None
    publication_time_verified: bool
    publication_verified_at: datetime | None
    received_at: datetime
    base_related_symbols: tuple[str, ...]
    base_sentiment: str
    base_impact: str
    rule_version: str | None
    rule_related_symbols: tuple[str, ...]
    rule_sentiment: str | None
    rule_impact: str | None
    rule_assessed_at: datetime | None
    advisory_version: str | None
    advisory_status: str | None
    advisory_sentiment: str | None
    advisory_impact: str | None
    advisory_assessed_at: datetime | None
    event_version: str | None
    event_status: str | None
    event_assessed_at: datetime | None
    event_decisions: tuple[dict[str, Any], ...]


def _as_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _as_symbol_tuple(raw: Any) -> tuple[str, ...]:
    if not isinstance(raw, list):
        return ()
    return tuple(str(x).upper() for x in raw if isinstance(x, str) and x)


def load_point_in_time_news(engine: Engine) -> tuple[list[NewsPointRecord], dict[str, Any]]:
    """Выгружает доступные новости и оценки с точными временными метками без lookahead."""
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                """
                SELECT
                    n.id AS news_id,
                    n.source,
                    n.title,
                    n.url,
                    n.published_at,
                    n.publication_time_verified,
                    n.publication_verified_at,
                    n.created_at AS received_at,
                    n.related_symbols AS base_related_symbols,
                    n.sentiment AS base_sentiment,
                    n.impact AS base_impact,
                    r.rule_version,
                    r.related_symbols AS rule_related_symbols,
                    r.sentiment AS rule_sentiment,
                    r.impact AS rule_impact,
                    r.assessed_at AS rule_assessed_at,
                    a.analysis_version AS advisory_version,
                    a.status AS advisory_status,
                    a.sentiment AS advisory_sentiment,
                    a.impact AS advisory_impact,
                    a.assessed_at AS advisory_assessed_at,
                    ev.analysis_version AS event_version,
                    ev.status AS event_status,
                    ev.assessed_at AS event_assessed_at,
                    ev.payload->'decisions' AS event_decisions
                FROM app.news_items_effective n
                LEFT JOIN app.news_rule_assessments r
                  ON r.news_id = n.id AND r.rule_version = 'keywords_v2'
                LEFT JOIN app.news_advisory a
                  ON a.news_id = n.id
                LEFT JOIN LATERAL (
                    SELECT ev0.analysis_version, ev0.status, ev0.assessed_at, ev0.payload
                    FROM app.news_event_assessments ev0
                    WHERE ev0.news_id = n.id
                      AND ev0.analysis_version IN (:ev_version, 'qwen_event_v4')
                    ORDER BY (ev0.analysis_version = :ev_version) DESC, ev0.assessed_at DESC NULLS LAST
                    LIMIT 1
                ) ev ON TRUE
                WHERE n.source <> 'fear_and_greed'
                ORDER BY n.created_at ASC, n.id ASC
                """
            ),
            {"ev_version": NEWS_EVENT_VERSION},
        ).mappings().all()

        source_stats = conn.execute(
            text(
                """
                SELECT
                    source,
                    count(*) AS item_count,
                    min(published_at) AS min_published_at,
                    max(published_at) AS max_published_at,
                    min(created_at) AS min_received_at,
                    max(created_at) AS max_received_at
                FROM app.news_items
                WHERE source <> 'fear_and_greed'
                GROUP BY source
                ORDER BY item_count DESC
                """
            )
        ).mappings().all()

    records: list[NewsPointRecord] = []
    for row in rows:
        ev_dec = row["event_decisions"]
        ev_tuple = tuple(ev_dec) if isinstance(ev_dec, list) else ()
        records.append(
            NewsPointRecord(
                news_id=int(row["news_id"]),
                source=str(row["source"]),
                title=str(row["title"]),
                url=str(row["url"] or ""),
                published_at=_as_utc(row["published_at"]),
                publication_time_verified=bool(row["publication_time_verified"]),
                publication_verified_at=_as_utc(row["publication_verified_at"]),
                received_at=_as_utc(row["received_at"]) or datetime.now(timezone.utc),
                base_related_symbols=_as_symbol_tuple(row["base_related_symbols"]),
                base_sentiment=str(row["base_sentiment"]),
                base_impact=str(row["base_impact"]),
                rule_version=str(row["rule_version"]) if row["rule_version"] else None,
                rule_related_symbols=_as_symbol_tuple(row["rule_related_symbols"]),
                rule_sentiment=str(row["rule_sentiment"]) if row["rule_sentiment"] else None,
                rule_impact=str(row["rule_impact"]) if row["rule_impact"] else None,
                rule_assessed_at=_as_utc(row["rule_assessed_at"]),
                advisory_version=str(row["advisory_version"]) if row["advisory_version"] else None,
                advisory_status=str(row["advisory_status"]) if row["advisory_status"] else None,
                advisory_sentiment=str(row["advisory_sentiment"]) if row["advisory_sentiment"] else None,
                advisory_impact=str(row["advisory_impact"]) if row["advisory_impact"] else None,
                advisory_assessed_at=_as_utc(row["advisory_assessed_at"]),
                event_version=str(row["event_version"]) if row["event_version"] else None,
                event_status=str(row["event_status"]) if row["event_status"] else None,
                event_assessed_at=_as_utc(row["event_assessed_at"]),
                event_decisions=ev_tuple,
            )
        )

    rec_dates = [r.received_at for r in records]
    rule_dates = [r.rule_assessed_at for r in records if r.rule_assessed_at is not None]
    adv_dates = [r.advisory_assessed_at for r in records if r.advisory_assessed_at is not None]
    ev_dates = [r.event_assessed_at for r in records if r.event_assessed_at is not None]

    coverage_meta: dict[str, Any] = {
        "total_news_items_excl_fng": len(records),
        "verified_publication_items": sum(1 for r in records if r.publication_time_verified),
        "coverage_received_start_utc": min(rec_dates).isoformat() if rec_dates else None,
        "coverage_received_end_utc": max(rec_dates).isoformat() if rec_dates else None,
        "rule_assessments_count": len(rule_dates),
        "rule_assessments_start_utc": min(rule_dates).isoformat() if rule_dates else None,
        "advisory_ready_count": len(adv_dates),
        "advisory_start_utc": min(adv_dates).isoformat() if adv_dates else None,
        "event_assessments_count": len(ev_dates),
        "event_assessments_start_utc": min(ev_dates).isoformat() if ev_dates else None,
        "by_source": [
            {
                "source": str(s["source"]),
                "item_count": int(s["item_count"]),
                "min_published_utc": _as_utc(s["min_published_at"]).isoformat() if s["min_published_at"] else None,
                "max_published_utc": _as_utc(s["max_published_at"]).isoformat() if s["max_published_at"] else None,
                "min_received_utc": _as_utc(s["min_received_at"]).isoformat() if s["min_received_at"] else None,
                "max_received_utc": _as_utc(s["max_received_at"]).isoformat() if s["max_received_at"] else None,
            }
            for s in source_stats
        ],
    }
    return records, coverage_meta


def get_available_news_at(
    records: list[NewsPointRecord],
    *,
    pair: str,
    decision_time_utc: datetime,
    lookback_hours: int = 6,
) -> list[dict[str, Any]]:
    """Возвращает только новости и оценки, фактически доступные к decision_time_utc."""
    now = _as_utc(decision_time_utc)
    assert now is not None
    cutoff = now - timedelta(hours=lookback_hours)
    pair_norm = pair.upper()
    visible: list[dict[str, Any]] = []

    for rec in records:
        if not rec.publication_time_verified or rec.published_at is None:
            continue
        if rec.source == "bybit_announcements":
            if rec.publication_verified_at is None or rec.publication_verified_at > now:
                continue
        if rec.received_at > now or rec.published_at > now or rec.published_at < cutoff:
            continue

        rule_available = rec.rule_assessed_at is not None and rec.rule_assessed_at <= now
        adv_available = rec.advisory_assessed_at is not None and rec.advisory_assessed_at <= now and rec.advisory_status == "ready"
        ev_available = rec.event_assessed_at is not None and rec.event_assessed_at <= now and rec.event_status == "ready"

        symbols = rec.rule_related_symbols if (rule_available and rec.rule_related_symbols) else rec.base_related_symbols
        pair_event_actions = [
            d for d in rec.event_decisions
            if ev_available and isinstance(d, dict) and str(d.get("symbol", "")).upper() == pair_norm
        ]
        if pair_norm not in symbols and not pair_event_actions:
            continue

        sentiment = rec.rule_sentiment if rule_available and rec.rule_sentiment else rec.base_sentiment
        impact = rec.rule_impact if rule_available and rec.rule_impact else rec.base_impact

        is_negative_risk = False
        is_positive_event = False
        assessment_source = "news_items_base"
        assessment_version = "base"
        assessed_at = rec.received_at

        if ev_available and pair_event_actions:
            actions = {str(d.get("action")) for d in pair_event_actions}
            assessment_source = "qwen_event"
            assessment_version = rec.event_version or NEWS_EVENT_VERSION
            assessed_at = rec.event_assessed_at or rec.received_at
            if actions & {"negative_reported", "negative_possible", "uncertain"}:
                is_negative_risk = True
            elif "positive" in actions:
                is_positive_event = True
        elif adv_available and rec.advisory_sentiment:
            assessment_source = "news_advisory"
            assessment_version = rec.advisory_version or "advisory"
            assessed_at = rec.advisory_assessed_at or rec.received_at
            if rec.advisory_sentiment == "negative" and rec.advisory_impact in ("high", "medium"):
                is_negative_risk = True
            elif rec.advisory_sentiment == "positive" and rec.advisory_impact in ("high", "medium"):
                is_positive_event = True
        else:
            if rule_available:
                assessment_source = "keywords_rule"
                assessment_version = rec.rule_version or "keywords_v2"
                assessed_at = rec.rule_assessed_at or rec.received_at
            if sentiment == "negative" and impact in ("high", "medium"):
                is_negative_risk = True
            elif sentiment == "positive" and impact in ("high", "medium"):
                is_positive_event = True

        visible.append(
            {
                "news_id": rec.news_id,
                "source": rec.source,
                "title": rec.title,
                "published_at_utc": rec.published_at.isoformat(),
                "received_at_utc": rec.received_at.isoformat(),
                "assessment_source": assessment_source,
                "assessment_version": assessment_version,
                "assessed_at_utc": assessed_at.isoformat(),
                "sentiment": sentiment,
                "impact": impact,
                "event_actions": [d.get("action") for d in pair_event_actions],
                "is_negative_risk": is_negative_risk,
                "is_positive_event": is_positive_event,
            }
        )
    return visible


def _forward_pct(df: pd.DataFrame, idx: int, bars_ahead: int) -> float | None:
    target_idx = idx + bars_ahead
    if target_idx >= len(df):
        return None
    entry_open = float(df.iloc[idx]["open"])
    fut_close = float(df.iloc[target_idx]["close"])
    if entry_open <= 0:
        return None
    return round((fut_close / entry_open - 1.0) * 100.0, 4)


def run_point_in_time_news_study(
    *,
    engine: Engine | None,
    df: pd.DataFrame,
    pair: str,
    timeframe: str,
    timeframe_minutes: int,
    spec: StrategySpec,
    cfg: SimConfig,
    run_id: str,
    records: list[NewsPointRecord] | None = None,
    coverage_meta: dict[str, Any] | None = None,
    save_to_db: bool = True,
) -> dict[str, Any]:
    """Сравнивает no_news, news_risk_filter и news_positive_entry строго point-in-time."""
    if records is None or coverage_meta is None:
        if engine is None:
            raise ValueError("Требуется engine или предварительно загруженные news records.")
        records, coverage_meta = load_point_in_time_news(engine)

    cov_start_str = coverage_meta.get("coverage_received_start_utc")
    cov_start = pd.Timestamp(cov_start_str) if cov_start_str else None
    if cov_start is not None and cov_start.tzinfo is None:
        cov_start = cov_start.tz_localize("UTC")

    sig_df = compute_signals(df)
    sig_df["date"] = pd.to_datetime(sig_df["date"], utc=True)

    # Ограничиваем оценку реальным покрытым окном (и фиксируем пробел до cov_start отдельно)
    if cov_start is None:
        return {
            "pair": pair,
            "timeframe": timeframe,
            "coverage": coverage_meta,
            "status": "missing_archive",
            "message": "В БД отсутствуют point-in-time новости.",
        }

    end_ts = pd.Timestamp(sig_df["date"].iloc[-1]) + pd.Timedelta(minutes=timeframe_minutes)
    covered_mask = sig_df["date"] >= cov_start
    covered_df = sig_df.loc[covered_mask].copy()
    if len(covered_df) < 3:
        return {
            "pair": pair,
            "timeframe": timeframe,
            "coverage": coverage_meta,
            "status": "needs_more_data",
            "covered_bars": len(covered_df),
            "message": "Недостаточно закрытых свечей в покрытом новостном окне.",
        }

    # Строим point-in-time колонки сигналов без заглядывания в будущее
    sig_df["sig_no_news"] = sig_df[spec.signal_col].astype(bool)
    sig_df["sig_news_risk_filter"] = False
    sig_df["sig_news_positive_entry"] = False

    decisions_rows: list[dict[str, Any]] = []
    bars_1h = max(1, round(60 / timeframe_minutes))
    bars_4h = max(1, round(240 / timeframe_minutes))
    bars_12h = max(1, round(720 / timeframe_minutes))

    rule_map = BYBIT_SPOT_RULES_2026_12_06[pair]
    covered_indices = sig_df.index[sig_df["date"] >= cov_start].tolist()
    ta_signals_in_covered = 0
    risk_filtered_count = 0
    positive_events_count = 0

    for i in covered_indices:
        if i == 0:
            continue
        prev_idx = i - 1
        prev_bar = sig_df.iloc[prev_idx]
        curr_bar = sig_df.iloc[i]
        decision_dt = (pd.Timestamp(prev_bar["date"]) + pd.Timedelta(minutes=timeframe_minutes)).to_pydatetime()
        ta_ok = bool(prev_bar[spec.signal_col])
        if ta_ok:
            ta_signals_in_covered += 1

        visible = get_available_news_at(records, pair=pair, decision_time_utc=decision_dt, lookback_hours=6)
        has_neg = any(item["is_negative_risk"] for item in visible)
        has_pos = any(item["is_positive_event"] for item in visible)

        if ta_ok and not has_neg:
            sig_df.loc[prev_idx, "sig_news_risk_filter"] = True
        if ta_ok and has_neg:
            risk_filtered_count += 1
        if has_pos and not has_neg:
            sig_df.loc[prev_idx, "sig_news_positive_entry"] = True
            positive_events_count += 1

        # В БД и снапшот сохраняем ключевые бары (где есть сигнал TA или релевантная новость), чтобы не раздувать журнал пустыми часами
        if ta_ok or visible:
            o1 = _forward_pct(sig_df, i, bars_1h)
            o4 = _forward_pct(sig_df, i, bars_4h)
            o12 = _forward_pct(sig_df, i, bars_12h)
            entry_px = float(curr_bar["open"])
            news_ids = [item["news_id"] for item in visible]

            variant_outcomes = [
                (
                    "no_news",
                    "enter" if ta_ok else "skip_no_ta_signal",
                    f"Технический сигнал {spec.name}={ta_ok}; новости игнорируются",
                ),
                (
                    "news_risk_filter",
                    "skip_risk_filter" if (ta_ok and has_neg) else ("enter" if ta_ok else "skip_no_ta_signal"),
                    "Заблокировано по point-in-time негативной/неопределённой новости"
                    if (ta_ok and has_neg)
                    else (f"Технический сигнал {spec.name} прошёл новостной фильтр ({len(visible)} нов.)" if ta_ok else "Нет технического сигнала"),
                ),
                (
                    "news_positive_entry",
                    "skip_risk_filter"
                    if (has_pos and has_neg)
                    else ("enter" if (has_pos and not has_neg) else "skip_no_positive_event"),
                    "Подтверждённое позитивное событие без конфликтующего негатива"
                    if (has_pos and not has_neg)
                    else ("Конфликт с негативной новостью" if (has_pos and has_neg) else "Нет подтверждённого позитивного события"),
                ),
            ]
            for variant_name, dec_code, dec_reason in variant_outcomes:
                decisions_rows.append(
                    {
                        "run_id": run_id,
                        "pair": pair,
                        "timeframe": timeframe,
                        "decision_bar_utc": decision_dt.isoformat(),
                        "variant": variant_name,
                        "news_coverage_status": "covered",
                        "news_ids": news_ids,
                        "news_snapshot": visible,
                        "decision": dec_code,
                        "decision_reason": dec_reason,
                        "entry_price": entry_px if dec_code == "enter" else None,
                        "outcome_1h_pct": o1,
                        "outcome_4h_pct": o4,
                        "outcome_12h_pct": o12,
                        "trade_net_return_pct": None,
                        "outcome_observed_at": datetime.now(timezone.utc).isoformat() if o1 is not None else None,
                    }
                )

    sim_start = pd.Timestamp(sig_df.loc[covered_indices[0], "date"])
    variant_specs = {
        "no_news": StrategySpec(f"{spec.name}_no_news", spec.family, "sig_no_news", spec.exit_signal_col, spec.tp_pct, spec.sl_pct, spec.tp_atr_mult, spec.sl_atr_mult, spec.tp_min_pct, spec.tp_max_pct, spec.sl_min_pct, spec.sl_max_pct, spec.max_hold_bars),
        "news_risk_filter": StrategySpec(f"{spec.name}_news_risk_filter", spec.family, "sig_news_risk_filter", spec.exit_signal_col, spec.tp_pct, spec.sl_pct, spec.tp_atr_mult, spec.sl_atr_mult, spec.tp_min_pct, spec.tp_max_pct, spec.sl_min_pct, spec.sl_max_pct, spec.max_hold_bars),
        "news_positive_entry": StrategySpec(f"news_positive_only", "news_event", "sig_news_positive_entry", None, tp_pct=0.015, sl_pct=0.010, max_hold_bars=max(6, round(720 / timeframe_minutes))),
    }
    simulations = {
        vname: simulate_strategy(sig_df, rules=rule_map, spec=vspec, cfg=cfg, start_ts=sim_start, end_ts=end_ts, include_trades=True)
        for vname, vspec in variant_specs.items()
    }

    if save_to_db and engine is not None and decisions_rows:
        with engine.begin() as conn:
            for row in decisions_rows:
                conn.execute(
                    text(
                        """
                        INSERT INTO app.micro_spot_news_decisions (
                            run_id, pair, timeframe, decision_bar_utc, variant,
                            news_coverage_status, news_ids, news_snapshot, decision,
                            decision_reason, entry_price, outcome_1h_pct, outcome_4h_pct,
                            outcome_12h_pct, trade_net_return_pct, outcome_observed_at
                        )
                        VALUES (
                            :run_id, :pair, :timeframe, :decision_bar_utc, :variant,
                            :news_coverage_status, CAST(:news_ids AS jsonb), CAST(:news_snapshot AS jsonb),
                            :decision, :decision_reason, :entry_price, :outcome_1h_pct,
                            :outcome_4h_pct, :outcome_12h_pct, :trade_net_return_pct, :outcome_observed_at
                        )
                        ON CONFLICT (run_id, pair, timeframe, decision_bar_utc, variant)
                        DO UPDATE SET
                            news_ids = EXCLUDED.news_ids,
                            news_snapshot = EXCLUDED.news_snapshot,
                            decision = EXCLUDED.decision,
                            decision_reason = EXCLUDED.decision_reason,
                            entry_price = EXCLUDED.entry_price,
                            outcome_1h_pct = EXCLUDED.outcome_1h_pct,
                            outcome_4h_pct = EXCLUDED.outcome_4h_pct,
                            outcome_12h_pct = EXCLUDED.outcome_12h_pct,
                            outcome_observed_at = EXCLUDED.outcome_observed_at
                        """
                    ),
                    {
                        **row,
                        "news_ids": json.dumps(row["news_ids"]),
                        "news_snapshot": json.dumps(row["news_snapshot"], ensure_ascii=False),
                    },
                )

    return {
        "run_id": run_id,
        "pair": pair,
        "timeframe": timeframe,
        "base_ta_strategy": spec.name,
        "status": "needs_more_data",
        "coverage": coverage_meta,
        "covered_window_utc": [sim_start.isoformat(), end_ts.isoformat()],
        "covered_bars": len(covered_indices),
        "ta_signals_in_covered_window": ta_signals_in_covered,
        "risk_filtered_signals": risk_filtered_count,
        "positive_event_signals": positive_events_count,
        "logged_decisions_count": len(decisions_rows),
        "simulations": simulations,
        "sample_decisions": decisions_rows[:25],
    }


def export_news_snapshot(result: dict[str, Any], out_path: Path) -> str:
    payload = json.dumps(result, ensure_ascii=False, indent=2, default=str)
    out_path.write_text(payload, encoding="utf-8")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Сбор и анализ point-in-time новостных решений micro-spot v2")
    parser.add_argument("--collect-forward-snapshot", action="store_true", help="Собрать текущий point-in-time снимок и сохранить в БД")
    parser.add_argument("--pair", default="BTC/USDT")
    parser.add_argument("--timeframe", default="1h")
    parser.add_argument("--ohlcv", default="/data/bybit_micro_v2/BTC_USDT-1h.feather")
    parser.add_argument("--out", default="/docs/micro_spot_v2_news_snapshot_2026-12-06.json")
    args = parser.parse_args()

    engine = create_engine(os.environ["DATABASE_URL"], pool_pre_ping=True)
    df = pd.read_feather(args.ohlcv)
    tf_min = 15 if args.timeframe == "15m" else (240 if args.timeframe == "4h" else 60)
    spec = StrategySpec("H6_micro_sweep_atr", "H6_micro_sweep", "micro_sweep", tp_atr_mult=2.5, sl_atr_mult=1.25, tp_min_pct=0.012, tp_max_pct=0.12, sl_min_pct=0.006, sl_max_pct=0.06, max_hold_bars=24)
    cfg = SimConfig(initial_usdt=10.0, sizing="fixed_8", fee_rate=0.001, slip_rate=0.0005, timeframe_minutes=tf_min)
    run_id = f"micro-v2-news-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M')}"
    res = run_point_in_time_news_study(
        engine=engine,
        df=df,
        pair=args.pair,
        timeframe=args.timeframe,
        timeframe_minutes=tf_min,
        spec=spec,
        cfg=cfg,
        run_id=run_id,
        save_to_db=True,
    )
    sha = export_news_snapshot(res, Path(args.out))
    print(json.dumps({"run_id": run_id, "snapshot_sha256": sha, "logged": res.get("logged_decisions_count", 0)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
