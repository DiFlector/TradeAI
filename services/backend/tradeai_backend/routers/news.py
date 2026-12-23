from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import text
from sqlalchemy.engine import Connection

from tradeai_backend.db import get_db_connection
from tradeai_backend.news_trade_risk import load_news_trade_risk
from tradeai_shared.analytics_schemas import NewsItem, NewsSentimentSummary

router = APIRouter(prefix="/api/v1/news", tags=["news"])

_VALID_SENTIMENTS = frozenset({"positive", "neutral", "negative"})
_VALID_IMPACTS = frozenset({"low", "medium", "high"})


@router.get("/trade-risk")
def get_news_trade_risk(conn: Connection = Depends(get_db_connection)) -> dict:
    """Только чтение: проверенные события Qwen и состояние ограничений dry-run."""
    return load_news_trade_risk(conn, now_utc=datetime.now(timezone.utc))


def _normalize_symbol_filter(raw: str) -> str:
    cleaned = raw.strip().upper().replace("-", "/")
    if "/" not in cleaned:
        cleaned = f"{cleaned}/USDT"
    return cleaned


@router.get("", response_model=list[NewsItem])
def list_news(
    symbol: str | None = None,
    sentiment: str | None = None,
    impact: str | None = None,
    hours: int = Query(default=48, ge=1, le=720),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0, le=10000),
    conn: Connection = Depends(get_db_connection),
) -> list[NewsItem]:
    """Read-only лента нормализованных новостей с фильтрами по тикеру, тональности и влиянию."""
    if sentiment is not None and sentiment not in _VALID_SENTIMENTS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Недопустимая тональность: {sentiment}. Доступны: positive, neutral, negative.",
        )
    if impact is not None and impact not in _VALID_IMPACTS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Недопустимый уровень влияния: {impact}. Доступны: low, medium, high.",
        )

    cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
    clauses = ["n.source != 'fear_and_greed'", "COALESCE(n.published_at, n.created_at) >= :cutoff",
               "COALESCE(n.published_at, n.created_at) <= NOW()", "n.created_at <= NOW()"]
    params: dict[str, object] = {"cutoff": cutoff, "limit": limit, "offset": offset}

    if symbol:
        clauses.append("COALESCE(r.related_symbols, n.related_symbols) ? :symbol")
        params["symbol"] = _normalize_symbol_filter(symbol)
    if sentiment:
        clauses.append("COALESCE(r.sentiment, n.sentiment) = :sentiment")
        params["sentiment"] = sentiment
    if impact:
        clauses.append("COALESCE(r.impact, n.impact) = :impact")
        params["impact"] = impact

    where_sql = " AND ".join(clauses)
    rows = conn.execute(
        text(
            f"""
            SELECT n.id, n.dedup_hash, n.source, n.title, n.summary, n.sanitized_text, n.url,
                   n.published_at, n.publication_time_verified,
                   COALESCE(r.related_symbols, n.related_symbols) AS related_symbols,
                   COALESCE(r.sentiment, n.sentiment) AS sentiment,
                   COALESCE(r.impact, n.impact) AS impact,
                   n.reliability, n.recheck_triggered, n.metadata, n.created_at,
                   r.rule_version, r.assessed_at AS rule_assessed_at,
                   r.sentiment_evidence, r.impact_evidence, COALESCE(r.evidence, '{{}}'::jsonb) AS rule_evidence,
                   a.status AS advisory_status, a.model AS advisory_model, a.analysis_version AS advisory_version,
                   a.sentiment AS advisory_sentiment, a.impact AS advisory_impact,
                   a.explanation AS advisory_explanation, a.assessed_at AS advisory_assessed_at,
                   a.payload AS advisory_payload,
                   COALESCE((SELECT jsonb_agg(jsonb_build_object(
                       'symbol', p.symbol, 'horizon_minutes', p.horizon_minutes,
                       'anchor_close_at', p.anchor_close_at, 'target_close_at', p.target_close_at,
                       'change_pct', p.change_pct, 'observed_at', p.observed_at,
                       'last_attempt_at', p.last_attempt_at, 'error_kind', p.error_kind)
                       ORDER BY p.symbol, p.horizon_minutes)
                     FROM app.news_price_observations p WHERE p.news_id = n.id AND p.analysis_at = a.assessed_at
                       AND p.evidence_verified IS TRUE), '[]'::jsonb) AS observations
            FROM app.news_items_effective n
            LEFT JOIN app.news_rule_assessments r ON r.news_id = n.id AND r.rule_version = 'keywords_v2'
            LEFT JOIN app.news_advisory a ON a.news_id = n.id
              AND (a.assessed_at IS NULL OR (n.publication_time_verified IS TRUE
                   AND a.assessed_at >= GREATEST(n.published_at, n.created_at)))
            WHERE {where_sql}
            ORDER BY COALESCE(n.published_at, n.created_at) DESC, n.id DESC
            LIMIT :limit OFFSET :offset
            """
        ),
        params,
    ).mappings().all()

    return [NewsItem(**dict(r)) for r in rows]


@router.get("/sentiment-summary", response_model=NewsSentimentSummary)
def get_news_sentiment_summary(
    conn: Connection = Depends(get_db_connection),
) -> NewsSentimentSummary:
    """Сводка Fear & Greed Index и распределения тональности новостей за последние 24 часа."""
    fng_row = conn.execute(
        text(
            """
            SELECT metadata, published_at
            FROM app.news_items
            WHERE source = 'fear_and_greed'
            ORDER BY published_at DESC, id DESC
            LIMIT 1
            """
        )
    ).mappings().first()

    fg_val: int | None = None
    fg_label: str | None = None
    updated_at: datetime | None = None
    if fng_row is not None:
        meta = fng_row["metadata"] or {}
        if isinstance(meta.get("fear_greed_value"), int):
            fg_val = meta["fear_greed_value"]
        if meta.get("fear_greed_label"):
            fg_label = str(meta["fear_greed_label"])
        updated_at = fng_row["published_at"]

    cutoff_24h = datetime.now(timezone.utc) - timedelta(hours=24)
    agg = conn.execute(
        text(
            """
            SELECT
                COUNT(*)::int AS total_24h,
                COUNT(*) FILTER (WHERE COALESCE(r.sentiment, n.sentiment) = 'positive')::int AS positive_24h,
                COUNT(*) FILTER (WHERE COALESCE(r.sentiment, n.sentiment) = 'neutral')::int AS neutral_24h,
                COUNT(*) FILTER (WHERE COALESCE(r.sentiment, n.sentiment) = 'negative')::int AS negative_24h,
                COUNT(*) FILTER (WHERE COALESCE(r.impact, n.impact) = 'high')::int AS high_impact_24h,
                MAX(n.created_at) AS latest_created
            FROM app.news_items_effective n
            LEFT JOIN app.news_rule_assessments r ON r.news_id = n.id AND r.rule_version = 'keywords_v2'
            WHERE n.source != 'fear_and_greed' AND n.published_at >= :cutoff
              AND n.published_at <= NOW() AND n.created_at <= NOW()
            """
        ),
        {"cutoff": cutoff_24h},
    ).mappings().one()

    if agg["latest_created"] is not None:
        updated_at = agg["latest_created"]

    sources = conn.execute(text("""
        SELECT source, status, last_attempt_at, last_success_at, item_count, error_kind
        FROM app.news_source_health ORDER BY source
    """)).mappings().all()
    validation = conn.execute(text("""
        SELECT horizon_minutes,
               COUNT(*) FILTER (WHERE observed_at IS NOT NULL)::int AS observed,
               COUNT(*) FILTER (WHERE observed_at IS NOT NULL AND change_pct <> 0
                                 AND predicted_direction IN ('positive', 'negative'))::int AS comparable,
               COUNT(*) FILTER (WHERE observed_at IS NOT NULL AND
                 ((predicted_direction='positive' AND change_pct > 0) OR
                  (predicted_direction='negative' AND change_pct < 0)))::int AS matches
        FROM app.news_price_observations p JOIN app.news_advisory a
          ON a.news_id=p.news_id AND a.assessed_at=p.analysis_at AND a.status='ready'
        JOIN app.news_items_effective n ON n.id=p.news_id
        WHERE p.analysis_at <= NOW() AND p.evidence_verified IS TRUE AND n.publication_time_verified IS TRUE
          AND p.analysis_at >= GREATEST(n.published_at, n.created_at)
        GROUP BY horizon_minutes ORDER BY horizon_minutes
    """)).mappings().all()
    return NewsSentimentSummary(
        fear_greed_value=fg_val,
        fear_greed_label=fg_label,
        total_24h=agg["total_24h"] or 0,
        positive_24h=agg["positive_24h"] or 0,
        neutral_24h=agg["neutral_24h"] or 0,
        negative_24h=agg["negative_24h"] or 0,
        high_impact_24h=agg["high_impact_24h"] or 0,
        updated_at=updated_at,
        sources=[dict(row) for row in sources],
        validation=[dict(row) for row in validation],
    )
