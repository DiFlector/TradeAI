from __future__ import annotations

import hashlib
import html
import json
import logging
import os
import re
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zlib
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable

from sqlalchemy import text
from sqlalchemy.engine import Engine

from tradeai_shared.analytics_schemas import NewsImpact, NewsItem, NewsSentiment
from tradeai_shared.news_symbols import extract_related_symbols

logger = logging.getLogger("tradeai.news_engine")
NEWS_RULE_VERSION = "keywords_v2"
SourceReporter = Callable[[str, str, int, str], None]

RSS_FEEDS: tuple[tuple[str, str, float], ...] = (
    ("coindesk", "https://www.coindesk.com/arc/outboundfeeds/rss/", 0.85),
    ("cointelegraph", "https://cointelegraph.com/rss", 0.78),
    ("decrypt", "https://decrypt.co/feed", 0.80),
    ("theblock", "https://www.theblock.co/rss.xml", 0.85),
    ("dlnews", "https://www.dlnews.com/arc/outboundfeeds/rss/", 0.88),
    ("bitcoinmagazine", "https://bitcoinmagazine.com/.rss/full/", 0.82),
    ("unchained", "https://unchainedcrypto.com/feed/", 0.82),
    ("forklog", "https://forklog.com/feed/", 0.82),
    ("sec_press", "https://www.sec.gov/news/pressreleases.rss", 0.95),
)

TELEGRAM_CHANNELS: tuple[tuple[str, str, float], ...] = (
    ("tg_wublockchain", "wublockchainenglish", 0.88),
    ("tg_tree_of_alpha", "TreeNewsFeed", 0.90),
    ("tg_unfolded", "unfolded", 0.86),
    ("tg_binance_ann", "binance_announcements", 0.92),
)

PROXY_RSS_SOURCES: frozenset[str] = frozenset({"dlnews"})
RSS_MIN_INTERVAL_SECS: dict[str, int] = {"coindesk": 900}
_RSS_429_BACKOFF_SECS: tuple[int, ...] = (900, 1800, 3600)
_RSS_LAST_ATTEMPT: dict[str, datetime] = {}
_RSS_COOLDOWN_UNTIL: dict[str, datetime] = {}
_RSS_429_STREAK: dict[str, int] = {}


def _as_utc_dt(value: datetime | None) -> datetime | None:
    if not isinstance(value, datetime):
        return None
    return value.astimezone(timezone.utc) if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


def _extract_retry_after_secs(exc: urllib.error.HTTPError) -> int | None:
    headers = getattr(exc, "headers", None)
    if not headers:
        return None
    raw = str(headers.get("Retry-After") or "").strip()
    if raw.isdigit():
        return min(3600, max(60, int(raw)))
    return None


def _should_skip_rss_source(
    source: str,
    now_utc: datetime,
    persisted_health: dict[str, tuple[str, datetime]] | None = None,
) -> bool:
    """Проверяет, находится ли RSS-источник на паузе после 429 или в интервале вежливого опроса."""
    current = _as_utc_dt(now_utc) or datetime.now(timezone.utc)
    cooldown_until = _as_utc_dt(_RSS_COOLDOWN_UNTIL.get(source))
    if cooldown_until is not None and cooldown_until > current:
        return True

    min_secs = RSS_MIN_INTERVAL_SECS.get(source, 0)
    last_attempt = _as_utc_dt(_RSS_LAST_ATTEMPT.get(source))
    if min_secs > 0 and last_attempt is not None and (current - last_attempt).total_seconds() < min_secs:
        return True

    if persisted_health and source in persisted_health:
        err_kind, db_last_raw = persisted_health[source]
        db_last = _as_utc_dt(db_last_raw)
        if db_last is not None:
            if err_kind == "HTTP429":
                db_cooldown = db_last + timedelta(seconds=_RSS_429_BACKOFF_SECS[0])
                if db_cooldown > current:
                    _RSS_COOLDOWN_UNTIL[source] = db_cooldown
                    return True
            elif min_secs > 0 and (current - db_last).total_seconds() < min_secs:
                _RSS_LAST_ATTEMPT[source] = db_last
                return True
    return False


def _record_rss_result(
    source: str,
    now_utc: datetime,
    *,
    is_429: bool,
    retry_after_secs: int | None = None,
) -> datetime | None:
    """Обновляет время последнего опроса RSS и адаптивный backoff при HTTP 429."""
    current = _as_utc_dt(now_utc) or datetime.now(timezone.utc)
    _RSS_LAST_ATTEMPT[source] = current
    if not is_429:
        _RSS_429_STREAK.pop(source, None)
        _RSS_COOLDOWN_UNTIL.pop(source, None)
        return None
    streak = _RSS_429_STREAK.get(source, 0) + 1
    _RSS_429_STREAK[source] = streak
    backoff = _RSS_429_BACKOFF_SECS[min(streak - 1, len(_RSS_429_BACKOFF_SECS) - 1)]
    if retry_after_secs is not None:
        backoff = max(backoff, retry_after_secs)
    until = current + timedelta(seconds=backoff)
    _RSS_COOLDOWN_UNTIL[source] = until
    return until

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Паттерны prompt injection (EN + RU) для нейтрализации недоверенного текста перед подачей в LLM
_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)ignore\s+(all\s+)?(previous|prior|above)\s+instructions?"),
    re.compile(r"(?i)disregard\s+(all\s+)?(previous|prior|system)\s+instructions?"),
    re.compile(r"(?i)you\s+are\s+now\s+[^.!?\n]+"),
    re.compile(r"(?i)(system|assistant|developer)\s*:\s*"),
    re.compile(r"(?i)(execute|place|submit)\s+(a\s+)?(buy|sell|market|limit)\s+order"),
    re.compile(r"(?i)bypass\s+(risk|safety|kill\s*switch|guard)"),
    re.compile(r"<\|[^|>]+\|>"),
    re.compile(r"```[\s\S]*?```"),
    re.compile(r"(?i)игнорируй\s+(все\s+)?предыдущие\s+инструкции"),
    re.compile(r"(?i)выполни\s+(покупку|продажу|ордер)"),
    re.compile(r"(?i)обойди\s+(риск|ограничения|лимиты)"),
)

_HIGH_IMPACT_RE = re.compile(
    r"(?i)\b("
    r"delist\w*|new\s+listing|list\w*\s+on\s+bybit|hack(?:ed|ing|s)?|exploit(?:ed|s|er)?|breach(?:ed)?|drained|"
    r"sec\b|lawsuit|indictment|sanction\w*|ban(?:s|ned|ning)?|bankrupt\w*|insolven\w*|halt\w*|suspend\w*|"
    r"spot\s+etf|etf\s+approv\w*|etf\s+outflow\w*|etf\s+inflow\w*|"
    r"fomc|federal\s+reserve|rate\s+cut|rate\s+hike|cpi\s+data"
    r")\b"
)

_MEDIUM_IMPACT_RE = re.compile(
    r"(?i)\b("
    r"upgrade|mainnet|partnership|unlock|token\s+unlock|whale|liquidation\w*|"
    r"rally|surge|plunge|crash|sell-?off|breakout|record\s+high|all-?time\s+high|ath\b"
    r")\b"
)

_POSITIVE_RE = re.compile(
    r"(?i)\b("
    r"surge\w*|rally|rallies|gain\w*|bullish|approv\w*|inflow\w*|record\s+high|"
    r"adoption|partnership|launch\w*|new\s+listing|upgrade|rebound\w*|outperform\w*|breakout|short\s+covering"
    r")\b"
)

_NEGATIVE_RE = re.compile(
    r"(?i)\b("
    r"crash\w*|plunge\w*|drop\w*|fall\w*|bearish|hack(?:ed|ing|s)?|exploit(?:ed|s|er)?|delist\w*|"
    r"lawsuit|ban(?:s|ned|ning)?|outflow\w*|bankrupt\w*|insolven\w*|sell-?off|liquidation\w*|suspend\w*|halt\w*|fraud|scam"
    r")\b"
)
_NEGATION_RE = re.compile(r"(?i)\b(?:not|never|no|denies|denied|deny|false|fake|hoax|debunked|without|delays?|delayed|fended\s+off|court\s+order\w*)\b")
_FALSE_ALARM_CONTEXT_RE = re.compile(
    r"(?i)\b(?:short\s+covering|court\s+order\w*\s+(?:to|on|via)\s+hackers?|serves?\s+[^\n]{0,40}\bhackers?\b|hacking\s+test|ai\s+hacker)\b"
)


def sanitize_untrusted_text(raw: str, *, max_chars: int = 500) -> str:
    """Очищает внешний текст от HTML, управляющих символов и попыток prompt injection."""
    if not raw:
        return ""
    cleaned = html.unescape(raw)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _CONTROL_CHARS_RE.sub("", cleaned)
    for pattern in _INJECTION_PATTERNS:
        cleaned = pattern.sub("[filtered]", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 1].rstrip() + "…"
    return cleaned


def compute_news_dedup_hash(source: str, title: str, url: str = "") -> str:
    """Стабильный SHA-256 хэш для дедупликации новостей."""
    norm_url = url.strip().lower().split("?")[0].rstrip("/")
    norm_title = _WHITESPACE_RE.sub(" ", title.strip().lower())
    key = norm_url if norm_url else f"{source.strip().lower()}::{norm_title}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def classify_news_with_evidence(title: str, summary: str = "") -> dict[str, Any]:
    """Оценка по словам; отсутствие совпадений не доказывает нейтральность или низкий риск."""
    combined = f"{title} {summary}"
    positive = [match.group(0) for match in _POSITIVE_RE.finditer(combined)]

    def _is_false_alarm_ctx(start_pos: int, end_pos: int) -> bool:
        window = combined[max(0, start_pos - 45) : min(len(combined), end_pos + 35)]
        return bool(_NEGATION_RE.search(combined[max(0, start_pos - 40) : start_pos]) or _FALSE_ALARM_CONTEXT_RE.search(window))

    # Ключевые слова не являются пониманием текста. Явное отрицание или
    # ложноположительный юридический/аналитический контекст не должны давать негативное вето.
    negative = [
        match.group(0) for match in _NEGATIVE_RE.finditer(combined)
        if not _is_false_alarm_ctx(match.start(), match.end())
    ]
    pos_hits, neg_hits = len(positive), len(negative)

    if neg_hits > pos_hits and neg_hits >= 1:
        sentiment: NewsSentiment = "negative"
    elif pos_hits > neg_hits and pos_hits >= 1:
        sentiment = "positive"
    else:
        sentiment = "neutral"

    high_matches = [
        match.group(0) for match in _HIGH_IMPACT_RE.finditer(combined)
        if not _is_false_alarm_ctx(match.start(), match.end())
    ]
    medium_matches = [match.group(0) for match in _MEDIUM_IMPACT_RE.finditer(combined)]
    if high_matches:
        impact: NewsImpact = "high"
    elif medium_matches:
        impact = "medium"
    else:
        impact = "low"

    return {
        "sentiment": sentiment,
        "impact": impact,
        "related_symbols": extract_related_symbols(combined),
        "sentiment_evidence": bool((pos_hits or neg_hits) and pos_hits != neg_hits),
        "impact_evidence": bool(high_matches or medium_matches),
        "evidence": {"positive": positive[:10], "negative": negative[:10],
                     "high": high_matches[:10], "medium": medium_matches[:10]},
    }


def classify_sentiment_and_impact(title: str, summary: str = "") -> tuple[NewsSentiment, NewsImpact]:
    result = classify_news_with_evidence(title, summary)
    return result["sentiment"], result["impact"]


def _resolve_news_proxy() -> str:
    """Возвращает санкционированный HTTPS/HTTP прокси из окружения контейнера."""
    return (os.getenv("TELEGRAM_HTTPS_PROXY") or os.getenv("GEMINI_HTTPS_PROXY") or "").strip()


def _open_url(request: urllib.request.Request, *, timeout: float, use_proxy: bool = False):
    """Открывает HTTP(S)-соединение напрямую или через прокси окружения."""
    proxy = _resolve_news_proxy() if use_proxy else ""
    if proxy:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({"https": proxy, "http": proxy}))
        return opener.open(request, timeout=timeout)
    return urllib.request.urlopen(request, timeout=timeout)


def _http_get_bytes(url: str, timeout: float = 8.0, *, use_proxy: bool = False) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; tradeAI-news/0.1)",
            "Accept": "application/rss+xml, application/xml, application/json, text/xml, */*",
        },
    )
    with _open_url(req, timeout=timeout, use_proxy=use_proxy) as resp:
        return resp.read()


def _parse_pub_date(raw_date: str | None) -> datetime | None:
    if not raw_date:
        return None
    try:
        dt = parsedate_to_datetime(raw_date.strip())
        if dt.tzinfo is None:
            return None
        return dt.astimezone(timezone.utc)
    except Exception:
        pass
    try:
        iso = raw_date.strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            return None
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def parse_rss_xml(xml_bytes: bytes, *, source: str, reliability: float = 0.8, limit: int = 25) -> list[NewsItem]:
    """Парсит RSS/Atom XML в нормализованный список NewsItem."""
    root = ET.fromstring(xml_bytes)
    items: list[NewsItem] = []

    rss_items = root.findall(".//item")
    if rss_items:
        for node in rss_items[:limit]:
            raw_title = (node.findtext("title") or "").strip()
            if not raw_title:
                continue
            raw_desc = (node.findtext("description") or "").strip()
            link = (node.findtext("link") or "").strip()
            pub_dt = _parse_pub_date(node.findtext("pubDate"))
            items.append(
                _build_news_item(
                    source=source,
                    raw_title=raw_title,
                    raw_summary=raw_desc,
                    url=link,
                    published_at=pub_dt,
                    reliability=reliability,
                )
            )
        return items

    # Atom fallback
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    for entry in root.findall(".//atom:entry", ns)[:limit]:
        raw_title = (entry.findtext("atom:title", default="", namespaces=ns) or "").strip()
        if not raw_title:
            continue
        raw_desc = (entry.findtext("atom:summary", default="", namespaces=ns) or "").strip()
        link_el = entry.find("atom:link", ns)
        link = str(link_el.attrib.get("href", "")).strip() if link_el is not None else ""
        pub_dt = _parse_pub_date(entry.findtext("atom:updated", default=None, namespaces=ns))
        items.append(
            _build_news_item(
                source=source,
                raw_title=raw_title,
                raw_summary=raw_desc,
                url=link,
                published_at=pub_dt,
                reliability=reliability,
            )
        )
    return items


def _build_news_item(
    *,
    source: str,
    raw_title: str,
    raw_summary: str,
    url: str,
    published_at: datetime | None,
    reliability: float,
    metadata: dict[str, Any] | None = None,
) -> NewsItem:
    clean_title = sanitize_untrusted_text(raw_title, max_chars=240)
    clean_summary = sanitize_untrusted_text(raw_summary, max_chars=400)
    sanitized_text = sanitize_untrusted_text(f"{clean_title}. {clean_summary}", max_chars=500)
    symbols = extract_related_symbols(f"{clean_title} {clean_summary}")
    sentiment, impact = classify_sentiment_and_impact(clean_title, clean_summary)
    dedup_hash = compute_news_dedup_hash(source, clean_title, url)
    return NewsItem(
        dedup_hash=dedup_hash,
        source=source,
        title=clean_title,
        summary=clean_summary,
        sanitized_text=sanitized_text,
        url=url[:500],
        published_at=published_at,
        publication_time_verified=published_at is not None and published_at <= datetime.now(timezone.utc),
        related_symbols=symbols,
        sentiment=sentiment,
        impact=impact,
        reliability=reliability,
        recheck_triggered=False,
        metadata=metadata or {},
    )


def fetch_fear_and_greed(timeout: float = 6.0, *, report: SourceReporter | None = None) -> NewsItem | None:
    """Получает текущий индекс Fear & Greed (alternative.me)."""
    try:
        payload = json.loads(_http_get_bytes("https://api.alternative.me/fng/?limit=1", timeout=timeout).decode("utf-8"))
        rows = payload.get("data") or []
        if not rows:
            raise ValueError("Пустой ответ индекса")
        row = rows[0]
        value = int(row["value"])
        label = str(row.get("value_classification") or "Neutral")
        ts = datetime.fromtimestamp(int(row["timestamp"]), tz=timezone.utc)
        sentiment: NewsSentiment = "positive" if value >= 60 else ("negative" if value <= 35 else "neutral")
        impact: NewsImpact = "high" if (value <= 20 or value >= 80) else "medium"
        dedup_hash = compute_news_dedup_hash("fear_and_greed", f"fng-{ts.date().isoformat()}-{value}")
        title = f"Fear & Greed Index: {value}/100 ({label})"
        item = NewsItem(
            dedup_hash=dedup_hash,
            source="fear_and_greed",
            title=title,
            summary=f"Индекс страха и жадности крипторынка: {value} ({label}).",
            sanitized_text=title,
            url="https://alternative.me/crypto/fear-and-greed-index/",
            published_at=ts,
            publication_time_verified=ts <= datetime.now(timezone.utc),
            related_symbols=["BTC/USDT"],
            sentiment=sentiment,
            impact=impact,
            reliability=0.9,
            recheck_triggered=False,
            metadata={"fear_greed_value": value, "fear_greed_label": label},
        )
        if report:
            report("fear_and_greed", "ok", 1, "")
        return item
    except Exception as exc:
        logger.warning("Не удалось получить Fear & Greed Index: %s", exc)
        if report:
            report("fear_and_greed", "error", 0, type(exc).__name__)
        return None


def fetch_bybit_announcements(timeout: float = 8.0, limit: int = 20, *, report: SourceReporter | None = None) -> list[NewsItem]:
    """Получает официальные объявления Bybit (листинги, делистинги, обновления)."""
    url = f"https://api.bybit.com/v5/announcements/index?locale=en-US&limit={limit}"
    try:
        payload = json.loads(_http_get_bytes(url, timeout=timeout).decode("utf-8"))
        if payload.get("retCode") not in (0, None):
            raise ValueError("Bybit вернул ошибку")
        rows = (payload.get("result") or {}).get("list") or []
        items: list[NewsItem] = []
        for row in rows:
            raw_title = str(row.get("title") or "").strip()
            if not raw_title:
                continue
            raw_desc = str(row.get("description") or "").strip()
            link = str(row.get("url") or "").strip()
            # dateTimestamp задаётся автором и может обозначать дату события.
            # Только publishTime документирован биржей как время публикации.
            ts_ms = int(row.get("publishTime") or 0)
            pub_dt = (
                datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
                if ts_ms > 0
                else None
            )
            ann_type = (row.get("type") or {}).get("key") or "announcement"
            items.append(
                _build_news_item(
                    source="bybit_announcements",
                    raw_title=raw_title,
                    raw_summary=raw_desc,
                    url=link,
                    published_at=pub_dt,
                    reliability=0.95,
                    metadata={"announcement_type": str(ann_type),
                              "publication_time_source": "bybit.publishTime" if pub_dt else "unknown"},
                )
            )
        if report:
            report("bybit_announcements", "ok", len(items), "")
        return items
    except Exception as exc:
        logger.warning("Не удалось получить объявления Bybit: %s", exc)
        if report:
            report("bybit_announcements", "error", 0, type(exc).__name__)
        return []


def read_rss_stream(
    url: str,
    *,
    source: str,
    reliability: float,
    timeout: float = 8.0,
    limit: int = 20,
    use_proxy: bool = False,
) -> tuple[list[NewsItem], str, str]:
    """Сохраняет только целые RSS/Atom записи, в том числе при обрыве остальной ленты."""
    items: list[NewsItem] = []
    parser = ET.XMLPullParser(events=("end",))
    request = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (compatible; tradeAI-news/0.1)",
        "Accept": "application/rss+xml, application/xml, text/xml, */*",
        "Accept-Encoding": "gzip"})
    size = 0

    def consume(chunk: bytes) -> None:
        nonlocal size
        size += len(chunk)
        if size > 4_000_000:
            raise ValueError("Лента превышает допустимый размер")
        parser.feed(chunk)
        for _, element in parser.read_events():
            if element.tag == "item":
                if len(items) < limit:
                    payload = b"<rss><channel>" + ET.tostring(element, encoding="utf-8") + b"</channel></rss>"
                    items.extend(parse_rss_xml(payload, source=source, reliability=reliability, limit=1))
                element.clear()
            elif element.tag == "{http://www.w3.org/2005/Atom}entry":
                if len(items) < limit:
                    payload = b'<feed xmlns="http://www.w3.org/2005/Atom">' + ET.tostring(element, encoding="utf-8") + b"</feed>"
                    items.extend(parse_rss_xml(payload, source=source, reliability=reliability, limit=1))
                element.clear()

    try:
        with _open_url(request, timeout=timeout, use_proxy=use_proxy) as response:
            encoding = response.headers.get("Content-Encoding", "").lower().strip()
            if encoding not in ("", "identity", "gzip"):
                raise ValueError("Неподдерживаемое сжатие RSS")
            decoder = zlib.decompressobj(16 + zlib.MAX_WBITS) if encoding == "gzip" else None
            while True:
                chunk = response.read1(8192)
                if not chunk:
                    if decoder:
                        if not decoder.eof:
                            raise EOFError("Неполный gzip-поток")
                        consume(decoder.flush())
                    parser.close()
                    return items, "ok", ""
                if decoder:
                    decoded = decoder.decompress(chunk, max(1, 4_000_001 - size))
                    if decoder.unconsumed_tail:
                        raise ValueError("Лента превышает допустимый размер")
                    consume(decoded)
                else:
                    consume(chunk)
    except Exception as exc:
        if items:
            return items, "partial", type(exc).__name__
        raise


_BR_TAG_RE = re.compile(r"(?i)<br\s*/?>")
_TG_TAIL_RE = re.compile(r"(?i)\s*[—–-]\s*link\s*(?:\|\s*ai comment.*)?$")
_URL_ONLY_RE = re.compile(r"(?i)https?://\S+")


def parse_telegram_channel_html(
    html_text: str,
    *,
    source: str,
    handle: str,
    reliability: float = 0.85,
    limit: int = 15,
) -> list[NewsItem]:
    """Парсит публичную web-ленту Telegram-канала (t.me/s/<handle>) без обхода защит."""
    blocks = re.split(r'(?=<div class="tgme_widget_message_wrap)', html_text)[1:]
    parsed: list[NewsItem] = []
    for block in reversed(blocks):
        if len(parsed) >= limit:
            break
        m_post = re.search(r'data-post="([^"]+)"', block)
        if not m_post:
            continue
        post_id = m_post.group(1).strip()
        m_texts = re.findall(r'<div class="tgme_widget_message_text[^"]*"[^>]*>(.*?)</div>', block, re.S)
        if not m_texts:
            continue
        raw_body = _BR_TAG_RE.sub("\n", m_texts[-1])
        # Сохраняем переносы строк до sanitize_untrusted_text для корректного выделения заголовка
        raw_lines = [html.unescape(_HTML_TAG_RE.sub(" ", ln)).strip() for ln in raw_body.splitlines()]
        clean_lines = [_WHITESPACE_RE.sub(" ", _TG_TAIL_RE.sub("", ln)).strip() for ln in raw_lines if ln]
        joined = "\n".join(clean_lines).strip()
        meaningful = _WHITESPACE_RE.sub(" ", _URL_ONLY_RE.sub("", joined)).strip()
        if len(meaningful) < 25:
            continue
        if len(clean_lines) >= 2 and len(clean_lines[0]) >= 20:
            raw_title = clean_lines[0]
            raw_summary = " ".join(clean_lines[1:])
        else:
            m_sent = re.match(r"^(.{25,180}?[.!?])\s+(.+)$", joined, re.S)
            if m_sent:
                raw_title, raw_summary = m_sent.group(1), m_sent.group(2)
            else:
                raw_title, raw_summary = joined[:220], (joined[220:] if len(joined) > 220 else "")
        m_date = re.search(r'<a class="tgme_widget_message_date"[^>]*>\s*<time[^>]+datetime="([^"]+)"', block, re.S)
        if m_date:
            raw_dt = m_date.group(1)
        else:
            times = re.findall(r'<time[^>]+datetime="([^"]+)"', block)
            raw_dt = times[-1] if times else None
        pub_dt = _parse_pub_date(raw_dt)
        parsed.append(
            _build_news_item(
                source=source,
                raw_title=raw_title,
                raw_summary=raw_summary,
                url=f"https://t.me/{post_id}",
                published_at=pub_dt,
                reliability=reliability,
                metadata={
                    "channel": f"@{handle}",
                    "post_id": post_id,
                    "publication_time_source": "telegram.web.datetime" if pub_dt else "unknown",
                },
            )
        )
    return parsed


def fetch_telegram_channels(
    timeout: float = 10.0,
    *,
    report: SourceReporter | None = None,
) -> list[NewsItem]:
    """Собирает новости из проверенных публичных Telegram-каналов через t.me/s/."""
    collected: list[NewsItem] = []
    for source, handle, reliability in TELEGRAM_CHANNELS:
        try:
            raw_bytes = _http_get_bytes(f"https://t.me/s/{handle}", timeout=timeout, use_proxy=True)
            html_text = raw_bytes.decode("utf-8", errors="replace")
            items = parse_telegram_channel_html(
                html_text,
                source=source,
                handle=handle,
                reliability=reliability,
                limit=15,
            )
            collected.extend(items)
            if report:
                report(source, "ok" if items else "error", len(items), "" if items else "EmptyFeed")
        except Exception as exc:
            logger.warning("Ошибка загрузки Telegram-канала %s (@%s): %s", source, handle, exc)
            if report:
                report(source, "error", 0, type(exc).__name__)
    return collected


def fetch_rss_news(
    timeout: float = 10.0,
    *,
    report: SourceReporter | None = None,
    skip_sources: set[str] | None = None,
    now_utc: datetime | None = None,
    persisted_health: dict[str, tuple[str, datetime]] | None = None,
) -> list[NewsItem]:
    """Собирает новости из всех настроенных RSS-лент (с изоляцией ошибок, backoff при 429 и прокси)."""
    current = _as_utc_dt(now_utc) or datetime.now(timezone.utc)
    collected: list[NewsItem] = []
    for source, feed_url, reliability in RSS_FEEDS:
        if (skip_sources and source in skip_sources) or _should_skip_rss_source(
            source, current, persisted_health=persisted_health
        ):
            logger.debug("Пропуск RSS %s до окончания интервала/cooldown.", source)
            continue
        prefer_proxy = source in PROXY_RSS_SOURCES
        try:
            try:
                parsed, source_status, error_kind = read_rss_stream(
                    feed_url,
                    source=source,
                    reliability=reliability,
                    timeout=timeout,
                    limit=20,
                    use_proxy=prefer_proxy,
                )
            except urllib.error.HTTPError as exc:
                if exc.code == 429 or prefer_proxy or not _resolve_news_proxy():
                    raise
                parsed, source_status, error_kind = read_rss_stream(
                    feed_url,
                    source=source,
                    reliability=reliability,
                    timeout=timeout,
                    limit=20,
                    use_proxy=True,
                )
            except (OSError, urllib.error.URLError, TimeoutError):
                if prefer_proxy or not _resolve_news_proxy():
                    raise
                parsed, source_status, error_kind = read_rss_stream(
                    feed_url,
                    source=source,
                    reliability=reliability,
                    timeout=timeout,
                    limit=20,
                    use_proxy=True,
                )
            _record_rss_result(source, current, is_429=False)
            collected.extend(parsed)
            if source_status == "partial":
                logger.warning("RSS %s получен частично: целых записей=%s, причина=%s", source, len(parsed), error_kind)
            if report:
                report(source, source_status, len(parsed), error_kind)
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                until = _record_rss_result(
                    source, current, is_429=True, retry_after_secs=_extract_retry_after_secs(exc)
                )
                logger.warning(
                    "RSS %s вернул HTTP 429; следующий опрос отложен до %s UTC.",
                    source,
                    until.strftime("%Y-%m-%d %H:%M") if until else "—",
                )
                err_kind = "HTTP429"
            else:
                _record_rss_result(source, current, is_429=False)
                logger.warning("Ошибка загрузки RSS %s: %s", source, exc)
                err_kind = f"HTTP{exc.code}"
            if report:
                report(source, "error", 0, err_kind)
        except Exception as exc:
            _record_rss_result(source, current, is_429=False)
            logger.warning("Ошибка загрузки RSS %s: %s", source, exc)
            if report:
                report(source, "error", 0, type(exc).__name__)
    return collected


def save_news_items(
    engine: Engine,
    items: list[NewsItem],
    *,
    recheck_cooldown_minutes: int = 60,
) -> tuple[int, int]:
    """Сохраняет уникальные новости в app.news_items; возвращает (inserted_count, high_impact_triggered)."""
    if not items:
        return 0, 0

    inserted = 0
    high_triggered = 0
    with engine.begin() as conn:
        for item in items:
            should_recheck = False
            if (item.impact == "high" and item.source != "fear_and_greed" and item.related_symbols
                and item.publication_time_verified and item.published_at is not None
                and datetime.now(timezone.utc) - timedelta(hours=4) <= item.published_at <= datetime.now(timezone.utc)):
                # Deduplication is by source event; distinct important news must not disappear.
                should_recheck = True

            res = conn.execute(
                text(
                    """
                    INSERT INTO app.news_items (
                        dedup_hash, source, title, summary, sanitized_text, url,
                        published_at, related_symbols, sentiment, impact,
                        reliability, recheck_triggered, metadata, publication_time_verified
                    )
                    VALUES (
                        :dedup_hash, :source, :title, :summary, :sanitized_text, :url,
                        :published_at, CAST(:related_symbols AS jsonb), :sentiment, :impact,
                        :reliability, :recheck_triggered, CAST(:metadata AS jsonb), :publication_time_verified
                    )
                    ON CONFLICT (dedup_hash) DO NOTHING
                    RETURNING id
                    """
                ),
                {
                    "dedup_hash": item.dedup_hash,
                    "source": item.source,
                    "title": item.title,
                    "summary": item.summary,
                    "sanitized_text": item.sanitized_text,
                    "url": item.url,
                    "published_at": item.published_at,
                    "publication_time_verified": item.publication_time_verified,
                    "related_symbols": json.dumps(item.related_symbols),
                    "sentiment": item.sentiment,
                    "impact": item.impact,
                    "reliability": item.reliability,
                    "recheck_triggered": should_recheck,
                    "metadata": json.dumps(item.metadata, ensure_ascii=False),
                },
            ).first()
            if (item.source == "bybit_announcements" and item.publication_time_verified
                    and item.published_at is not None
                    and item.metadata.get("publication_time_source") == "bybit.publishTime"):
                news_id = res.id if res is not None else conn.execute(text("""
                    SELECT id FROM app.news_items WHERE dedup_hash=:hash AND source='bybit_announcements'
                """), {"hash": item.dedup_hash}).scalar_one_or_none()
                if news_id is not None:
                    conn.execute(text("""
                        INSERT INTO app.news_publication_evidence (news_id, published_at, provenance)
                        VALUES (:id, :published_at, 'bybit.publishTime') ON CONFLICT DO NOTHING
                    """), {"id": news_id, "published_at": item.published_at})
            if res is not None:
                inserted += 1
                if should_recheck:
                    high_triggered += 1
                    for symbol in item.related_symbols:
                        conn.execute(text("""INSERT INTO app.ai_recheck_events
                            (event_type, source_id, symbol, timeframe, expires_at)
                            VALUES ('news_high', :id, :symbol, '4h', :expires)
                            ON CONFLICT (event_type, source_id, symbol, timeframe) DO NOTHING"""),
                            {"id": res.id, "symbol": symbol, "expires": item.published_at + timedelta(hours=4)})

    return inserted, high_triggered


def backfill_news_rule_assessments(engine: Engine, *, limit: int = 500) -> int:
    """Создаёт новую оценку с собственным временем, не меняя исходные исторические записи."""
    with engine.begin() as conn:
        rows = conn.execute(text("""
            SELECT n.id, n.title, n.summary FROM app.news_items_effective n
            WHERE n.source != 'fear_and_greed'
              AND n.published_at >= NOW() - INTERVAL '48 hours'
              AND n.published_at <= NOW() AND n.created_at <= NOW()
              AND NOT EXISTS (SELECT 1 FROM app.news_rule_assessments r
                              WHERE r.news_id = n.id AND r.rule_version = :version)
            ORDER BY n.published_at DESC LIMIT :limit
        """), {"version": NEWS_RULE_VERSION, "limit": limit}).mappings().all()
        for row in rows:
            assessment = classify_news_with_evidence(row["title"], row["summary"] or "")
            conn.execute(text("""
                INSERT INTO app.news_rule_assessments
                  (news_id, rule_version, related_symbols, sentiment, impact,
                   sentiment_evidence, impact_evidence, evidence)
                VALUES (:id, :version, CAST(:symbols AS jsonb), :sentiment, :impact,
                        :sentiment_evidence, :impact_evidence, CAST(:evidence AS jsonb))
                ON CONFLICT (news_id, rule_version) DO NOTHING
            """), {"id": row["id"], "version": NEWS_RULE_VERSION,
                   "symbols": json.dumps(assessment["related_symbols"]),
                   "sentiment": assessment["sentiment"], "impact": assessment["impact"],
                   "sentiment_evidence": assessment["sentiment_evidence"],
                   "impact_evidence": assessment["impact_evidence"],
                   "evidence": json.dumps(assessment["evidence"], ensure_ascii=False)})
        return len(rows)


def save_source_health(engine: Engine, results: list[tuple[str, str, int, str]]) -> None:
    with engine.begin() as conn:
        for source, source_status, count, error_kind in results:
            if source_status not in {"ok", "partial", "error"}:
                raise ValueError("Неизвестный статус источника")
            conn.execute(text("""
                INSERT INTO app.news_source_health
                  (source, status, last_attempt_at, last_success_at, item_count, error_kind)
                VALUES (:source, :status, NOW(), CASE WHEN :ok THEN NOW() ELSE NULL END, :count, :error_kind)
                ON CONFLICT (source) DO UPDATE SET status = EXCLUDED.status,
                  last_attempt_at = EXCLUDED.last_attempt_at,
                  last_success_at = COALESCE(EXCLUDED.last_success_at, app.news_source_health.last_success_at),
                  item_count = EXCLUDED.item_count, error_kind = EXCLUDED.error_kind
            """), {"source": source, "status": source_status, "ok": source_status == "ok",
                   "count": count, "error_kind": error_kind[:80]})


def run_news_sync(engine: Engine) -> tuple[int, int, int]:
    """Полный цикл сбора новостей (Fear & Greed + Bybit Announcements + RSS) и записи в Postgres."""
    all_items: list[NewsItem] = []
    source_results: list[tuple[str, str, int, str]] = []
    def report(source: str, source_status: str, count: int, error_kind: str) -> None:
        source_results.append((source, source_status, count, error_kind))

    persisted_health: dict[str, tuple[str, datetime]] = {}
    with engine.connect() as conn:
        health_rows = conn.execute(
            text(
                """
                SELECT source, error_kind, last_attempt_at
                FROM app.news_source_health
                WHERE last_attempt_at IS NOT NULL
                """
            )
        ).mappings().all()
        for r in health_rows:
            if r["source"] and r["last_attempt_at"] is not None:
                persisted_health[str(r["source"])] = (str(r["error_kind"] or ""), r["last_attempt_at"])

    fng = fetch_fear_and_greed(report=report)
    if fng is not None:
        all_items.append(fng)
    all_items.extend(fetch_bybit_announcements(report=report))
    all_items.extend(fetch_rss_news(report=report, persisted_health=persisted_health))
    all_items.extend(fetch_telegram_channels(report=report))

    inserted, high_triggered = save_news_items(engine, all_items)
    backfill_news_rule_assessments(engine)
    save_source_health(engine, source_results)
    logger.info(
        "News Engine sync завершён: fetched=%s inserted=%s high_impact_triggered=%s",
        len(all_items),
        inserted,
        high_triggered,
    )
    return len(all_items), inserted, high_triggered
