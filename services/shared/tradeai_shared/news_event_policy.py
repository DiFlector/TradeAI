"""Консервативная интерпретация классификации новости для dry-run.

Модель классифицирует заявленное событие. Код независимо проверяет цитату,
актив, отрицание и формулировку; он не трактует оценку как прогноз цены.
"""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from tradeai_shared.news_symbols import extract_related_symbols

NEWS_EVENT_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
NEWS_EVENT_VERSION = "qwen_event_v5"

EventKind = Literal[
    "hack", "delisting", "insolvency", "restriction", "lawsuit", "asset_sale", "fund_outflow",
    "etf_approval", "spot_listing", "investment", "market_move", "other", "none",
]


class NewsEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    symbol: str = Field(max_length=30)
    event: EventKind
    claim: Literal["reported", "possible", "denied", "unclear"]
    relation: Literal["direct", "indirect", "none"]
    importance: Literal["high", "medium", "low", "unclear"]
    evidence_quote: str = Field(max_length=180)
    reason: str = Field(max_length=180, description="Краткое объяснение на русском языке")


class NewsEventAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")
    events: list[NewsEvent] = Field(max_length=4)


class EventDecision(BaseModel):
    symbol: str
    action: Literal["negative_reported", "negative_possible", "positive", "denied", "none", "uncertain"]
    reason: str
    event: EventKind
    evidence_quote: str = ""


_EVENT_PATTERNS: dict[str, re.Pattern[str]] = {
    "hack": re.compile(r"(?i)\b(hack(?:ed|ing|s)?|exploit(?:ed|s)?|stolen|theft|breach(?:ed)?|drain(?:ed)?)\b"),
    "delisting": re.compile(r"(?i)\bdelist(?:s|ed|ing)?\b"),
    "insolvency": re.compile(r"(?i)\b(bankrupt(?:cy)?|insolven\w*|chapter\s+11|receivership)\b"),
    "restriction": re.compile(r"(?i)\b(ban(?:s|ned|ning)?|prohibit\w*|restrict\w*|suspend\w*|halt\w*)\b"),
    "lawsuit": re.compile(r"(?i)\b(lawsuit|sues|sued|indict\w*|sanction\w*)\b"),
    "asset_sale": re.compile(r"(?i)\b(sale|sell(?:s|ing)?|sold)\b"),
    "fund_outflow": re.compile(r"(?i)\b(outflow\w*|withdraw\w*|shed|redemption\w*)\b"),
    "etf_approval": re.compile(r"(?i)\b(approv\w*|authorize\w*)\b"),
    "spot_listing": re.compile(r"(?i)\b(list(?:ed|ing|s)?|debut\w*)\b"),
    "investment": re.compile(r"(?i)\b(invest\w*|funding|purchase\w*|acquir\w*)\b"),
}
_NEGATION = re.compile(r"(?i)\b(no|not|never|den(?:y|ies|ied)|false|fake|hoax|untrue|debunk\w*)\b")
_POSSIBILITY = re.compile(
    r"(?i)\b(may|might|could|will|possible|potential\w*|consider\w*|propos\w*|plan\w*|"
    r"weigh\w*|explor\w*|expect\w*|schedul\w*|upcoming|set\s+to|rumou?r\w*|alleg\w*|"
    r"unconfirmed|open(?:s|ed)?\s+(?:the\s+)?door\s+to)\b"
)
_DERIVATIVE = re.compile(r"(?i)\b(perpetual|futures?|options?|leverage|margin)\b")
# Узкое исключение для описания подготовки к квантовым угрозам. Ни одна
# отрицательная формулировка не подавляется: при ней остаётся fail-closed.
_QUANTUM_SECURITY_UPGRADE = re.compile(
    r"(?i)\b(?:quantum[- ](?:safe|resistan(?:t|ce)|security|upgrade|proposal|method)|post[- ]quantum)\b"
)
_MARGIN_LIQUIDATION_RE = re.compile(
    r"(?i)\b(?:margin|loan|leveraged?|perp(?:etual)?|futures?)\b[\s\S]{0,60}\bliquidation\w*|\bliquidation\s+(?:levels?|risk|cascade)\b"
)
_ADVERSE_SOURCE_WORDS = re.compile(
    r"(?i)\b(hack\w*|exploit\w*|attack\w*|breach\w*|stol\w*|theft|thiev\w*|"
    r"drain\w*|loss(?:es)?|lost|vulnerab\w*|compromis\w*|fraud\w*|scam\w*|"
    r"breach\w*|phish\w*|threat\w*|risk\w*|fear\w*|ban\w*|restrict\w*|"
    r"suspend\w*|halt\w*|delist\w*|bankrupt\w*|insolven\w*|sell\w*|sold|"
    r"outflow\w*|liquidat\w*|lawsuit\w*|sanction\w*|seiz\w*|freez\w*|"
    r"shut\w*|collapse\w*|fail\w*|den(?:y|ied|ies)|false|unconfirmed|"
    r"steal\w*|ransom\w*|suspect\w*|alleg\w*|damag\w*|investig\w*|"
    r"unauthori\w*|siphon\w*|incident\w*|expos\w*|victim\w*|criminal\w*|"
    r"not|no|never|without|unable|may|might|could|potential\w*|warn\w*|"
    r"concern\w*|danger\w*|malicious|bug\w*|abandon\w*|downgrad\w*)\b"
    r"|(?i:взлом\w*|атак\w*|укра\w*|похищ\w*|потер\w*|угроз\w*|риск\w*|уязвим\w*)"
)
_REASON_DENIAL = re.compile(r"(?i)(опроверг\w*|ложн\w*|фальш\w*|отрица\w*|отрицан\w*|не\s+(?:был\w*|произош\w*|подтвержд\w*)|\bdenied\b|\bfalse\b|no\s+evidence)")
_REASON_POSSIBLE_EVENT = re.compile(r"(?i)может\s+(?:продать|быть\s+продан\w*|закрыть|быть\s+взломан\w*|приостанов\w*|делист\w*)")
_NEGATIVE = frozenset({"hack", "delisting", "insolvency", "restriction", "lawsuit", "asset_sale", "fund_outflow"})
_POSITIVE = frozenset({"etf_approval", "spot_listing", "investment"})


def evaluate_news_event(event: NewsEvent, *, title: str, summary: str, allowed_symbols: set[str]) -> EventDecision:
    """Возвращает ограниченное действие; ошибка/противоречие не закрывает позицию."""
    symbol = event.symbol.strip().upper().replace("-", "/")
    if "/" not in symbol and not symbol.endswith("USDT"):
        symbol += "/USDT"
    elif "/" not in symbol and symbol.endswith("USDT"):
        symbol = f"{symbol[:-4]}/USDT"

    def result(action: Literal["negative_reported", "negative_possible", "positive", "denied", "none", "uncertain"], reason: str) -> EventDecision:
        return EventDecision(symbol=symbol, action=action, reason=reason, event=event.event,
                             evidence_quote=event.evidence_quote if action != "uncertain" else "")

    if symbol not in allowed_symbols or event.relation == "indirect":
        return result("none", "Нет прямой связи с разрешённой парой")
    source_text = f"{title} {summary}"
    if (event.event == "hack" and symbol in extract_related_symbols(source_text)
            and _QUANTUM_SECURITY_UPGRADE.search(source_text)
            and not _ADVERSE_SOURCE_WORDS.search(source_text)
            and not any(_EVENT_PATTERNS[kind].search(source_text) for kind in _NEGATIVE)):
        return result("none", "В источнике описано улучшение квантовой защиты, сообщение о взломе отсутствует")
    if event.relation == "none":
        # Qwen иногда одновременно цитирует актив и отрицает его связь с событием.
        # Помечаем uncertain только если в самой цитате действительно присутствуют слова этого риска,
        # иначе не создаём ложную блокировку (например, постквантовый апгрейд без взлома).
        quote_has_neg = event.event in _NEGATIVE and bool(_EVENT_PATTERNS[event.event].search(event.evidence_quote))
        if (event.importance == "high" and quote_has_neg
                and symbol in extract_related_symbols(event.evidence_quote)
                and symbol in extract_related_symbols(f"{title} {summary}")):
            return result("uncertain", "Qwen противоречиво указала связь актива с событием")
        return result("none", "Нет прямой связи с разрешённой парой")
    if event.claim != "denied" and event.importance != "high":
        if (event.importance == "medium" and event.event in {"hack", "delisting", "insolvency", "restriction"}
                and symbol in extract_related_symbols(event.evidence_quote)
                and _EVENT_PATTERNS[event.event].search(event.evidence_quote)
                and re.sub(r"\s+", " ", event.evidence_quote).strip().casefold()
                in re.sub(r"\s+", " ", f"{title} {summary}").strip().casefold()):
            return result("uncertain", "Серьёзное событие требует проверки значимости")
        return result("none", "Модель не отнесла событие к высокой значимости")
    if event.event not in _NEGATIVE | _POSITIVE:
        # Если модель назвала серьёзную новость движением рынка, но сам заголовок
        # содержит актив и слова о негативном событии (не маржинальные ликвидации), требуется проверка.
        if (event.importance == "high" and event.relation == "direct"
                and symbol in extract_related_symbols(title)
                and not _MARGIN_LIQUIDATION_RE.search(f"{title} {event.evidence_quote}")
                and any(_EVENT_PATTERNS[kind].search(title) for kind in _NEGATIVE)):
            return result("uncertain", "Тип важного события по заголовку требует проверки")
        return result("none", "Тип события не входит в набор торговых ограничений")

    normalize = lambda s: re.sub(r"\s+", " ", s).strip().casefold()
    quote = normalize(event.evidence_quote)
    contexts: list[str] = []
    for source in (title, summary):
        normalized = normalize(source)
        start = normalized.find(quote) if quote else -1
        if start >= 0:
            contexts.append(normalized[max(0, start - 80):start + len(quote) + 80])
    if len(quote) < 8 or not contexts:
        return result("uncertain", "Цитата не найдена в исходном тексте")
    if symbol not in extract_related_symbols(event.evidence_quote):
        return result("uncertain", "Цитата не содержит упоминания актива")
    if not _EVENT_PATTERNS[event.event].search(event.evidence_quote):
        return result("uncertain", "Тип события не подтверждён словами в цитате")
    if event.event == "etf_approval" and not re.search(r"(?i)\betf\b", event.evidence_quote):
        return result("uncertain", "В цитате нет ETF")
    if event.event == "spot_listing" and _DERIVATIVE.search(event.evidence_quote):
        return result("uncertain", "Листинг дериватива не является листингом spot")
    negated = any(_NEGATION.search(context) for context in contexts)
    if event.claim == "denied":
        return result("denied", "Источник отрицает событие") if negated else result("uncertain", "Отрицание не подтверждено текстом")
    if negated or _REASON_DENIAL.search(event.reason):
        return result("uncertain", "Рядом с цитатой есть отрицание, требуется проверка")
    possible = (event.claim in ("possible", "unclear") or bool(_REASON_POSSIBLE_EVENT.search(event.reason))
                or any(_POSSIBILITY.search(context) for context in contexts))
    if event.event in _NEGATIVE:
        return result("negative_possible" if possible else "negative_reported",
                      "Возможный негатив: вход блокируется" if possible else "Источник сообщает о важном негативном событии")
    if possible:
        return result("uncertain", "Позитивное событие ещё не подтверждено текстом")
    return result("positive", "Источник сообщает о важном позитивном событии; требуется отдельный анализ")


def resolve_news_event_decisions(decisions: list[EventDecision]) -> list[EventDecision]:
    """Противоречивые выводы по одному активу не превращаются в выход или покупку."""
    groups: dict[str, list[EventDecision]] = {}
    for decision in decisions:
        if decision.action != "none":
            groups.setdefault(decision.symbol, []).append(decision)
    resolved: list[EventDecision] = []
    for symbol, items in groups.items():
        actions = {item.action for item in items}
        if ("uncertain" in actions or ("positive" in actions and actions & {"negative_reported", "negative_possible"})
                or ("denied" in actions and actions & {"negative_reported", "negative_possible"})):
            if len(items) == 1 and items[0].action == "uncertain":
                resolved.append(items[0])
            else:
                resolved.append(EventDecision(symbol=symbol, action="uncertain", event=items[0].event,
                                              reason="Противоречивые или неподтверждённые выводы Qwen"))
        elif "negative_possible" in actions:
            resolved.append(next(item for item in items if item.action == "negative_possible"))
        elif "negative_reported" in actions:
            resolved.append(next(item for item in items if item.action == "negative_reported"))
        elif "positive" in actions:
            resolved.append(next(item for item in items if item.action == "positive"))
        elif "denied" in actions:
            resolved.append(next(item for item in items if item.action == "denied"))
    return resolved


def supports_virtual_exit(decision: EventDecision, *, title: str, summary: str) -> bool:
    """Автовыход ограничен серьёзными событиями, а не рыночным настроением."""
    if decision.action != "negative_reported":
        return False
    if _DERIVATIVE.search(f"{title} {summary}"):
        return False
    if decision.event in ("hack", "insolvency"):
        return True
    if decision.event not in ("delisting", "restriction"):
        return False
    if decision.event == "restriction":
        return bool(re.search(r"(?i)\b(trad\w*|market|spot)\b", decision.evidence_quote))
    return True
