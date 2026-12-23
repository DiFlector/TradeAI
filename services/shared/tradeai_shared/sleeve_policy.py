"""Единая политика рукавов мульти-стратегии MultiSleeveDryRunStrategy и API /api/v1/portfolio/sleeves."""
from __future__ import annotations

from dataclasses import dataclass

MIN_SAFE_BYBIT_STAKE_USDT: float = 6.0


@dataclass(frozen=True)
class SleeveSpec:
    key: str
    weight: float
    max_slots: int
    base_stake_pct: float
    title: str
    description: str


SLEEVE_SPECS: tuple[SleeveSpec, ...] = (
    SleeveSpec(
        key="s1_liq5m_softshock",
        weight=0.20,
        max_slots=4,
        base_stake_pct=0.20,
        title="DualRegime 5M + SoftShock S4",
        description="Оборот >= 5M USDT + breadth+1 после шока",
    ),
    SleeveSpec(
        key="s2_tiered_2m5m_softshock",
        weight=0.20,
        max_slots=4,
        base_stake_pct=0.20,
        title="Tiered L7 (2M/5M) + SoftShock S4",
        description="Sweep >= 2M USDT, Donchian >= 5M USDT + S4",
    ),
    SleeveSpec(
        key="s3_confluence_softshock",
        weight=0.20,
        max_slots=4,
        base_stake_pct=0.20,
        title="Confluence + AI (score >= 4)",
        description="Накопительный скоринг + AI (+1/0/-1) + S4 + Qwen veto",
    ),
    SleeveSpec(
        key="s4_top10m_softshock",
        weight=0.20,
        max_slots=4,
        base_stake_pct=0.20,
        title="Top Liquidity 10M + SoftShock S4",
        description="Консервативный топ ликвидности >= 10M USDT + S4",
    ),
    SleeveSpec(
        key="s5_ai_direct",
        weight=0.20,
        max_slots=2,
        base_stake_pct=0.25,
        title="AI Direct BUY (наблюдательный)",
        description="Изолированный рукав прямых AI BUY (risk_check + >=5M + net R:R >= 1.65, до 2 слотов)",
    ),
)

SLEEVE_KEYS: tuple[str, ...] = tuple(spec.key for spec in SLEEVE_SPECS)
SLEEVE_BY_KEY: dict[str, SleeveSpec] = {spec.key: spec for spec in SLEEVE_SPECS}


def is_ai_direct_tag(tag: str | None) -> bool:
    """Строго проверяет формат тега прямого AI-входа: ai_<positive_int>."""
    return isinstance(tag, str) and tag.startswith("ai_") and tag[3:].isdigit() and int(tag[3:]) > 0


def sleeve_from_tag(tag: str | None) -> str | None:
    """Определяет рукав стратегии по enter_tag (или None для неизвестного тега)."""
    if not isinstance(tag, str) or not tag:
        return None
    if tag.startswith("s1_") or tag in ("sweep_4h", "donchian_4h"):
        return "s1_liq5m_softshock"
    if tag.startswith("s2_"):
        return "s2_tiered_2m5m_softshock"
    if tag.startswith("s3_"):
        return "s3_confluence_softshock"
    if tag.startswith("s4_"):
        return "s4_top10m_softshock"
    if is_ai_direct_tag(tag):
        return "s5_ai_direct"
    return None
