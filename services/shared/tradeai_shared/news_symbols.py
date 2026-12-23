"""Единое осторожное распознавание упоминаний торговых пар в тексте новости."""
from __future__ import annotations

import re

PAIR_ALIASES_CI: dict[str, tuple[str, ...]] = {
    "BTC/USDT": ("btc", "bitcoin", "бтс"),
    "ETH/USDT": ("eth", "ethereum", "ether"),
    "SOL/USDT": ("sol", "solana"),
    "XRP/USDT": ("xrp", "ripple"),
    "DOGE/USDT": ("doge", "dogecoin"),
    "ADA/USDT": ("ada", "cardano", "кардано"),
    "LINK/USDT": ("chainlink", "$link", "link/usdt"),
    "AVAX/USDT": ("avax", "avalanche"),
    "LTC/USDT": ("ltc", "litecoin"),
    "SUI/USDT": ("sui",),
    "NEAR/USDT": ("near protocol", "$near", "near/usdt"),
    "TRX/USDT": ("trx", "tron"),
    "OP/USDT": ("optimism", "$op", "op/usdt"),
    "UNI/USDT": ("uniswap", "$uni", "uni/usdt"),
    "BNB/USDT": ("bnb", "binance coin"),
    "DOT/USDT": ("polkadot", "$dot", "dot/usdt"),
    "FIL/USDT": ("filecoin", "$fil", "fil/usdt"),
    "BCH/USDT": ("bch", "bitcoin cash"),
    "XLM/USDT": ("xlm", "stellar"),
    "ICP/USDT": ("icp", "internet computer"),
}
PAIR_CYRILLIC_STEMS: dict[str, tuple[str, ...]] = {
    "BTC/USDT": (r"биткоин\w*(?!\s+кэш\w*)",),
    "ETH/USDT": (r"эфириум\w*", r"этериум\w*"),
    "SOL/USDT": (r"солан\w*",),
    "XRP/USDT": (r"рипл\w*",),
    "DOGE/USDT": (r"догикоин\w*", r"догекоин\w*"),
    "LINK/USDT": (r"чейнлинк\w*", r"чейлинк\w*"),
    "AVAX/USDT": (r"аваланч\w*",),
    "LTC/USDT": (r"лайткоин\w*",),
    "TRX/USDT": (r"трон",),
    "UNI/USDT": (r"юнисвоп\w*",),
    "DOT/USDT": (r"полкадот\w*",),
    "FIL/USDT": (r"файлкоин\w*",),
    "BCH/USDT": (r"биткоин\s+кэш\w*",),
    "XLM/USDT": (r"стеллар\w*",),
}
PAIR_TICKERS_UPPER_ONLY: dict[str, str] = {
    "LINK/USDT": "LINK", "NEAR/USDT": "NEAR", "OP/USDT": "OP",
    "UNI/USDT": "UNI", "DOT/USDT": "DOT", "FIL/USDT": "FIL",
}


def extract_related_symbols(text_content: str) -> list[str]:
    """Только упоминание, не доказательство прямого влияния на актив."""
    lowered = text_content.lower()
    matched: list[str] = []
    for pair, aliases in PAIR_ALIASES_CI.items():
        for alias in aliases:
            if alias.startswith("$"):
                if re.search(rf"{re.escape(alias)}(?![a-zа-яё0-9])", lowered):
                    matched.append(pair)
                    break
            else:
                suffix = r"(?!\s+cash\b)" if pair == "BTC/USDT" and alias == "bitcoin" else ""
                if re.search(rf"(?<![a-zа-яё0-9]){re.escape(alias)}(?![a-zа-яё0-9]){suffix}", lowered):
                    matched.append(pair)
                    break
    for pair, patterns in PAIR_CYRILLIC_STEMS.items():
        if pair in matched:
            continue
        for pat in patterns:
            if re.search(rf"(?<![a-zа-яё0-9]){pat}(?![a-zа-яё0-9])", lowered):
                matched.append(pair)
                break
    for pair, ticker in PAIR_TICKERS_UPPER_ONLY.items():
        if pair not in matched and re.search(rf"(?<![A-Za-z0-9]){re.escape(ticker)}(?![A-Za-z0-9])", text_content):
            matched.append(pair)
    return sorted(set(matched))
