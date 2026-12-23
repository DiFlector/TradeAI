"""Изолированная исследовательская стратегия-наследник DualRegimeBasketStrategy для проверки порога 24ч оборота >= 5M USDT."""
from __future__ import annotations

import numpy as np
from pandas import DataFrame

from DualRegimeBasketStrategy import DualRegimeBasketStrategy


class DualRegimeLiquidityResearchStrategy(DualRegimeBasketStrategy):
    """Research-only: проверяет фильтр каузального 24ч оборота (6 закрытых 4h свечей >= 5M USDT) поверх DualRegimeBasketStrategy."""

    min_turnover_24h_usdt: float = 5_000_000.0

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = super().populate_indicators(dataframe, metadata)
        quote_vol = dataframe["close"].astype(float) * dataframe["volume"].astype(float)
        dataframe["turnover_24h_est"] = quote_vol.rolling(window=6, min_periods=6).sum()
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = super().populate_entry_trend(dataframe, metadata)
        liq_ok = dataframe["turnover_24h_est"].notna() & np.isfinite(dataframe["turnover_24h_est"]) & (
            dataframe["turnover_24h_est"] >= self.min_turnover_24h_usdt
        )
        dataframe.loc[~liq_ok, "enter_long"] = 0
        dataframe.loc[~liq_ok, "enter_tag"] = ""
        return dataframe
