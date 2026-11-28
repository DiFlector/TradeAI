from __future__ import annotations

from pandas import DataFrame

from freqtrade.strategy import IStrategy


class BaselineResearchStrategy(IStrategy):
    """
    Базовая исследовательская стратегия-заготовка (Этап 0/2 ROADMAP).
    - Только spot (can_short = False).
    - Только закрытые свечи (process_only_new_candles = True).
    - Без lookahead: используются исключительно каузальные скользящие средние.
    Не является торговой рекомендацией; используется для проверки контура и baseline.
    """

    INTERFACE_VERSION = 3
    can_short: bool = False
    timeframe: str = "15m"
    process_only_new_candles: bool = True
    startup_candle_count: int = 100

    minimal_roi: dict[str, float] = {
        "0": 0.02,
        "60": 0.01,
        "120": 0.0,
    }
    stoploss: float = -0.02
    use_exit_signal: bool = True
    exit_profit_only: bool = False
    ignore_roi_if_entry_signal: bool = False

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["ema_fast"] = dataframe["close"].ewm(span=9, adjust=False).mean()
        dataframe["ema_slow"] = dataframe["close"].ewm(span=21, adjust=False).mean()
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[
            (dataframe["ema_fast"] > dataframe["ema_slow"])
            & (dataframe["ema_fast"].shift(1) <= dataframe["ema_slow"].shift(1))
            & (dataframe["volume"] > 0),
            "enter_long",
        ] = 1
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[
            (dataframe["ema_fast"] < dataframe["ema_slow"])
            & (dataframe["ema_fast"].shift(1) >= dataframe["ema_slow"].shift(1)),
            "exit_long",
        ] = 1
        return dataframe
