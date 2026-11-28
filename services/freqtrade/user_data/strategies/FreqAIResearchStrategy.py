from __future__ import annotations

import numpy as np
from pandas import DataFrame

from freqtrade.strategy import IStrategy


class FreqAIResearchStrategy(IStrategy):
    """
    Исследовательская стратегия Этапа 3 с FreqAI (CatBoostRegressor).
    - Только spot (can_short = False), только закрытые свечи.
    - Все признаки строго каузальные (на основе прошлых и текущей закрытой свечи).
    - Вход разрешён только при достоверном прогнозе (do_predict == 1)
      и прогнозной доходности выше порога комиссий.
    """

    INTERFACE_VERSION = 3
    can_short: bool = False
    timeframe: str = "15m"
    process_only_new_candles: bool = True
    startup_candle_count: int = 100

    minimal_roi: dict[str, float] = {
        "0": 0.015,
        "60": 0.008,
        "120": 0.0,
    }
    stoploss: float = -0.02
    use_exit_signal: bool = True
    exit_profit_only: bool = False

    def feature_engineering_expand_all(
        self, dataframe: DataFrame, period: int, metadata: dict, **kwargs
    ) -> DataFrame:
        ema = dataframe["close"].ewm(span=period, adjust=False).mean()
        dataframe[f"%-ema_ratio_{period}"] = (dataframe["close"] / ema) - 1.0
        dataframe[f"%-vol_{period}"] = (
            np.log(dataframe["close"] / dataframe["close"].shift(1))
            .rolling(window=period, min_periods=period)
            .std()
        )
        return dataframe

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        log_ret = np.log(dataframe["close"] / dataframe["close"].shift(1))
        dataframe["%-ret_1"] = log_ret
        dataframe["%-ret_4"] = np.log(dataframe["close"] / dataframe["close"].shift(4))
        dataframe["%-ret_16"] = np.log(dataframe["close"] / dataframe["close"].shift(16))
        dataframe["%-range_pct"] = (dataframe["high"] - dataframe["low"]) / dataframe["close"]
        vol_ma = dataframe["volume"].rolling(window=20, min_periods=20).mean()
        dataframe["%-vol_ratio_20"] = dataframe["volume"] / vol_ma.replace(0, np.nan)
        return dataframe

    def set_freqai_targets(self, dataframe: DataFrame, metadata: dict, **kwargs) -> DataFrame:
        horizon = int(self.freqai_info["feature_parameters"]["label_period_candles"])
        dataframe["&-s_close_fwd"] = (
            dataframe["close"].shift(-horizon) / dataframe["close"]
        ) - 1.0
        return dataframe

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = self.freqai.start(dataframe, metadata, self)
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[
            (dataframe["do_predict"] == 1)
            & (dataframe["&-s_close_fwd"] > 0.0025)
            & (dataframe["volume"] > 0),
            "enter_long",
        ] = 1
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[
            (dataframe["do_predict"] == 1)
            & (dataframe["&-s_close_fwd"] < -0.001),
            "exit_long",
        ] = 1
        return dataframe
