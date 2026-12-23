from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from tradeai_shared.analytics_schemas import MarketPhase, MarketRegime, PostDropStage

TIMEFRAME_MINUTES: dict[str, int] = {
    "15m": 15,
    "1h": 60,
    "4h": 240,
    "1d": 1440,
}


@dataclass(frozen=True)
class TASnapshot:
    close: float
    candle_ts_utc: datetime
    market_regime: MarketRegime
    indicators: dict[str, float | None]
    levels: dict[str, float | None]
    signals: dict[str, bool] = field(default_factory=dict)
    candle_open_price: float | None = None
    candle_high_price: float | None = None
    candle_low_price: float | None = None
    candle_close_price: float | None = None
    candle_previous_close_price: float | None = None
    trend_regime: MarketRegime = "unknown"
    market_phase: MarketPhase = "unknown"
    is_high_volatility: bool = False
    post_drop_stage: PostDropStage = "unknown"


def drop_unclosed_candles(
    df: pd.DataFrame,
    *,
    timeframe_minutes: int,
    now_utc: datetime | None = None,
) -> pd.DataFrame:
    """Оставляет строго закрытые свечи (open_ts + timeframe <= now_utc)."""
    if df.empty:
        return df.copy()
    ordered = df.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    if now_utc is None:
        return ordered
    aware_now = now_utc if now_utc.tzinfo is not None else now_utc.replace(tzinfo=timezone.utc)
    close_ts = pd.to_datetime(ordered["date"], utc=True) + pd.to_timedelta(timeframe_minutes, unit="m")
    return ordered.loc[close_ts <= aware_now].reset_index(drop=True)


def _safe_float(val: Any, digits: int = 6) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if np.isnan(f) or np.isinf(f):
        return None
    return round(f, digits)


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.where(avg_loss > 0.0, 100.0).where(~(avg_gain.isna() | avg_loss.isna()))


def _compute_atr_and_adx(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0.0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0.0), 0.0)

    smooth_plus = plus_dm.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    smooth_minus = minus_dm.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

    atr_safe = atr.replace(0.0, np.nan)
    plus_di = 100.0 * (smooth_plus / atr_safe)
    minus_di = 100.0 * (smooth_minus / atr_safe)
    dx = 100.0 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan))
    adx = dx.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    return atr, adx, plus_di, minus_di


def _detect_rsi_divergence(
    close: pd.Series,
    rsi: pd.Series,
    lookback: int = 24,
) -> tuple[bool, bool]:
    """Каузальная проверка RSI-дивергенции на двух последних непересекающихся окнах."""
    if len(close) < lookback + 4:
        return False, False
    half = lookback // 2
    prev_slice_c = close.iloc[-(lookback) : -half]
    curr_slice_c = close.iloc[-half:]
    prev_slice_r = rsi.iloc[-(lookback) : -half]
    curr_slice_r = rsi.iloc[-half:]
    if prev_slice_r.isna().all() or curr_slice_r.isna().all():
        return False, False

    bullish = bool(
        curr_slice_c.min() < prev_slice_c.min() * 0.997
        and curr_slice_r.min() > prev_slice_r.min() + 2.0
        and float(rsi.iloc[-1]) < 45.0
    )
    bearish = bool(
        curr_slice_c.max() > prev_slice_c.max() * 1.003
        and curr_slice_r.max() < prev_slice_r.max() - 2.0
        and float(rsi.iloc[-1]) > 55.0
    )
    return bullish, bearish


def _classify_market_phase(
    *,
    trend_regime: MarketRegime,
    open_px: float,
    high_px: float,
    low_px: float,
    close_px: float,
    ema_9: float | None,
    ema_20: float | None,
    ema_50: float | None,
    vwap_20: float | None,
    rsi_14: float,
    adx_14: float,
    bb_width_pct: float,
    bb_width_q20: float | None,
    prior_high_20: float,
    prior_low_20: float,
    ret_1: float | None,
    ret_3: float | None,
    volume_zscore: float,
    macd_turning_up: bool,
) -> MarketPhase:
    """Строго каузально определяет текущую фазу рынка по закрытым индикаторам."""
    bullish_breakout = close_px > prior_high_20
    bearish_breakdown = close_px < prior_low_20
    dist_support_pct = ((close_px - prior_low_20) / close_px) * 100.0 if close_px > 0 else 999.0
    dist_resistance_pct = ((prior_high_20 - close_px) / close_px) * 100.0 if close_px > 0 else 999.0
    rng = high_px - low_px
    lower_wick_ratio = ((min(open_px, close_px) - low_px) / rng) if rng > 0 else 0.0
    channel_span = prior_high_20 - prior_low_20
    channel_width_pct = (channel_span / close_px) * 100.0 if close_px > 0 else 0.0
    pos_in_channel = ((close_px - prior_low_20) / channel_span) if channel_span > 0 else 0.5

    is_capitulation = (
        ((ret_1 is not None and ret_1 <= -0.04) or (ret_3 is not None and ret_3 <= -0.07))
        and volume_zscore >= 1.5
    ) or (bearish_breakdown and close_px < open_px and rsi_14 <= 28.0)
    if is_capitulation:
        return "capitulation"

    if bearish_breakdown and close_px < open_px:
        return "breakdown"

    if bullish_breakout and close_px > open_px:
        return "breakout_up"

    is_support_test = (
        channel_width_pct >= 2.0
        and close_px >= prior_low_20 * 0.998
        and pos_in_channel <= 0.40
        and dist_support_pct < dist_resistance_pct
        and (dist_support_pct <= 2.5 or low_px <= prior_low_20 * 1.01)
        and (close_px >= open_px or lower_wick_ratio >= 0.45)
    )
    if is_support_test:
        return "support_test"

    is_resistance_test = (
        channel_width_pct >= 2.0
        and close_px <= prior_high_20
        and pos_in_channel >= 0.60
        and dist_resistance_pct < dist_support_pct
        and (dist_resistance_pct <= 2.0 or high_px >= prior_high_20 * 0.992)
    )
    if is_resistance_test:
        return "resistance_test"

    is_pullback_uptrend = (
        ema_20 is not None
        and ema_50 is not None
        and ema_20 > ema_50
        and close_px > ema_50 * 1.002
        and (low_px <= ema_20 * 1.008 or close_px <= ema_20 * 1.015)
        and 38.0 <= rsi_14 <= 62.0
    )
    if is_pullback_uptrend:
        return "pullback_in_uptrend"

    is_rebound = (
        (trend_regime == "downtrend" or (ema_20 is not None and ema_50 is not None and ema_20 < ema_50))
        and ema_9 is not None
        and close_px > ema_9
        and ((ema_20 is not None and close_px > ema_20) or (vwap_20 is not None and close_px > vwap_20))
        and macd_turning_up
        and close_px >= prior_low_20 * 1.02
    )
    if is_rebound:
        return "rebound"

    is_squeeze = (
        adx_14 < 22.0
        and bb_width_pct <= 8.5
        and (bb_width_pct <= 6.5 or (bb_width_q20 is not None and bb_width_pct <= bb_width_q20))
    )
    if is_squeeze:
        return "squeeze"

    if trend_regime == "uptrend":
        return "uptrend"
    if trend_regime == "downtrend":
        return "downtrend"
    return "accumulation"


def compute_market_phases_df(df: pd.DataFrame) -> pd.DataFrame:
    """Рассчитывает строго каузальные фазы рынка по всему OHLCV DataFrame (идентично compute_ta_snapshot)."""
    out = df.copy()
    if out.empty:
        out["trend_regime"] = []
        out["market_phase"] = []
        return out

    open_s = out["open"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    close = out["close"].astype(float)
    volume = out["volume"].astype(float)

    ema_9 = close.ewm(span=9, adjust=False).mean()
    ema_20 = close.ewm(span=20, adjust=False).mean()
    ema_50 = close.ewm(span=50, adjust=False).mean()
    rsi_14 = _compute_rsi(close, 14)

    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd = ema_12 - ema_26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    macd_hist = macd - macd_signal
    macd_turning_up = (
        (macd_hist > macd_hist.shift(1))
        & ((macd_hist > 0.0) | (macd_hist.shift(1) > macd_hist.shift(2)))
    ).fillna(False)

    bb_mid = close.rolling(20, min_periods=20).mean()
    bb_std = close.rolling(20, min_periods=20).std(ddof=0)
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std
    bb_width_pct = ((bb_upper - bb_lower) / bb_mid.replace(0.0, np.nan)) * 100.0
    bb_width_q20 = bb_width_pct.shift(1).rolling(50, min_periods=20).quantile(0.20)

    atr_14, adx_14, _, _ = _compute_atr_and_adx(high, low, close, 14)
    atr_pct = (atr_14 / close.replace(0.0, np.nan)) * 100.0

    typical_price = (high + low + close) / 3.0
    rolling_pv = (typical_price * volume).rolling(20, min_periods=20).sum()
    rolling_vol = volume.rolling(20, min_periods=20).sum().replace(0.0, np.nan)
    vwap_20 = rolling_pv / rolling_vol

    vol_mean = volume.shift(1).rolling(20, min_periods=1).mean()
    vol_std = volume.shift(1).rolling(20, min_periods=1).std(ddof=0)
    volume_zscore = ((volume - vol_mean) / vol_std.replace(0.0, np.nan)).fillna(0.0)

    prior_high_20 = high.shift(1).rolling(20, min_periods=1).max()
    prior_low_20 = low.shift(1).rolling(20, min_periods=1).min()
    ret_1 = close.pct_change(1)
    ret_3 = close.pct_change(3)

    n = len(out)
    phases: list[MarketPhase] = ["unknown"] * n
    trends: list[MarketRegime] = ["unknown"] * n
    high_vols: list[bool] = [False] * n

    o_arr = open_s.to_numpy(dtype=float)
    h_arr = high.to_numpy(dtype=float)
    l_arr = low.to_numpy(dtype=float)
    c_arr = close.to_numpy(dtype=float)
    e9_arr = ema_9.to_numpy(dtype=float)
    e20_arr = ema_20.to_numpy(dtype=float)
    e50_arr = ema_50.to_numpy(dtype=float)
    vw_arr = vwap_20.to_numpy(dtype=float)
    rsi_arr = rsi_14.to_numpy(dtype=float)
    adx_arr = adx_14.to_numpy(dtype=float)
    atr_arr = atr_pct.to_numpy(dtype=float)
    bbw_arr = bb_width_pct.to_numpy(dtype=float)
    bbq_arr = bb_width_q20.to_numpy(dtype=float)
    ph20_arr = prior_high_20.to_numpy(dtype=float)
    pl20_arr = prior_low_20.to_numpy(dtype=float)
    r1_arr = ret_1.to_numpy(dtype=float)
    r3_arr = ret_3.to_numpy(dtype=float)
    vz_arr = volume_zscore.to_numpy(dtype=float)
    mup_arr = macd_turning_up.to_numpy(dtype=bool)

    for i in range(29, n):
        c_px = c_arr[i]
        e20_px = e20_arr[i]
        e50_px = e50_arr[i]
        adx_val = adx_arr[i] if not np.isnan(adx_arr[i]) else 0.0
        atr_val = atr_arr[i] if not np.isnan(atr_arr[i]) else 0.0
        bbw_val = bbw_arr[i] if not np.isnan(bbw_arr[i]) else 0.0
        rsi_val = rsi_arr[i] if not np.isnan(rsi_arr[i]) else 50.0
        ph_val = ph20_arr[i]
        pl_val = pl20_arr[i]
        if np.isnan(ph_val) or np.isnan(pl_val):
            continue

        if adx_val >= 20.0 and e20_px > e50_px and c_px > e50_px:
            tr: MarketRegime = "uptrend"
        elif adx_val >= 20.0 and e20_px < e50_px and c_px < e50_px:
            tr = "downtrend"
        else:
            tr = "sideways"
        trends[i] = tr
        high_vols[i] = bool(atr_val >= 4.5 or bbw_val >= 18.0)
        phases[i] = _classify_market_phase(
            trend_regime=tr,
            open_px=o_arr[i],
            high_px=h_arr[i],
            low_px=l_arr[i],
            close_px=c_px,
            ema_9=None if np.isnan(e9_arr[i]) else float(e9_arr[i]),
            ema_20=None if np.isnan(e20_px) else float(e20_px),
            ema_50=None if np.isnan(e50_px) else float(e50_px),
            vwap_20=None if np.isnan(vw_arr[i]) else float(vw_arr[i]),
            rsi_14=float(rsi_val),
            adx_14=float(adx_val),
            bb_width_pct=float(bbw_val),
            bb_width_q20=None if np.isnan(bbq_arr[i]) else float(bbq_arr[i]),
            prior_high_20=float(ph_val),
            prior_low_20=float(pl_val),
            ret_1=None if np.isnan(r1_arr[i]) else float(r1_arr[i]),
            ret_3=None if np.isnan(r3_arr[i]) else float(r3_arr[i]),
            volume_zscore=float(vz_arr[i]),
            macd_turning_up=bool(mup_arr[i]),
        )

    out["ta_trend_regime"] = trends
    out["market_phase"] = phases
    out["ta_is_high_volatility"] = high_vols
    out["ta_prior_high_20"] = prior_high_20
    out["ta_prior_low_20"] = prior_low_20
    out["ta_bb_width_pct"] = bb_width_pct
    out["ta_macd_turning_up"] = macd_turning_up
    out["ta_volume_zscore"] = volume_zscore
    out["ta_vwap_20"] = vwap_20
    return out


def compute_ta_snapshot(
    df: pd.DataFrame,
    *,
    timeframe: str = "4h",
    now_utc: datetime | None = None,
) -> TASnapshot:
    """Рассчитывает полный каузальный TA-снимок строго по закрытым свечам."""
    tf_minutes = TIMEFRAME_MINUTES.get(timeframe, 240)
    clean = drop_unclosed_candles(df, timeframe_minutes=tf_minutes, now_utc=now_utc)
    if len(clean) < 30:
        raise ValueError(f"Недостаточно закрытых свечей для TA-анализа: {len(clean)} < 30.")

    high = clean["high"].astype(float)
    low = clean["low"].astype(float)
    close = clean["close"].astype(float)
    volume = clean["volume"].astype(float)

    # Базовые скользящие
    ema_9 = close.ewm(span=9, adjust=False).mean()
    ema_20 = close.ewm(span=20, adjust=False).mean()
    ema_50 = close.ewm(span=50, adjust=False).mean()
    ema_100 = close.ewm(span=100, adjust=False).mean() if len(close) >= 100 else pd.Series([np.nan] * len(close))
    ema_200 = close.ewm(span=200, adjust=False).mean() if len(close) >= 200 else pd.Series([np.nan] * len(close))
    sma_50 = close.rolling(50, min_periods=50).mean()
    sma_200 = close.rolling(200, min_periods=200).mean()

    # Импульс и осцилляторы
    rsi_14 = _compute_rsi(close, 14)
    rsi_min = rsi_14.rolling(14, min_periods=14).min()
    rsi_max = rsi_14.rolling(14, min_periods=14).max()
    stoch_rsi = ((rsi_14 - rsi_min) / (rsi_max - rsi_min).replace(0.0, np.nan)) * 100.0
    stoch_rsi_k = stoch_rsi.rolling(3, min_periods=3).mean()

    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd = ema_12 - ema_26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    macd_hist = macd - macd_signal

    # Волатильность и тренд
    bb_mid = close.rolling(20, min_periods=20).mean()
    bb_std = close.rolling(20, min_periods=20).std(ddof=0)
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std
    bb_width_pct = ((bb_upper - bb_lower) / bb_mid.replace(0.0, np.nan)) * 100.0
    bb_width_q20 = bb_width_pct.shift(1).rolling(50, min_periods=20).quantile(0.20)
    bb_pos = (close - bb_lower) / (bb_upper - bb_lower).replace(0.0, np.nan)

    atr_14, adx_14, plus_di, minus_di = _compute_atr_and_adx(high, low, close, 14)
    atr_pct = (atr_14 / close.replace(0.0, np.nan)) * 100.0

    # Объёмные индикаторы (VWAP 20 баров + OBV + volume z-score)
    typical_price = (high + low + close) / 3.0
    rolling_pv = (typical_price * volume).rolling(20, min_periods=20).sum()
    rolling_vol = volume.rolling(20, min_periods=20).sum().replace(0.0, np.nan)
    vwap_20 = rolling_pv / rolling_vol

    direction = np.sign(close.diff().fillna(0.0))
    obv = (direction * volume).cumsum()
    obv_delta_10 = float(obv.iloc[-1] - obv.iloc[-11]) if len(obv) >= 11 else 0.0

    prev_vol = volume.iloc[-21:-1]
    vol_mean = float(prev_vol.mean()) if len(prev_vol) > 0 else 0.0
    vol_std = float(prev_vol.std(ddof=0)) if len(prev_vol) > 0 else 0.0
    volume_zscore = (float(volume.iloc[-1]) - vol_mean) / vol_std if vol_std > 0 else 0.0

    # Уровни поддержки/сопротивления (строго по предшествующим 20 барам, без текущей свечи)
    open_s = clean["open"].astype(float)
    prior_high_20 = float(high.iloc[-21:-1].max())
    prior_low_20 = float(low.iloc[-21:-1].min())
    last_open = float(open_s.iloc[-1])
    last_high = float(high.iloc[-1])
    last_low = float(low.iloc[-1])
    last_close = float(close.iloc[-1])
    last_ema9 = float(ema_9.iloc[-1])
    last_ema20 = float(ema_20.iloc[-1])
    last_ema50 = float(ema_50.iloc[-1])
    last_adx = float(adx_14.iloc[-1]) if not np.isnan(adx_14.iloc[-1]) else 0.0
    last_atr_pct = float(atr_pct.iloc[-1]) if not np.isnan(atr_pct.iloc[-1]) else 0.0
    last_bb_width = float(bb_width_pct.iloc[-1]) if not np.isnan(bb_width_pct.iloc[-1]) else 0.0
    last_bb_q20 = float(bb_width_q20.iloc[-1]) if not np.isnan(bb_width_q20.iloc[-1]) else None
    last_rsi = float(rsi_14.iloc[-1]) if not np.isnan(rsi_14.iloc[-1]) else 50.0
    last_vwap20 = float(vwap_20.iloc[-1]) if not np.isnan(vwap_20.iloc[-1]) else None

    ret_1 = close.pct_change(1)
    ret_3 = close.pct_change(3)
    last_ret1 = float(ret_1.iloc[-1]) if not np.isnan(ret_1.iloc[-1]) else None
    last_ret3 = float(ret_3.iloc[-1]) if not np.isnan(ret_3.iloc[-1]) else None
    rng_last = last_high - last_low
    last_lower_wick_ratio = ((min(last_open, last_close) - last_low) / rng_last) if rng_last > 0 else 0.0

    # Определение рыночного режима
    if last_adx >= 20.0 and last_ema20 > last_ema50 and last_close > last_ema50:
        trend_regime: MarketRegime = "uptrend"
    elif last_adx >= 20.0 and last_ema20 < last_ema50 and last_close < last_ema50:
        trend_regime = "downtrend"
    else:
        trend_regime = "sideways"
    is_high_volatility = last_atr_pct >= 4.5 or last_bb_width >= 18.0
    regime: MarketRegime = "high_volatility" if is_high_volatility else trend_regime

    bullish_div, bearish_div = _detect_rsi_divergence(close, rsi_14)
    bullish_breakout = last_close > prior_high_20
    bearish_breakdown = last_close < prior_low_20
    volume_spike = volume_zscore >= 2.0
    oversold = last_rsi <= 32.0
    overbought = last_rsi >= 70.0
    macd_bullish = bool(
        len(macd_hist) >= 2
        and not np.isnan(macd_hist.iloc[-1])
        and not np.isnan(macd_hist.iloc[-2])
        and macd_hist.iloc[-1] > 0.0
        and macd_hist.iloc[-1] > macd_hist.iloc[-2]
    )
    macd_turning_up = bool(
        len(macd_hist) >= 3
        and not np.isnan(macd_hist.iloc[-1])
        and not np.isnan(macd_hist.iloc[-2])
        and macd_hist.iloc[-1] > macd_hist.iloc[-2]
        and (
            macd_hist.iloc[-1] > 0.0
            or (not np.isnan(macd_hist.iloc[-3]) and macd_hist.iloc[-2] > macd_hist.iloc[-3])
        )
    )
    market_phase = _classify_market_phase(
        trend_regime=trend_regime,
        open_px=last_open,
        high_px=last_high,
        low_px=last_low,
        close_px=last_close,
        ema_9=last_ema9,
        ema_20=last_ema20,
        ema_50=last_ema50,
        vwap_20=last_vwap20,
        rsi_14=last_rsi,
        adx_14=last_adx,
        bb_width_pct=last_bb_width,
        bb_width_q20=last_bb_q20,
        prior_high_20=prior_high_20,
        prior_low_20=prior_low_20,
        ret_1=last_ret1,
        ret_3=last_ret3,
        volume_zscore=volume_zscore,
        macd_turning_up=macd_turning_up,
    )

    candle_ts = pd.to_datetime(clean["date"].iloc[-1], utc=True).to_pydatetime()

    from tradeai_ai_worker.post_drop_analyzer import compute_post_drop_df

    post_drop_stage: PostDropStage = "normal"
    pd_in_ctx = False
    pd_drop_depth: float | None = None
    pd_retrace: float | None = None
    pd_bvol: float | None = None
    pd_higher_low = False
    pd_upper_rejection = False
    pd_bars_ev = 0.0
    pd_bars_since = 0.0
    pd_drop_low: float | None = None
    pd_overhead: float | None = None
    pd_dist_ovh: float | None = None

    if len(clean) >= 43:
        pd_df = compute_post_drop_df(clean)
        pd_row = pd_df.iloc[-1]
        raw_pd_stage = str(pd_row["post_drop_stage"] or "normal")
        if raw_pd_stage in (
            "normal",
            "crash_selloff",
            "drop_resistance",
            "weak_relief_bounce",
            "failed_bounce_risk",
            "base_higher_low",
            "confirmed_recovery",
        ):
            post_drop_stage = raw_pd_stage  # type: ignore[assignment]
        pd_in_ctx = bool(pd_row["in_post_drop_context"])
        pd_drop_depth = _safe_float(pd_row["pd_drop_depth_pct"], 2)
        pd_retrace = _safe_float(pd_row["pd_retrace_pct"], 1)
        pd_bvol = _safe_float(pd_row["pd_bounce_vol_ratio"], 2)
        pd_higher_low = bool(pd_row["pd_higher_low_formed"])
        pd_upper_rejection = bool(pd_row["pd_upper_rejection"])
        pd_bars_ev = float(int(pd_row["pd_bars_above_ema20_vwap"]))
        pd_bars_since = float(int(pd_row["pd_bars_since_low"]))
        pd_drop_low = _safe_float(pd_row["pd_drop_low"], 6)
        pd_overhead = _safe_float(pd_row["pd_overhead_resistance"], 6)
        pd_dist_ovh = _safe_float(pd_row["pd_dist_to_overhead_pct"], 2)

    indicators: dict[str, float | None] = {
        "rsi_14": _safe_float(rsi_14.iloc[-1], 2),
        "stoch_rsi_k": _safe_float(stoch_rsi_k.iloc[-1], 2),
        "macd": _safe_float(macd.iloc[-1], 6),
        "macd_signal": _safe_float(macd_signal.iloc[-1], 6),
        "macd_hist": _safe_float(macd_hist.iloc[-1], 6),
        "ema_9": _safe_float(ema_9.iloc[-1], 6),
        "ema_20": _safe_float(ema_20.iloc[-1], 6),
        "ema_50": _safe_float(ema_50.iloc[-1], 6),
        "ema_100": _safe_float(ema_100.iloc[-1], 6),
        "ema_200": _safe_float(ema_200.iloc[-1], 6),
        "sma_50": _safe_float(sma_50.iloc[-1], 6),
        "sma_200": _safe_float(sma_200.iloc[-1], 6),
        "bb_upper": _safe_float(bb_upper.iloc[-1], 6),
        "bb_mid": _safe_float(bb_mid.iloc[-1], 6),
        "bb_lower": _safe_float(bb_lower.iloc[-1], 6),
        "bb_width_pct": _safe_float(bb_width_pct.iloc[-1], 2),
        "bb_pos": _safe_float(bb_pos.iloc[-1], 3),
        "atr_14": _safe_float(atr_14.iloc[-1], 6),
        "atr_pct": _safe_float(atr_pct.iloc[-1], 2),
        "adx_14": _safe_float(adx_14.iloc[-1], 2),
        "plus_di": _safe_float(plus_di.iloc[-1], 2),
        "minus_di": _safe_float(minus_di.iloc[-1], 2),
        "vwap_20": _safe_float(vwap_20.iloc[-1], 6),
        "obv_delta_10": _safe_float(obv_delta_10, 2),
        "volume_zscore": _safe_float(volume_zscore, 2),
        "ret_4h_pct": _safe_float(last_ret1 * 100.0, 2) if last_ret1 is not None else None,
        "ret_12h_pct": _safe_float(last_ret3 * 100.0, 2) if last_ret3 is not None else None,
        "lower_wick_ratio": _safe_float(last_lower_wick_ratio, 3),
        "pd_in_context": 1.0 if pd_in_ctx else 0.0,
        "pd_drop_depth_pct": pd_drop_depth,
        "pd_retrace_pct": pd_retrace,
        "pd_bounce_vol_ratio": pd_bvol,
        "pd_higher_low": 1.0 if pd_higher_low else 0.0,
        "pd_bars_above_ema20_vwap": pd_bars_ev,
        "pd_bars_since_low": pd_bars_since,
    }

    levels: dict[str, float | None] = {
        "support_20": _safe_float(prior_low_20, 6),
        "resistance_20": _safe_float(prior_high_20, 6),
        "distance_to_support_pct": _safe_float(((last_close - prior_low_20) / last_close) * 100.0, 2)
        if last_close > 0
        else None,
        "distance_to_resistance_pct": _safe_float(((prior_high_20 - last_close) / last_close) * 100.0, 2)
        if last_close > 0
        else None,
        "pd_drop_low": pd_drop_low,
        "pd_overhead_resistance": pd_overhead,
        "pd_dist_to_overhead_pct": pd_dist_ovh,
    }

    weak_bounce_under_ceiling = bool(
        post_drop_stage == "weak_relief_bounce"
        and pd_dist_ovh is not None
        and pd_dist_ovh <= 2.5
        and pd_bvol is not None
        and pd_bvol < 0.75
    )

    signals = {
        "bullish_breakout": bullish_breakout,
        "bearish_breakdown": bearish_breakdown,
        "volume_spike": volume_spike,
        "oversold": oversold,
        "overbought": overbought,
        "bullish_divergence": bullish_div,
        "bearish_divergence": bearish_div,
        "macd_bullish": macd_bullish,
        "macd_turning_up": macd_turning_up,
        "above_vwap": bool(indicators["vwap_20"] is not None and last_close > indicators["vwap_20"]),
        "rebound": market_phase == "rebound",
        "support_test": market_phase == "support_test",
        "resistance_test": market_phase == "resistance_test",
        "pullback_in_uptrend": market_phase == "pullback_in_uptrend",
        "squeeze": market_phase == "squeeze",
        "capitulation": market_phase == "capitulation",
        "accumulation": market_phase == "accumulation",
        "pd_in_context": pd_in_ctx,
        "pd_higher_low_formed": pd_higher_low,
        "pd_upper_rejection": pd_upper_rejection,
        "pd_failed_bounce_risk": post_drop_stage == "failed_bounce_risk",
        "pd_weak_bounce_under_ceiling": weak_bounce_under_ceiling,
        "pd_confirmed_recovery": post_drop_stage == "confirmed_recovery",
    }

    return TASnapshot(
        close=last_close,
        candle_ts_utc=candle_ts,
        market_regime=regime,
        indicators=indicators,
        levels=levels,
        signals=signals,
        candle_open_price=last_open,
        candle_high_price=last_high,
        candle_low_price=last_low,
        candle_close_price=last_close,
        candle_previous_close_price=float(close.iloc[-2]),
        trend_regime=trend_regime,
        market_phase=market_phase,
        is_high_volatility=is_high_volatility,
        post_drop_stage=post_drop_stage,
    )
