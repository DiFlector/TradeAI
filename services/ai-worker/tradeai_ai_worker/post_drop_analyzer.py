"""Строго каузальный анализатор пост-обвальной динамики рынка (без lookahead)."""
from __future__ import annotations

import math
from typing import Literal

import numpy as np
import pandas as pd

from tradeai_ai_worker.ta_engine import _compute_atr_and_adx

PostDropStage = Literal[
    "normal",
    "crash_selloff",
    "drop_resistance",
    "weak_relief_bounce",
    "failed_bounce_risk",
    "base_higher_low",
    "confirmed_recovery",
]


def _init_post_drop_columns(out: pd.DataFrame) -> pd.DataFrame:
    out["pd_ema_9"] = np.nan
    out["pd_ema_20"] = np.nan
    out["pd_ema_50"] = np.nan
    out["pd_vwap_20"] = np.nan
    out["pd_atr_pct"] = np.nan
    out["pd_lower_wick_ratio"] = 0.0
    out["pd_upper_wick_ratio"] = 0.0
    out["pd_ret_1"] = np.nan
    out["pd_ret_6"] = np.nan

    out["in_post_drop_context"] = False
    out["post_drop_stage"] = "normal"
    out["pd_drop_low"] = np.nan
    out["pd_drop_peak"] = np.nan
    out["pd_bars_since_low"] = 0
    out["pd_drop_depth_pct"] = 0.0
    out["pd_dist_from_low_pct"] = 0.0
    out["pd_retrace_pct"] = 0.0
    out["pd_max_retrace_since_low"] = 0.0

    out["pd_vol_at_low_ratio"] = 0.0
    out["pd_range_contracting"] = False
    out["pd_absorption_flag"] = False
    out["pd_sr_flip_level"] = np.nan
    out["pd_overhead_resistance"] = np.nan
    out["pd_dist_to_overhead_pct"] = 0.0
    out["pd_upper_rejection"] = False
    out["pd_bounce_vol_ratio"] = 0.0
    out["pd_higher_low_formed"] = False
    out["pd_bounce_high_reclaimed"] = False
    out["pd_bars_above_ema20_vwap"] = 0
    return out


def compute_post_drop_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Рассчитывает пост-обвальные стадии и 8 структурных факторов по закрытым 4h-свечам.

    Для каждого бара `t >= 42` используются исключительно данные `0..t`.
    """
    out = _init_post_drop_columns(df.copy())
    n = len(out)
    if n == 0:
        return out

    open_s = pd.to_numeric(out["open"], errors="coerce").astype(float)
    high = pd.to_numeric(out["high"], errors="coerce").astype(float)
    low = pd.to_numeric(out["low"], errors="coerce").astype(float)
    close = pd.to_numeric(out["close"], errors="coerce").astype(float)
    volume = pd.to_numeric(out["volume"], errors="coerce").astype(float)

    ema_9 = close.ewm(span=9, adjust=False).mean()
    ema_20 = close.ewm(span=20, adjust=False).mean()
    ema_50 = close.ewm(span=50, adjust=False).mean()

    typical_price = (high + low + close) / 3.0
    rolling_pv = (typical_price * volume).rolling(20, min_periods=20).sum()
    rolling_vol = volume.rolling(20, min_periods=20).sum().replace(0.0, np.nan)
    vwap_20 = rolling_pv / rolling_vol

    atr_14, _, _, _ = _compute_atr_and_adx(high, low, close, 14)
    atr_pct = (atr_14 / close.replace(0.0, np.nan)) * 100.0

    rng = (high - low).replace(0.0, np.nan)
    lower_wick_ratio = ((np.minimum(open_s, close) - low) / rng).fillna(0.0).clip(0.0, 1.0)
    upper_wick_ratio = ((high - np.maximum(open_s, close)) / rng).fillna(0.0).clip(0.0, 1.0)
    ret_1 = close.pct_change(1)
    ret_6 = close.pct_change(6)
    bar_range_pct = ((high - low) / close.replace(0.0, np.nan)).fillna(0.0)

    out["pd_ema_9"] = ema_9
    out["pd_ema_20"] = ema_20
    out["pd_ema_50"] = ema_50
    out["pd_vwap_20"] = vwap_20
    out["pd_atr_pct"] = atr_pct
    out["pd_lower_wick_ratio"] = lower_wick_ratio
    out["pd_upper_wick_ratio"] = upper_wick_ratio
    out["pd_ret_1"] = ret_1
    out["pd_ret_6"] = ret_6

    if n <= 42:
        return out

    o_arr = open_s.to_numpy(dtype=float)
    h_arr = high.to_numpy(dtype=float)
    l_arr = low.to_numpy(dtype=float)
    c_arr = close.to_numpy(dtype=float)
    v_arr = volume.to_numpy(dtype=float)
    e9_arr = ema_9.to_numpy(dtype=float)
    e20_arr = ema_20.to_numpy(dtype=float)
    vw_arr = vwap_20.to_numpy(dtype=float)
    lw_arr = lower_wick_ratio.to_numpy(dtype=float)
    uw_arr = upper_wick_ratio.to_numpy(dtype=float)
    r1_arr = ret_1.to_numpy(dtype=float)
    r6_arr = ret_6.to_numpy(dtype=float)
    rp_arr = bar_range_pct.to_numpy(dtype=float)

    above_ev_streak = np.zeros(n, dtype=int)
    streak = 0
    for i in range(n):
        if (
            math.isfinite(c_arr[i])
            and math.isfinite(e20_arr[i])
            and math.isfinite(vw_arr[i])
            and c_arr[i] > e20_arr[i]
            and c_arr[i] > vw_arr[i]
        ):
            streak += 1
        else:
            streak = 0
        above_ev_streak[i] = streak

    in_ctx_arr = np.zeros(n, dtype=bool)
    stages: list[PostDropStage] = ["normal"] * n
    drop_low_arr = np.full(n, np.nan, dtype=float)
    drop_peak_arr = np.full(n, np.nan, dtype=float)
    bars_since_arr = np.zeros(n, dtype=int)
    drop_depth_arr = np.zeros(n, dtype=float)
    dist_low_arr = np.zeros(n, dtype=float)
    retrace_arr = np.zeros(n, dtype=float)
    max_ret_arr = np.zeros(n, dtype=float)

    vol_low_ratio_arr = np.zeros(n, dtype=float)
    rng_contract_arr = np.zeros(n, dtype=bool)
    absorption_arr = np.zeros(n, dtype=bool)
    sr_flip_arr = np.full(n, np.nan, dtype=float)
    overhead_arr = np.full(n, np.nan, dtype=float)
    dist_overhead_arr = np.zeros(n, dtype=float)
    upper_rej_arr = np.zeros(n, dtype=bool)
    bounce_vol_arr = np.zeros(n, dtype=float)
    hl_formed_arr = np.zeros(n, dtype=bool)
    bh_reclaimed_arr = np.zeros(n, dtype=bool)

    for t in range(42, n):
        c_px = c_arr[t]
        o_px = o_arr[t]
        h_px = h_arr[t]
        if not (math.isfinite(c_px) and c_px > 0.0 and math.isfinite(o_px) and math.isfinite(h_px)):
            continue

        # 1. Окно актуального обвала строго в [max(0, t-23) .. t]
        w_start = max(0, t - 23)
        win_low = l_arr[w_start : t + 1]
        if not np.isfinite(win_low).any():
            continue
        # При равенстве минимумов выбираем самый поздний индекс
        safe_win_low = np.where(np.isfinite(win_low), win_low, np.inf)
        rev_offset = int(np.argmin(safe_win_low[::-1]))
        low_idx = t - rev_offset
        drop_low = float(l_arr[low_idx])
        if not (math.isfinite(drop_low) and drop_low > 0.0):
            continue

        bars_since_low = int(t - low_idx)
        peak_start = max(0, low_idx - 36)
        peak_slice = h_arr[peak_start : low_idx + 1]
        if not np.isfinite(peak_slice).any():
            continue
        drop_peak = float(np.nanmax(peak_slice))
        drop_depth_pct = (drop_low / drop_peak - 1.0) * 100.0 if drop_peak > 0.0 else 0.0
        drop_range = max(1e-12, drop_peak - drop_low)

        dist_from_low_pct = (c_px / drop_low - 1.0) * 100.0
        retrace_pct = ((c_px - drop_low) / drop_range) * 100.0
        since_high_slice = h_arr[low_idx : t + 1]
        max_high_since_low = float(np.nanmax(since_high_slice)) if np.isfinite(since_high_slice).any() else h_px
        max_retrace_since_low = ((max_high_since_low - drop_low) / drop_range) * 100.0

        r6_slice = r6_arr[max(0, t - 17) : t + 1]
        min_ret6 = float(np.nanmin(r6_slice)) if np.isfinite(r6_slice).any() else 0.0
        in_ctx = bool(((drop_depth_pct <= -8.0) or (min_ret6 <= -0.06)) and (retrace_pct < 85.0))

        # 2. Сопротивление падению / поглощение у дна
        v_low_slice = v_arr[max(0, low_idx - 1) : min(t, low_idx + 1) + 1]
        v_pre_slice = v_arr[max(0, low_idx - 20) : low_idx]
        if len(v_pre_slice) == 0 or not np.isfinite(v_pre_slice).any():
            v_pre_slice = v_arr[max(0, low_idx - 20) : low_idx + 1]
        vol_low_mean = float(np.nanmean(v_low_slice)) if np.isfinite(v_low_slice).any() else 0.0
        vol_pre_mean = float(np.nanmean(v_pre_slice)) if np.isfinite(v_pre_slice).any() else 0.0
        vol_at_low_ratio = (vol_low_mean / vol_pre_mean) if vol_pre_mean > 0.0 else 0.0

        recent_rng = float(np.nanmean(rp_arr[max(0, t - 2) : t + 1]))
        low_win_rng = float(np.nanmean(rp_arr[max(0, low_idx - 5) : low_idx + 1]))
        range_contracting = bool(low_win_rng > 0.0 and recent_rng < 0.78 * low_win_rng)

        lw_now = float(lw_arr[t])
        lw_max3 = float(np.nanmax(lw_arr[max(0, t - 2) : t + 1]))
        absorption_flag = bool(
            (lw_now >= 0.40)
            or (lw_max3 >= 0.45 and c_px >= drop_low * 1.003)
            or (vol_at_low_ratio >= 1.5 and c_px >= o_px)
        )

        # 3. Ближайший потолок сопротивления сверху (SR-flip / EMA20 / VWAP20 / Fib 38.2%)
        sr_flip_level = np.nan
        sr_end = low_idx - 4
        sr_start = max(0, low_idx - 24)
        if sr_end >= sr_start:
            sr_slice = l_arr[sr_start : sr_end + 1]
            if np.isfinite(sr_slice).any():
                sr_cand = float(np.nanmin(sr_slice))
                if sr_cand > c_px:
                    sr_flip_level = sr_cand

        fib_382 = drop_low + 0.382 * drop_range
        fib_500 = drop_low + 0.500 * drop_range
        overhead_candidates = [
            float(cand)
            for cand in (e20_arr[t], vw_arr[t], fib_382, sr_flip_level)
            if math.isfinite(cand) and cand > c_px
        ]
        if overhead_candidates:
            overhead_res = min(overhead_candidates)
        elif fib_500 > c_px:
            overhead_res = fib_500
        else:
            overhead_res = drop_peak
        dist_to_overhead_pct = ((overhead_res / c_px) - 1.0) * 100.0
        upper_rejection = bool(
            (h_px >= overhead_res * 0.992)
            and (c_px < o_px)
            and (float(uw_arr[t]) >= 0.32)
        )

        # 4. Объём покупок на отскоке против объёма продаж на обвале
        if bars_since_low >= 1:
            bounce_mask = c_arr[low_idx + 1 : t + 1] > o_arr[low_idx + 1 : t + 1]
            bounce_vols = v_arr[low_idx + 1 : t + 1][bounce_mask]
            if len(bounce_vols) > 0 and np.isfinite(bounce_vols).any():
                sell_slice_c = c_arr[max(0, low_idx - 6) : low_idx + 1]
                sell_slice_o = o_arr[max(0, low_idx - 6) : low_idx + 1]
                sell_slice_v = v_arr[max(0, low_idx - 6) : low_idx + 1]
                sell_mask = sell_slice_c < sell_slice_o
                sell_vols = sell_slice_v[sell_mask]
                if len(sell_vols) == 0 or not np.isfinite(sell_vols).any():
                    sell_vols = sell_slice_v
                sell_mean = float(np.nanmean(sell_vols)) if len(sell_vols) > 0 and np.isfinite(sell_vols).any() else 0.0
                bounce_vol_ratio = (float(np.nanmean(bounce_vols)) / sell_mean) if sell_mean > 0.0 else 0.0
            else:
                bounce_vol_ratio = 0.0
        else:
            bounce_vol_ratio = 0.0

        # 5. Структура базы (более высокий минимум после первого отскока)
        higher_low_formed = False
        bounce_high_reclaimed = False
        if bars_since_low >= 4:
            bp_slice = h_arr[low_idx + 1 : t - 1]
            if len(bp_slice) > 0 and np.isfinite(bp_slice).any():
                rel_bp = int(np.nanargmax(bp_slice))
                bounce_peak_idx = low_idx + 1 + rel_bp
                bounce_peak = float(h_arr[bounce_peak_idx])
                if bounce_peak >= drop_low * 1.02:
                    rt_slice = l_arr[bounce_peak_idx + 1 : t + 1]
                    if len(rt_slice) > 0 and np.isfinite(rt_slice).any():
                        retest_low = float(np.nanmin(rt_slice))
                        higher_low_formed = bool(
                            (retest_low > drop_low * 1.005)
                            and (retest_low < bounce_peak * 0.992)
                            and (c_px >= retest_low * 1.008)
                        )
                        bounce_high_reclaimed = bool(higher_low_formed and (c_px > bounce_peak))

        # 6. Классификация стадии строго по приоритету (если активен контекст обвала)
        stage: PostDropStage = "normal"
        if in_ctx:
            r1_val = float(r1_arr[t]) if math.isfinite(r1_arr[t]) else 0.0
            e9_val = float(e9_arr[t]) if math.isfinite(e9_arr[t]) else np.nan
            e20_val = float(e20_arr[t]) if math.isfinite(e20_arr[t]) else np.nan
            bars_ev = int(above_ev_streak[t])

            if (
                bars_since_low >= 3
                and retrace_pct >= 35.0
                and bars_ev >= 2
                and (
                    higher_low_formed
                    or bounce_high_reclaimed
                    or (retrace_pct >= 50.0 and bounce_vol_ratio >= 0.85)
                )
            ):
                stage = "confirmed_recovery"
            elif (
                (bars_since_low == 0 and c_px < o_px and lw_now < 0.40)
                or (dist_from_low_pct <= 1.2 and r1_val <= -0.025 and lw_now < 0.35)
            ):
                stage = "crash_selloff"
            elif (
                bars_since_low >= 2
                and max_retrace_since_low >= 15.0
                and ((math.isfinite(e20_val) and c_px < e20_val) or upper_rejection)
                and c_px < o_px
                and (r1_val <= -0.01 or upper_rejection)
                and (
                    (math.isfinite(e9_val) and c_px < e9_val)
                    or ((max_retrace_since_low - retrace_pct) >= 0.35 * max_retrace_since_low)
                )
            ):
                stage = "failed_bounce_risk"
            elif higher_low_formed and c_px >= drop_low * 1.015:
                stage = "base_higher_low"
            elif bars_since_low >= 1 and dist_from_low_pct >= 2.0 and retrace_pct >= 12.0:
                stage = "weak_relief_bounce"
            else:
                stage = "drop_resistance"

        in_ctx_arr[t] = in_ctx
        stages[t] = stage
        drop_low_arr[t] = drop_low
        drop_peak_arr[t] = drop_peak
        bars_since_arr[t] = bars_since_low
        drop_depth_arr[t] = drop_depth_pct
        dist_low_arr[t] = dist_from_low_pct
        retrace_arr[t] = retrace_pct
        max_ret_arr[t] = max_retrace_since_low
        vol_low_ratio_arr[t] = vol_at_low_ratio
        rng_contract_arr[t] = range_contracting
        absorption_arr[t] = absorption_flag
        sr_flip_arr[t] = sr_flip_level
        overhead_arr[t] = overhead_res
        dist_overhead_arr[t] = dist_to_overhead_pct
        upper_rej_arr[t] = upper_rejection
        bounce_vol_arr[t] = bounce_vol_ratio
        hl_formed_arr[t] = higher_low_formed
        bh_reclaimed_arr[t] = bounce_high_reclaimed

    out["in_post_drop_context"] = in_ctx_arr
    out["post_drop_stage"] = stages
    out["pd_drop_low"] = drop_low_arr
    out["pd_drop_peak"] = drop_peak_arr
    out["pd_bars_since_low"] = bars_since_arr
    out["pd_drop_depth_pct"] = drop_depth_arr
    out["pd_dist_from_low_pct"] = dist_low_arr
    out["pd_retrace_pct"] = retrace_arr
    out["pd_max_retrace_since_low"] = max_ret_arr
    out["pd_vol_at_low_ratio"] = vol_low_ratio_arr
    out["pd_range_contracting"] = rng_contract_arr
    out["pd_absorption_flag"] = absorption_arr
    out["pd_sr_flip_level"] = sr_flip_arr
    out["pd_overhead_resistance"] = overhead_arr
    out["pd_dist_to_overhead_pct"] = dist_overhead_arr
    out["pd_upper_rejection"] = upper_rej_arr
    out["pd_bounce_vol_ratio"] = bounce_vol_arr
    out["pd_higher_low_formed"] = hl_formed_arr
    out["pd_bounce_high_reclaimed"] = bh_reclaimed_arr
    out["pd_bars_above_ema20_vwap"] = above_ev_streak
    return out


def add_cross_market_post_drop_context(dfs: dict[str, pd.DataFrame]) -> None:
    """Синхронно по дате закрытия 4h-свечи добавляет рыночную ширину и фазу BTC."""
    if not dfs:
        return

    above_ema20_frames = []
    selloff_frames = []
    for pair, df in dfs.items():
        idx_df = df.set_index("date")
        c_s = pd.to_numeric(idx_df["close"], errors="coerce")
        e20_s = pd.to_numeric(idx_df["pd_ema_20"], errors="coerce")
        above = (c_s > e20_s).fillna(False).astype(float).rename(pair)
        selloff = (idx_df["post_drop_stage"].astype(str) == "crash_selloff").astype(float).rename(pair)
        above_ema20_frames.append(above)
        selloff_frames.append(selloff)

    mat_above = pd.concat(above_ema20_frames, axis=1)
    mat_sell = pd.concat(selloff_frames, axis=1)
    above_pct_s = (mat_above.mean(axis=1) * 100.0).fillna(0.0)
    selloff_pct_s = (mat_sell.mean(axis=1) * 100.0).fillna(0.0)

    if "BTC/USDT" in dfs:
        btc_idx = dfs["BTC/USDT"].set_index("date")
        btc_stage_s = btc_idx["post_drop_stage"].astype(str)
        btc_above_s = (
            pd.to_numeric(btc_idx["close"], errors="coerce")
            > pd.to_numeric(btc_idx["pd_ema_20"], errors="coerce")
        ).fillna(False).astype(bool)
    else:
        btc_stage_s = pd.Series("unknown", index=above_pct_s.index)
        btc_above_s = pd.Series(False, index=above_pct_s.index)

    for df in dfs.values():
        d_col = df["date"]
        df["btc_post_drop_stage"] = d_col.map(btc_stage_s).fillna("unknown").astype(str)
        df["btc_above_ema20"] = d_col.map(btc_above_s).fillna(False).astype(bool)
        df["mkt_above_ema20_pct"] = d_col.map(above_pct_s).fillna(0.0).astype(float)
        df["mkt_crash_selloff_pct"] = d_col.map(selloff_pct_s).fillna(0.0).astype(float)
