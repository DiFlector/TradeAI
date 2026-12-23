#!/usr/bin/env python3
"""Сохраняет результаты экспериментов /goal v3 (06.12.2026 МСК) в app.experiments."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, text

from tradeai_ai_worker.experiments import record_experiment


def _load_results_json() -> dict[str, Any]:
    candidates = [
        Path("/srv/tradeAI/docs/goal_v3_results_2026-12-06.json"),
        Path(__file__).resolve().parent.parent / "docs" / "goal_v3_results_2026-12-06.json",
    ]
    for path in candidates:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError("Не найден файл docs/goal_v3_results_2026-12-06.json")


def main() -> None:
    db_url = os.environ["DATABASE_URL"]
    engine = create_engine(db_url, pool_pre_ping=True)
    res = _load_results_json()

    with engine.connect() as conn:
        before_cnt = int(conn.execute(text("SELECT COUNT(*) FROM app.experiments")).scalar_one())

    sim_100 = res["turnover_and_100usdt"]["sim_100usdt_0_vs_2m_vs_5m"]
    stakes = res["turnover_and_100usdt"]["stake_comparison_100usdt"]
    shock = res["post_shock_variants"]
    liq = res["liquidity_policies"]
    pat = res["pattern_screening"]
    nn = res["pattern_nn_walkforward"]
    conf = res["confluence_and_ai_modes"]

    experiments: list[dict[str, Any]] = [
        {
            "run_id": "goal3-20261206-liq-5m-vs-2m-native",
            "name": "Ликвидность 0 vs 2M vs 5M (нативный Freqtrade + 100 USDT)",
            "stage": "walk_forward",
            "hypothesis": (
                "Снижение порога суточного оборота с 5M до 2M USDT увеличит число сделок по "
                "второму эшелону whitelist без ухудшения OOS-доходности и просадки."
            ),
            "strategy_name": "DualRegimeLiquidity2MResearchStrategy",
            "model_name": None,
            "pair": "BASKET_20_BYBIT",
            "timeframe": "4h",
            "status": "passed_research",
            "config_snapshot": {
                "market": "bybit_spot_dry_run",
                "pairs_count": 20,
                "fee_base_per_side": 0.001,
                "fee_stress_per_side": 0.0025,
                "native_wallet_usdt": 1000.0,
                "sim_100_wallet_usdt": 100.0,
                "sim_100_stake_usdt": 8.0,
            },
            "metrics": {
                "native_1000_stress_0": {"dev_ret_pct": 23.52, "oos2026_ret_pct": 11.16, "full_ret_pct": 33.30, "full_dd_pct": 9.83, "full_pf": 1.22, "full_sharpe": 1.42},
                "native_1000_stress_2M": {"dev_ret_pct": 23.62, "oos2026_ret_pct": 11.94, "full_ret_pct": 34.43, "full_dd_pct": 9.85, "full_pf": 1.23, "full_sharpe": 1.46},
                "native_1000_stress_5M": {"dev_ret_pct": 25.75, "oos2026_ret_pct": 11.93, "full_ret_pct": 36.65, "full_dd_pct": 9.49, "full_pf": 1.26, "full_sharpe": 1.52},
                "native_1000_base_2M": {"dev_ret_pct": 33.30, "oos2026_ret_pct": 14.21, "full_ret_pct": 46.37, "full_dd_pct": 9.08, "full_pf": 1.32, "full_sharpe": 1.96},
                "native_1000_base_5M": {"dev_ret_pct": 34.19, "oos2026_ret_pct": 13.38, "full_ret_pct": 46.54, "full_dd_pct": 8.71, "full_pf": 1.34, "full_sharpe": 1.94},
                "sim_100usdt_stress": {
                    "no_liq_filter": sim_100["no_liq_filter"]["stress"],
                    "liq_2M": sim_100["liq_2M"]["stress"],
                    "liq_5M": sim_100["liq_5M"]["stress"],
                },
                "recursive_analysis_lookahead": 0,
                "causality_20pair_2m_diffs": 0,
            },
            "limitations": (
                "5M выигрывает по полному PF и MaxDD на 1000 и 100 USDT; 2M открывает на ~20% "
                "больше сделок в 2026 OOS и рекомендован для сканера/Confluence при спреде <= 0.12%."
            ),
        },
        {
            "run_id": "goal3-20261206-liq-policies-l0-l10",
            "name": "Сравнение 11 политик ликвидности L0..L10 (stress 0.25%)",
            "stage": "walk_forward",
            "hypothesis": (
                "Адаптивные/ярусные политики ликвидности (L7..L10) или умеренные пороги 1M..3M "
                "могут превзойти жёсткий порог 5M (L5) с поправкой на риск и просадку."
            ),
            "strategy_name": "DualRegimeLiquidityVariants",
            "model_name": None,
            "pair": "BASKET_20_BYBIT",
            "timeframe": "4h",
            "status": "completed",
            "config_snapshot": {
                "market": "bybit_spot_research",
                "fee_stress_per_side": 0.0025,
                "variants_tested": list(liq.keys()),
            },
            "metrics": {
                k: {
                    "dev": v["stress"]["dev"],
                    "oos_2026": v["stress"]["oos_2026"],
                    "crash_6d": v["stress"]["crash_6d"],
                }
                for k, v in liq.items()
            },
            "limitations": (
                "L5_5M показал лучший баланс OOS (+8.19%, PF 1.79, DD 2.65%), тогда как "
                "ярусные L7 (sweep>=2M, donch>=5M: OOS +8.10%, PF 1.65) и L8 оптимальны как компромисс с активностью."
            ),
        },
        {
            "run_id": "goal3-20261206-100usdt-1usdt-bybit-block",
            "name": "Проверка ставки 1 USDT и 5 USDT на Bybit Spot (minOrderAmt=5 USDT)",
            "stage": "backtest_and_execution_check",
            "hypothesis": (
                "Использование ставки 1 USDT (или ровно 5 USDT) при капитале 100 USDT позволит "
                "дробить портфель на множество микросделок при соблюдении правил Bybit Spot."
            ),
            "strategy_name": "DualRegimeBasketStrategy",
            "model_name": None,
            "pair": "BASKET_20_BYBIT",
            "timeframe": "4h",
            "status": "rejected",
            "config_snapshot": {
                "wallet_usdt": 100.0,
                "bybit_min_notional_usdt": 5.0,
                "fee_stress_per_side": 0.0025,
            },
            "metrics": {
                "S1_hypothetical_1usdt_no_bybit_rules": stakes["S1_hypothetical_1usdt_no_bybit_rules"],
                "S2_bybit_1usdt_enforced": stakes["S2_bybit_1usdt_enforced"],
                "S3_bybit_5usdt_stuck_sl": stakes["S3_bybit_5usdt_stuck_sl"],
                "S4_bybit_5usdt_stop_guard": stakes["S4_bybit_5usdt_stop_guard"],
            },
            "limitations": (
                "Отклонено биржевым ограничением: Bybit Spot имеет minOrderAmt=5 USDT на всех 20 парах. "
                "При ставке 1 USDT (S2) заблокировано 2 107 входов (0 сделок); при 5 USDT округление qty "
                "вниз опускает ордер ниже 5 USDT, а без запаса рыночный стоп (<5 USDT) также неисполним "
                "(sl_order_below_5usdt_count=1 266 в нереалистичном S1)."
            ),
        },
        {
            "run_id": "goal3-20261206-100usdt-stake-8usdt",
            "name": "Капитал 100 USDT: ставка 8 USDT фикс vs 8% долевая vs 12 USDT",
            "stage": "backtest_and_execution_check",
            "hypothesis": (
                "Фиксированная ставка 8 USDT (12 слотов) обеспечивает исполнимость ордеров и стопов >= 5 USDT "
                "на Bybit Spot с умеренным риском на депозите 100 USDT."
            ),
            "strategy_name": "DualRegimeBasketStrategy",
            "model_name": None,
            "pair": "BASKET_20_BYBIT",
            "timeframe": "4h",
            "status": "passed_research",
            "config_snapshot": {
                "wallet_usdt": 100.0,
                "bybit_min_notional_usdt": 5.0,
                "fee_stress_per_side": 0.0025,
                "require_executable_stop": True,
            },
            "metrics": {
                "S5_realistic_8usdt_fixed": stakes["S5_realistic_8usdt_fixed"],
                "S6_realistic_8pct_prop": stakes["S6_realistic_8pct_prop"],
                "S7_realistic_12usdt_fixed": stakes["S7_realistic_12usdt_fixed"],
            },
            "limitations": (
                "При ставке 8 USDT ни один вход и ни один стоп-лосс не упёрлись в 5 USDT "
                "(blocked_min_notional=0, sl_order_below_5usdt_count=0); при 8% пропорционально "
                "MaxDD вырос до 15.22% против 11.84% при 8 USDT фикс."
            ),
        },
        {
            "run_id": "goal3-20261206-post-shock-s4-breadth-step",
            "name": "Мягкий пост-шок: S4 breadth+1 (24ч) и S2 trend cooldown vs жёсткий S1",
            "stage": "walk_forward",
            "hypothesis": (
                "Замена 24ч полного запрета входов после шока (S1) на паузу только для тренд-пробоев "
                "и повышение требования sweep_breadth + 1 для контртренда (S4) сохранит защиту от падений без потери OOS-прибыли."
            ),
            "strategy_name": "DualRegimeBasketStrategy",
            "model_name": None,
            "pair": "BASKET_20_BYBIT",
            "timeframe": "4h",
            "status": "passed_research",
            "config_snapshot": {
                "fee_stress_per_side": 0.0025,
                "shock_window_hours": 24,
            },
            "metrics": {
                k: {
                    "dev": shock[k]["stress"]["dev"],
                    "oos_2026": shock[k]["stress"]["oos_2026"],
                    "crash_6d": shock[k]["stress"]["crash_6d"],
                }
                for k in ("S0_baseline", "S1_hard_cooldown_24h", "S2_trend_only_cooldown_24h", "S3_sweep_haircut_50pct_24h", "S4_breadth_step_up_24h", "S5_severe_crash_haircut")
            },
            "limitations": (
                "S4_breadth_step_up_24h (Dev +26.24%, DD 9.98%, PF 1.18; OOS +7.24%, PF 1.56) превосходит "
                "жёсткий S1_hard_cooldown_24h (OOS -0.26%) и интегрирован в рукав s2_liq5m_softshock."
            ),
        },
        {
            "run_id": "goal3-20261206-post-shock-s6-support-hold2",
            "name": "Пост-шок контртренд S6_support_hold2_50pct (покупка удержания поддержки)",
            "stage": "walk_forward",
            "hypothesis": (
                "Вход после падения на подтверждённом удержании локальной поддержки (2 закрытых свечи без нового минимума) "
                "принесёт положительное матожидание."
            ),
            "strategy_name": "SupportHoldCountertrend",
            "model_name": None,
            "pair": "BASKET_20_BYBIT",
            "timeframe": "4h",
            "status": "rejected",
            "config_snapshot": {"fee_stress_per_side": 0.0025, "hold_bars": 2},
            "metrics": {
                "dev": shock["S6_support_hold2_50pct"]["stress"]["dev"],
                "oos_2026": shock["S6_support_hold2_50pct"]["stress"]["oos_2026"],
                "crash_6d": shock["S6_support_hold2_50pct"]["stress"]["crash_6d"],
            },
            "limitations": (
                "Отрицательный сравнительный результат: OOS +1.21% (395 сделок, PF 1.04, DD 6.93%) "
                "значительно уступает S4 (+7.24%, PF 1.56) и базовой sweep-логике."
            ),
        },
        {
            "run_id": "goal3-20261206-confluence-ai-modes",
            "name": "Аудит ai_signal_mode='signal' и модели накопительного скоринга Confluence",
            "stage": "walk_forward",
            "hypothesis": (
                "Переход от исключительного ai_signal_mode='signal' к накопительному режиму Confluence "
                "(техн. балл + AI ai_score_delta +1/0/-1) устранит простой при сохранении риск-дисциплины."
            ),
            "strategy_name": "ConfluenceScoringResearch",
            "model_name": "gemini_ai_score_delta_and_qwen_veto",
            "pair": "BASKET_20_BYBIT",
            "timeframe": "4h",
            "status": "passed_research",
            "config_snapshot": {
                "fee_stress_per_side": 0.0025,
                "scanner_min_score": 52.0,
                "archive_window": "2026-12-01..2026-12-06 MSK",
            },
            "metrics": {
                "variants": conf["variants"],
                "six_day_real_archive_replay": conf["six_day_real_archive_replay"],
            },
            "limitations": (
                "Исторический AI-архив покрывает только 6 дней; долгосрочная оценка Confluence выполнена на технических "
                "компонентах T3/T4/T5, а вклад Gemini/Qwen-дельты предстоит проверить в live dry-run наблюдении."
            ),
        },
        {
            "run_id": "goal3-20261206-patterns-talib-screening",
            "name": "Скрининг 61 TA-Lib, 12 кастомных и 11 структурных сигналов (FDR q<=0.10)",
            "stage": "feature_screening",
            "hypothesis": (
                "Классические свечные и структурные паттерны могут дать статистически значимое "
                "преимущество на 4h Bybit Spot с учётом множественного тестирования Benjamini-Hochberg FDR."
            ),
            "strategy_name": "PatternScreening4H",
            "model_name": "TA-Lib_and_CustomPatterns",
            "pair": "BASKET_20_BYBIT",
            "timeframe": "4h",
            "status": "completed",
            "config_snapshot": {
                "talib_total": pat["talib_total_patterns"],
                "tested_ge30_trades": pat["candidates_tested_ge30_trades"],
                "fee_stress_per_side": 0.0025,
                "fdr_threshold": 0.10,
            },
            "metrics": {
                "passed_dev_fdr10_count": pat["passed_dev_fdr10_count"],
                "confirmed_dev_fdr10_and_oos_count": pat["confirmed_dev_fdr10_and_oos_count"],
                "structural_signals": pat["structural_signals"],
                "top_3_custom": pat["custom_candles"][:3],
                "top_3_talib": pat["top_talib_bullish"][:3],
                "top_5_bearish_warnings": pat["top_bearish_warning_patterns_24h"][:5],
            },
            "limitations": (
                "Ни один из 43 протестированных одиночных паттернов TA-Lib и 12 кастомных свечей не прошёл FDR q<=0.10. "
                "Отобраны лишь 2 структурных паттерна: R2_rsi_flush_reclaim (Dev q=0.0000 PF 4.10; OOS PF 1.39) "
                "и R1_sweep_basket_bear (Dev q=0.0011 PF 2.39; OOS PF 1.86)."
            ),
        },
        {
            "run_id": "goal3-20261206-pattern-nn-mlp-lgbm",
            "name": "Walk-forward нейросеть PatternMLP(64,32) и LightGBM на 47 свечных признаках",
            "stage": "walk_forward",
            "hypothesis": (
                "Небольшая полносвязная нейросеть PatternMLP (или градиентный бустинг LightGBM) на 47 каузальных "
                "признаках свечей/паттернов предскажет прибыльные входы 4h лучше базовой стратегии."
            ),
            "strategy_name": "PatternNNWalkForward",
            "model_name": "PatternMLP_64_32_and_LightGBM",
            "pair": "BASKET_20_BYBIT",
            "timeframe": "4h",
            "status": "rejected",
            "config_snapshot": {
                "feature_count": nn["feature_count"],
                "total_labeled_bars": nn["total_labeled_bars"],
                "purge_embargo_hours": nn["purge_embargo_hours"],
                "fee_stress_per_side": 0.0025,
            },
            "metrics": {
                "PatternMLP": nn["models"]["PatternMLP"],
                "LightGBM": nn["models"]["LightGBM"],
            },
            "limitations": (
                "Строгий отрицательный результат при leakage=0 и purge+embargo 120ч: OOS 2026 ROC AUC составил "
                "0.4906 (PatternMLP) и 0.5044 (LightGBM) — уровень случайного угадывания; standalone-торговля "
                "приводит к убытку -36.54%..-71.01% (PatternMLP) и -37.06%..-52.90% (LightGBM). Модели исключены из капитала."
            ),
        },
        {
            "run_id": "goal3-20261206-multisleeve-4x25-100usdt",
            "name": "Нативный бэктест MultiSleeveDryRunStrategy (4x25 USDT, wallet=100, stake=8)",
            "stage": "backtest",
            "hypothesis": (
                "Единая стратегия с 4 изолированными виртуальными бюджетами (s1_dual_base, s2_liq5m_softshock, "
                "s3_confluence, s4_flush_reversal) позволяет безопасно сравнивать подходы в dry-run при 100 USDT."
            ),
            "strategy_name": "MultiSleeveDryRunStrategy",
            "model_name": "confluence_qwen_v4",
            "pair": "BASKET_20_BYBIT",
            "timeframe": "4h",
            "status": "passed_research",
            "config_snapshot": {
                "config_file": "configs/research/dual_regime_100usdt_stress_2026.config.json",
                "dry_run_wallet": 100.0,
                "stake_amount": 8.0,
                "max_open_trades": 12,
                "sleeves": 4,
                "fee_stress_per_side": 0.0025,
            },
            "metrics": {
                "full_2023_2026": {
                    "trades": 754,
                    "ret_pct": 36.32,
                    "abs_profit_usdt": 36.315,
                    "pf": 1.15,
                    "sharpe": 0.61,
                    "max_dd_closed_pct": 13.21,
                    "max_dd_wallet_pct": 14.45,
                    "win_rate_pct": 37.8,
                    "rejected_entry_signals": 0,
                    "enter_tags_usdt": {
                        "s1_donchian_4h": 34.124,
                        "s1_sweep_4h": 10.833,
                        "s3_conf_4h": 1.999,
                        "s2_sweep_4h": -0.141,
                        "s3_donchian_4h": -0.587,
                        "s4_flush_4h": -1.090,
                        "s4_bull_4h": -4.127,
                        "s2_donchian_4h": -4.696,
                    },
                },
                "oos_2026": {
                    "trades": 172,
                    "ret_pct": 9.80,
                    "abs_profit_usdt": 9.798,
                    "pf": 1.34,
                    "sharpe": 1.11,
                    "max_dd_closed_pct": 5.61,
                    "max_dd_wallet_pct": 6.30,
                    "win_rate_pct": 41.9,
                    "enter_tags_usdt": {
                        "s1_sweep_4h": 4.612,
                        "s1_donchian_4h": 3.319,
                        "s2_donchian_4h": 2.852,
                        "s2_sweep_4h": 2.584,
                        "s3_conf_4h": 1.351,
                        "s4_bull_4h": -0.803,
                        "s4_flush_4h": -4.118,
                    },
                },
                "recursive_analysis": "No lookahead bias on indicators found",
            },
            "limitations": (
                "В совместном бэктесте рукава делят общие слоты 20 пар (в OOS 2026 s1=+7.93 USDT, s2=+5.44 USDT, "
                "s3=+1.35 USDT, тогда как s4=-4.92 USDT), поэтому в dry-run каждый рукав жёстко ограничен "
                "собственным бюджетом 25% (3 слота) и ведётся раздельный учёт в /api/v1/portfolio/sleeves."
            ),
        },
        {
            "run_id": "goal3-20261206-multisleeve-v3-best-100usdt",
            "name": "Нативный бэктест MultiSleeveDryRunStrategy v3 (лучшие правила S4 + 5M/L7/Confluence/10M)",
            "stage": "backtest",
            "hypothesis": (
                "Замена убыточного рукава s4_flush_reversal на s4_top10m_softshock (>=10M+S4) и применение S4 + ликвидности "
                "во всех 4 рукавах (5M, L7 2M/5M, Confluence, 10M) повысят риск-скорректированное качество в OOS."
            ),
            "strategy_name": "MultiSleeveDryRunStrategy_v3",
            "model_name": "confluence_qwen_v4",
            "pair": "BASKET_20_BYBIT",
            "timeframe": "4h",
            "status": "passed_research",
            "config_snapshot": {
                "config_file": "configs/research/dual_regime_100usdt_stress_2026.config.json",
                "dry_run_wallet": 100.0,
                "stake_amount": 8.0,
                "max_open_trades": 12,
                "sleeves": [
                    "s1_liq5m_softshock",
                    "s2_tiered_2m5m_softshock",
                    "s3_confluence_softshock",
                    "s4_top10m_softshock",
                ],
                "fee_stress_per_side": 0.0025,
            },
            "metrics": {
                "full_2023_2026": {
                    "trades": 795,
                    "ret_pct": 35.36,
                    "abs_profit_usdt": 35.355,
                    "avg_profit_pct": 0.44,
                    "pf": 1.15,
                    "sharpe_closed": 0.68,
                    "sortino_closed": 2.04,
                    "sqn": 1.59,
                    "mean_p_value": 0.112,
                    "max_dd_closed_pct": 16.08,
                    "max_dd_wallet_pct": 19.13,
                    "win_rate_pct": 38.1,
                    "enter_tags_usdt": {
                        "s1_donchian_4h": 17.515,
                        "s1_sweep_4h": 12.927,
                        "s4_donchian_4h": 9.909,
                        "s4_sweep_4h": 5.225,
                        "s2_sweep_4h": 1.352,
                        "s3_conf_4h": -2.047,
                        "s3_donchian_4h": -3.034,
                        "s2_donchian_4h": -6.491,
                    },
                },
                "oos_2026": {
                    "trades": 132,
                    "ret_pct": 17.32,
                    "abs_profit_usdt": 17.325,
                    "avg_profit_pct": 1.57,
                    "pf": 1.84,
                    "sharpe_closed": 1.76,
                    "sortino_closed": 6.67,
                    "sqn": 2.65,
                    "mean_p_value": 0.009007,
                    "max_dd_closed_pct": 3.20,
                    "max_dd_wallet_pct": 5.45,
                    "win_rate_pct": 45.5,
                    "enter_tags_usdt": {
                        "s2_sweep_4h": 4.867,
                        "s4_sweep_4h": 4.473,
                        "s2_donchian_4h": 2.718,
                        "s1_sweep_4h": 2.423,
                        "s1_donchian_4h": 2.310,
                        "s4_donchian_4h": 0.807,
                        "s3_conf_4h": 0.324,
                        "s3_donchian_4h": -0.596,
                    },
                },
                "recursive_analysis": "No lookahead bias on indicators found",
            },
            "limitations": (
                "OOS 2026 вырос с +9.80% (PF 1.34) до +17.32% (PF 1.84, p=0.0090, DD 3.20%), однако на полном "
                "3.5-летнем окне прибыль чуть ниже v2 (+35.36% vs +36.32%) при более высокой просадке в 2024 "
                "(16.08% closed / 19.13% wallet vs 13.21% / 14.45%) из-за корреляции рукавов в коррекции 2024; "
                "в живом dry-run дополнительно страхует risk_guard (max_drawdown_pct=10%)."
            ),
        },
    ]

    ids: list[tuple[str, int, str]] = []
    for item in experiments:
        exp_id = record_experiment(engine, **item)
        ids.append((item["run_id"], exp_id, item["status"]))

    with engine.connect() as conn:
        after_cnt = int(conn.execute(text("SELECT COUNT(*) FROM app.experiments")).scalar_one())

    print(f"app.experiments rows: before={before_cnt}, after={after_cnt}, upserted={len(ids)}")
    for rid, eid, st in ids:
        print(f"  id={eid} status={st} run_id={rid}")


if __name__ == "__main__":
    main()
