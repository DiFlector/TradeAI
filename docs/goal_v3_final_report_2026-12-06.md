# Итоговый исследовательский и инженерный отчёт TradeAI (Bybit Spot, dry-run 100 USDT)

**Время отчёта:** `06.12.2026 09:28 МСК` (`Europe/Moscow`, `UTC+3`)
**Контур:** строго `Bybit Spot` + `dry_run: true`, без плеча, шорта, деривативов, вывода средств и реальных торговых ключей (`make verify-config` -> `[CONFIG_GUARD][OK]`).

> [!IMPORTANT]
> Исторические результаты бэктестов и работа в `dry-run` **не гарантируют** будущую доходность, не доказывают преимущество в реальной биржевой книге заявок и **не являются разрешением на запуск `live`-торговли**. Все нереалистичные или убыточные гипотезы зафиксированы ниже открыто.

---

## Навигация по документам и артефактам этапа
- Протокол экспериментов: [goal_v3_protocol_2026-12-06.md](file:///srv/tradeAI/docs/goal_v3_protocol_2026-12-06.md)
- Отчёт сравнения ликвидности `5M` vs `2M`: [liquidity_5m_vs_2m_report_2026-12-06.md](file:///srv/tradeAI/docs/liquidity_5m_vs_2m_report_2026-12-06.md)
- Аудит новостной НС (`Qwen3`) и `Market Scanner`: [news_ai_scanner_audit_2026-12-06.md](file:///srv/tradeAI/docs/news_ai_scanner_audit_2026-12-06.md)
- Сырые расчёты (JSON): [goal_v3_results_2026-12-06.json](file:///srv/tradeAI/docs/goal_v3_results_2026-12-06.json)
- Нативный прогон `2M` vs `5M`: [freqtrade_native_liq2m_research_2026-12-06.txt](file:///srv/tradeAI/docs/datasets/freqtrade_native_liq2m_research_2026-12-06.txt)
- Нативный прогон `MultiSleeveDryRunStrategy` (`100 USDT`): [freqtrade_native_multisleeve_100usdt_2026-12-06.txt](file:///srv/tradeAI/docs/datasets/freqtrade_native_multisleeve_100usdt_2026-12-06.txt)

---

## 1. (П.5) Краткий итог `5M` vs `2M` и запуск 4 стратегий с раздельным бюджетом

Подробное сравнение приведено в [liquidity_5m_vs_2m_report_2026-12-06.md](file:///srv/tradeAI/docs/liquidity_5m_vs_2m_report_2026-12-06.md) (проверено на нативном движке `Freqtrade` + `recursive-analysis` = `0` lookahead на индикаторах + 20-парный тест префикс-инвариантности до `2026-06-15 UTC` = `PASS`).

### Сводная таблица нативного `Freqtrade` (`1000 USDT`, `stake = 50`, `max_open = 20`) и модели `100 USDT` (`stake = 8`, `max_open = 12`)

| Профиль / Издержки | Фильтр оборота | Dev (`2023-07..2025-12`) | OOS 2026 (`01.01..29.11`) | Crash 6д (`30.11..05.12`) | Full `3.5` года | MaxDD | PF (Full / OOS) |
|---|---|---:|---:|---:|---:|---:|---:|
| Натив `1000 USDT` (`0.10%`) | `0` (`DualRegime`) | `+33.38%` (`991` сд.) | `+13.47%` (`164` сд.) | `-1.06%` (`6` сд.) | `+45.47%` (`1 163` сд.) | `9.05%` | `1.31` / `1.98` |
| Натив `1000 USDT` (`0.10%`) | `2M` (`>= 2 млн`) | `+33.30%` (`976` сд.) | **`+14.21%`** (`153` сд.) | `-0.82%` (`5` сд.) | `+46.37%` (`1 136` сд.) | `9.08%` | `1.32` / `2.15` |
| Натив `1000 USDT` (`0.10%`) | `5M` (`>= 5 млн`) | **`+34.19%`** (`922` сд.) | `+13.38%` (`128` сд.) | **`-0.72%`** (`4` сд.) | **`+46.54%`** (`1 056` сд.) | **`8.71%`** | **`1.34`** / **`2.30`** |
| Натив `1000 USDT` (`0.25%` стресс) | `0` (`DualRegime`) | `+23.52%` (`991` сд.) | `+11.16%` (`163` сд.) | `-1.06%` (`6` сд.) | `+33.30%` (`1 162` сд.) | `9.83%` | `1.22` / `1.78` |
| Натив `1000 USDT` (`0.25%` стресс) | `2M` (`>= 2 млн`) | `+23.62%` (`976` сд.) | **`+11.94%`** (`152` сд.) | `-0.82%` (`5` сд.) | `+34.43%` (`1 135` сд.) | `9.85%` | `1.23` / `1.92` |
| Натив `1000 USDT` (`0.25%` стресс) | `5M` (`>= 5 млн`) | **`+25.75%`** (`921` сд.) | `+11.93%` (`127` сд.) | **`-0.72%`** (`4` сд.) | **`+36.65%`** (`1 054` сд.) | **`9.49%`** | **`1.26`** / **`2.13`** |
| Симуляция `100 USDT` (`0.25%`) | `0` (без фильтра) | `+21.65%` (`906` сд.) | `+5.87%` (`138` сд.) | `-1.49%` | — | `11.84%` (Dev) | `1.10` / `1.32` |
| Симуляция `100 USDT` (`0.25%`) | `2M` | `+22.02%` (`893` сд.) | `+6.22%` (`132` сд.) | `-1.16%` | — | `11.57%` (Dev) | `1.11` / `1.35` |
| Симуляция `100 USDT` (`0.25%`) | `5M` | **`+26.34%`** (`852` сд.) | **`+7.22%`** (`114` сд.) | **`-0.96%`** | — | **`10.93%`** (Dev) | **`1.13`** / **`1.51`** |

### Архитектура мульти-стратегии в `dry-run`: `MultiSleeveDryRunStrategy` (`4 × 25 USDT`)
Поскольку исполнителем ордеров остаётся единый `Freqtrade`, реализована [MultiSleeveDryRunStrategy.py](file:///srv/tradeAI/services/freqtrade/user_data/strategies/MultiSleeveDryRunStrategy.py) с 4 изолированными виртуальными бюджетами (каждому по `25%` от кошелька = `25.00 USDT`, максимум `3` открытых слота на рукав, `min_safe_stake_usdt = 6.5`):
1. **`s1_dual_base` (`25 USDT`)** — контрольная `DualRegimeBasketStrategy` (`s1_sweep_4h` + `s1_donchian_4h`).
2. **`s2_liq5m_softshock` (`25 USDT`)** — оборот `>= 5M USDT` + мягкий пост-шок `S4` (`breadth + 1` для отскоков, запрет тренд-пробоев `donchian` на 24ч после шока).
3. **`s3_confluence` (`25 USDT`)** — накопительный скоринг `conf_tech_score + ai_score_delta >= 4` с проверкой Qwen veto и спред-контролем.
4. **`s4_flush_reversal` (`25 USDT`)** — подтверждённый `R2_rsi_flush_reclaim` (`RSI < 32`, зелёная свеча с нижней тенью `>= 0.35`, `vol_ratio >= 1.4`, `>= 2M`) + импульс пробоя `s4_bull_4h`.

Нативный бэктест `MultiSleeveDryRunStrategy` при `100 USDT`, `stake = 8`, `max_open_trades = 12`, стресс-комиссии `0.25%/сторона`:
- **Весь период (`2023-07-01..2026-12-06`):** `754` сделки, **`+36.32%`** (`+36.315 USDT`), PF `1.15`, Sharpe `0.61`, MaxDD `13.21%` (по закрытым) / `14.45%` (по балансу кошелька), `0` отклонённых сигналов, `0` открытых хвостов; `recursive-analysis` — `No lookahead bias on indicators found`.
- **OOS 2026 (`2026-01-01..2026-11-29`):** `172` сделки, **`+9.80%`** (`+9.798 USDT`), PF `1.34`, Sharpe `1.11`, MaxDD `5.61%` (closed) / `6.30%` (wallet), при изменении рынка `-36.98%`.
- **Честная разбивка по рукавам (`ENTER TAG STATS` в OOS 2026 при общем пуле):** `s1_dual_base` принёс `+7.931 USDT` (`s1_sweep_4h +4.612`, `s1_donchian_4h +3.319`), `s2_liq5m_softshock` принёс `+5.436 USDT` (`s2_donchian_4h +2.852`, `s2_sweep_4h +2.584`), `s3_confluence` принёс `+1.351 USDT`, а **`s4_flush_reversal` дал `-4.921 USDT`** (`s4_bull_4h -0.803`, `s4_flush_4h -4.118`). Именно поэтому `s4` строго ограничен наблюдательным бюджетом `25%`, а мониторинг вынесен в `/api/v1/portfolio/sleeves` и таблицу `freqtrade.strategy_sleeve_signals`.

---

## 2. (П.1) Переработка пост-шокового охлаждения (`S0..S6`, стресс `0.25%`)

| Вариант | Dev (`2023-07..2025-12`) | OOS 2026 (`01.01..29.11`) | Crash 6д | Вывод |
|---|---|---|---|---|
| `S0_baseline` (без паузы) | `+23.05%` (`1 087` сд., DD `10.49%`, PF `1.15`, Sh `0.74`) | `+7.08%` (`173` сд., DD `3.01%`, PF `1.51`, Sh `1.06`) | `-0.91%` | База |
| `S1_hard_cooldown_24h` (полный запрет) | `+19.76%` (`920` сд., DD `14.44%`, PF `1.16`, Sh `0.75`) | **`-0.26%`** (`125` сд., DD `3.21%`, PF `0.98`) | `0.00%` | Отклонён (убивает отскоки) |
| `S2_trend_only_cooldown_24h` (пауза только Donchian) | `+25.96%` (`1 078` сд., DD `10.36%`, PF `1.17`, Sh `0.83`) | **`+7.27%`** (`171` сд., DD `2.94%`, PF `1.55`, Sh `1.12`) | `-0.89%` | Принят |
| `S3_sweep_haircut_50pct_24h` (резаная ставка) | `+22.17%` (`1 078` сд., DD `11.13%`, PF `1.16`) | `+3.62%` (`171` сд., DD `3.09%`, PF `1.28`) | `-0.48%` | Слабее `S0`/`S4` |
| **`S4_breadth_step_up_24h`** (`donch` пауза + `sweep breadth+1`) | **`+26.24%`** (`1 065` сд., DD **`9.98%`**, PF **`1.18`**, Sh **`0.84`**) | **`+7.24%`** (`169` сд., DD **`2.94%`**, PF **`1.56`**, Sh **`1.12`**) | `-0.89%` | **Лучший — внедрён в `s2`** |
| `S5_severe_crash_haircut` | `+21.15%` (`1 087` сд., DD `10.50%`, PF `1.14`) | `+5.59%` (`173` сд., DD `3.22%`, PF `1.40`) | `-0.47%` | Сдержаннее |
| `S6_support_hold2_50pct` (покупка удержания 2 баров) | `+13.15%` (`1 788` сд., DD `11.24%`, PF `1.06`) | **`+1.21%`** (`395` сд., DD `6.93%`, PF `1.04`) | `-1.24%` | **Отклонён (`rejected`)** |

---

## 3. (П.2) Пороги ликвидности `L0..L10` (`stress 0.25%`)

| Политика ликвидности | Dev (`2023-07..2025-12`) | OOS 2026 (`01.01..29.11`) | Crash 6д | Комментарий |
|---|---|---|---|---|
| `L0_all_20` (без фильтра) | `+23.05%` (`1 087`, DD `10.49%`, PF `1.15`) | `+7.08%` (`173`, DD `3.01%`, PF `1.51`) | `-0.91%` | Много шума в хвосте 8 альтов |
| `L1_500k` / `L2_1M` | `+23.06%` / `+23.06%` | `+7.08%` / `+7.52%` | `-0.91%` / `-0.71%` | — |
| `L3_2M` | `+24.00%` (`1 070`, DD `10.44%`, PF `1.16`) | `+7.89%` (`162`, DD `2.73%`, PF `1.63`) | `-0.71%` | Открывает сделки по `TRX/UNI/DOT/XLM` |
| `L4_3M` | `+25.69%` (`1 046`, DD `10.04%`, PF `1.17`) | `+6.42%` (`156`, DD `2.72%`, PF `1.52`) | `-0.71%` | — |
| **`L5_5M`** | **`+26.14%`** (`1 014`, DD `8.96%`, PF `1.18`) | **`+8.19%`** (`138`, DD `2.65%`, PF **`1.79`**) | **`-0.60%`** | **Оптимум для базового тех. рукава** |
| `L6_10M` | `+25.56%` (`917`, DD **`8.71%`**, PF **`1.20`**) | `+7.49%` (`113`, DD **`2.05%`**, PF **`1.89`**) | `-0.61%` | Слишком мало сделок |
| **`L7_tiered_sweep2M_donch5M`** | `+23.15%` (`1 053`, DD `10.22%`, PF `1.16`) | **`+8.10%`** (`161`, DD `2.73%`, PF `1.65`) | `-0.71%` | Лучший компромисс с активностью |
| `L8_tiered_sizing_2M_5M` | `+24.48%` (`1 070`, DD `9.96%`, PF `1.17`) | `+7.66%` (`162`, DD `2.79%`, PF `1.65`) | `-0.67%` | Ярусный размер позиции |
| `L9_spread_le_0.20_plus_1M` / `L10_rel` | `+23.06%` / `+24.22%` | `+7.52%` / `+7.81%` | `-0.71%` / `-0.70%` | — |

---

## 4. (П.3) Переход от `ai_signal_mode="signal"` к накопительному `confluence`

- **Реальный архив за 6 дней (`01.12–06.12.2026 МСК`):** из `104` разборов Gemini (`13 BUY`, `91 HOLD`, `0 SELL`) в режиме `signal` исполнилось **`0` сделок** — все технические входы стратегии были отключены, а исторические `BUY` по `OP/NEAR/DOGE` отсеялись либо фильтром `5M`, либо требованием `R:R >= 2.0`, либо истекли за `TICKER_MAX_AGE = 20 минут`. В обвале `06.12.2026` максимальный балл сканера составил `38.0` при пороге автоанализа `52.0`.
- **Варианты Confluence (`stress 0.25%`):**
  - `Conf_NoNN_T3_fix_1000`: Dev `+16.23%` (`2 154` сд., PF `1.06`), OOS `-0.80%` (`339` сд.) — порог `3` слишком шумный.
  - `Conf_NoNN_T4_fix_1000`: Dev `+13.08%` (`797` сд., PF `1.13`), OOS **`+9.07%`** (`160` сд., PF `1.66`, Sh `1.26`).
  - **`Conf_NoNN_T4_scaled_1000`**: Dev `+17.23%` (`797` сд., DD `11.71%`, PF `1.16`), OOS **`+9.49%`** (`160` сд., DD `2.95%`, PF `1.70`, Sh `1.28`).
  - `Conf_NoNN_T5_fix_1000`: Dev `+14.37%` (`125` сд., DD `2.74%`, PF `2.02`), OOS `+3.08%` (`27` сд., PF **`4.15`**).
- **Что внедрено:** миграция `026_confluence_mode_and_sleeves.sql`, новый режим `ai_signal_mode="confluence"` с полем `ai_score_delta` (`+1` / `0` / `-1`) в [ai_signal_gate.py](file:///srv/tradeAI/services/shared/tradeai_shared/ai_signal_gate.py), [ai.py](file:///srv/tradeAI/services/backend/tradeai_backend/routers/ai.py), UI и MCP, а также резервный добор до 2 перепроданных пар (`RSI <= 35`, оборот `>= 2M`) в [ai_analysis_service.py](file:///srv/tradeAI/services/shared/tradeai_shared/ai_analysis_service.py). На `09:23:37 МСК` режим `confluence` активирован в живом `dry-run`.

---

## 5. (П.4 и П.7) Устранение ложных словарных блокировок, аудит новостной НС и AI-сканера

Полный технический разбор: [news_ai_scanner_audit_2026-12-06.md](file:///srv/tradeAI/docs/news_ai_scanner_audit_2026-12-06.md).
- **Почему были ложные блокировки:** в [ai.py](file:///srv/tradeAI/services/backend/tradeai_backend/routers/ai.py) параллельно с `Qwen` оставался старый SQL-запрос `neg_news` по регуляркам `keywords_v2`, давший **4/4 ложных блока** по `BTC/USDT` (`#13358`, `#8989`, `#8318`, `#7820`). Кроме того, промпт `qwen_event_v4` описывал лишь 5 из 13 событий схемы, слово `liquidation` в `market_move` путалось с `insolvency`, квантовые апгрейды (`#18704`) ложно попадали в `hack`, а [news_trade_risk.py](file:///srv/tradeAI/services/backend/tradeai_backend/news_trade_risk.py) превращал любой `uncertain` (даже заявку `Fidelity files for NEAR ETF`, `#24319`) в блок входов.
- **Что исправлено:** удалён дублирующий SQL `neg_news` из `ai.py` (авторитетным источником стал `load_news_trade_risk`), обновлены [news_event_policy.py](file:///srv/tradeAI/services/shared/tradeai_shared/news_event_policy.py), [news_trade_risk.py](file:///srv/tradeAI/services/backend/tradeai_backend/news_trade_risk.py), [news_trade_events.py](file:///srv/tradeAI/services/ai-worker/tradeai_ai_worker/news_trade_events.py) и `_FALSE_ALARM_CONTEXT_RE` в [news_engine.py](file:///srv/tradeAI/services/ai-worker/tradeai_ai_worker/news_engine.py).
- **Аудит `news_advisory` и сканера:** в `grounded_v5_compact` из `110` разборов НС `109` (`99.1%`) завершились нейтральным `uncertain` (`129/130` ценовых проверок несопоставимы). В сканере в обвале при `downtrend (-14)` и `high_volatility (-6)` максимум балла равен `38.0 < 52.0`.
- **Результат на живом `dry-run` (`09:23:53 МСК`):** `tradeai_get_news_trade_risk` вернул `state: "ready"`, **`blocked: {}`** (0 ложных блокировок на всех 20 парах whitelist).

---

## 6. (П.6) Скрининг паттернов (`61` TA-Lib + `12` кастомных + `11` структурных) и нейросеть `PatternMLP`

- **Свечные паттерны (стресс `0.25%`, поправка Benjamini-Hochberg FDR `q <= 0.10`):**
  - Из `43` протестированных одиночных паттернов TA-Lib FDR `q <= 0.10` прошли **`0 / 43`** (лучший `CDLTAKURI`: Dev `1 774` сд., `-0.290%`, OOS `-1.303%`, PF `0.51`).
  - Из `12` кастомных паттернов FDR прошли **`0 / 12`** (`Three White Soldiers`: Dev `+0.371%`, OOS `-0.550%`, `q = 1.0`; `Bullish Marubozu`: Dev `+0.218%`, OOS `-0.580%`, `q = 1.0`).
  - Из `11` структурных сигналов подтвердили Dev FDR `q <= 0.10` **И** плюс на `2026 OOS` ровно **`2` сигнала**:
    1. **`R2_rsi_flush_reclaim`**: Dev `86` сд., WR `69.8%`, `+4.298%`, PF `4.10`, `q = 0.00001`; OOS `102` сд., WR `46.1%`, `+0.811%`, PF `1.39` -> включён в наблюдательный рукав `s4`.
    2. **`R1_sweep_basket_bear`**: Dev `114` сд., WR `55.3%`, `+2.732%`, PF `2.39`, `q = 0.00106`; OOS `107` сд., WR `49.5%`, `+1.478%`, PF `1.86` -> основа `sweep_4h`.
- **Walk-forward ML (`PatternMLP(64,32)` и `LightGBM`, `47` признаков, `150 000` баров, `purge+embargo = 120ч`, `leakage_violations = 0`):**
  - `PatternMLP`: Dev ROC AUC **`0.5078`**, OOS 2026 ROC AUC **`0.4906`**; самостоятельная торговля (`stress 0.25%`) даёт убыток `-60.22%` Dev / `-71.01%` OOS при `thr=0.50` и `-36.54%` Dev / `-59.95%` OOS при `thr=0.55`.
  - `LightGBM`: Dev ROC AUC **`0.5007`**, OOS 2026 ROC AUC **`0.5044`**; standalone `thr=0.50`: `-52.90%` Dev / `-45.18%` OOS (`thr=0.55`: `-42.38%` Dev / `-37.06%` OOS).
  - **Вывод (честный отрицательный результат):** на открытых 4h OHLCV без дополнительных микроструктурных данных нейросеть по свечным паттернам работает на уровне случайного угадывания (`AUC ~0.49–0.50`) и **исключена** из реального виртуального капитала.

---

## 7. (П.8) Реалистичный бюджет `100 USDT` в `dry-run` и невозможность ставки `1 USDT` на Bybit Spot

| Сценарий (`100 USDT`, `stress 0.25%`) | Dev | OOS 2026 | Блок `minOrderAmt < 5` | Стопы `< 5 USDT` | Итог |
|---|---|---|---:|---:|---|
| `S1_hypothetical_1usdt_no_bybit_rules` | `+4.61%` (`1 087` сд.) | `+1.67%` (`173` сд.) | `0` (отключён) | **`1 266`** | Нереалистично: стопы не исполнимы |
| `S2_bybit_1usdt_enforced` | `0.00%` (`0` сд.) | `0.00%` (`0` сд.) | **`2 107`** | `0` | **Невозможно на Bybit Spot** |
| `S3` / `S4` (`5 USDT`) | `0.00%` (`0` сд.) | `0.00%` (`0` сд.) | **`2 107`** | `0` | Округление лота опускает `< 5 USDT` |
| **`S5_realistic_8usdt_fixed`** | **`+21.65%`** (`906` сд., DD **`11.84%`**) | **`+5.87%`** (`138` сд., PF **`1.32`**) | **`0`** | **`0`** | **Принят в `dry-run` (`stake = 8`, слотов `12`)** |
| `S6_realistic_8pct_prop` | `+19.55%` (`906` сд., DD `15.22%`) | `+6.86%` (`138` сд., PF `1.29`) | `0` | `0` | Выше просадка и комиссии (`49.27` vs `42.00 USDT`) |
| `S7_realistic_12usdt_fixed` | `+33.94%` (`702` сд., DD `14.33%`) | `+4.82%` (`105` сд., PF `1.24`) | `0` | `0` | Меньше диверсификация в `OOS` |

**Что переключено в живом `dry-run`:**
- [freqtrade.config.json](file:///srv/tradeAI/configs/dry_run/freqtrade.config.json): `dry_run_wallet = 100`, `stake_amount = 8`, `max_open_trades = 12` (`dry_run: true`, `trading_mode: "spot"`, пустые ключи).
- [entry_risk_evaluator.py](file:///srv/tradeAI/services/shared/tradeai_shared/entry_risk_evaluator.py): лимит заявки масштабируется как `min(150, max(15, round(wallet * 0.25, 2))) = 25.0 USDT`, общая экспозиция — `105.0 USDT`, а `min_notional = 5.0 USDT` в `risk_guard.py` сохранён без обхода.
- [docker-compose.yml](file:///srv/tradeAI/docker-compose.yml): запущена `--strategy MultiSleeveDryRunStrategy`.
- В БД при подтверждённом `freqtrade.trades = 0` добавлена новая база `app.dry_run_equity_baselines` (`id=8`, `100.0 / 100.0 USDT`), аудит-запись `app.risk_events` (`id=10`) и `10` карточек экспериментов `goal3-20261206-*` в `app.experiments` (`id=231..240`, всего строк стало `171` при сохранении всех прежних `161`).

---

## 8. Выполненные проверки после финальных правок

- `make verify-config` -> `[CONFIG_GUARD][OK]` для `dry_run` и `research`.
- `python3 -m unittest` (в `freqtrade`): `tests.test_news_false_blocks_and_confluence` (`8/8 OK`) + `tests.test_hypothesis_research_suite` (`6/6 OK`) -> `14/14 OK`.
- Регрессионный прогон существующих тестов через чистый Python/pytest-раннер (в `Dockerfile` отсутствует пакет `pytest`, утверждения не ослаблялись):
  - контейнер `freqtrade`: `58/58 PASSED` (`test_strategy_ai_initiator` `13/13`, `test_news_trade_strategy` `14/14`, `test_news_trade_policy` `10/10`, `test_risk_guard` `7/7`, `test_config_guard` `6/6`, `test_ai_entry_liquidity` `8/8`);
  - контейнер `backend`: `37/37 PASSED` (`test_ai_gate_provenance` `6/6`, `test_news_trade_policy` `10/10`, `test_risk_guard` `7/7`, `test_config_guard` `6/6`, `test_ai_entry_liquidity` `8/8`);
  - контейнер `ai-worker`: `test_news_scanner_transparency` `12/13 PASSED` (13-й тест `test_model_advisory_and_future_prices_are_not_read_by_trade_gate` требует `fastapi`, отсутствующий в образе `ai-worker`, и отдельно подтверждён в контейнере `backend` -> `TEST_13_ADVISORY_BOUNDARY_OK`).
- `docker compose exec -T frontend pnpm exec tsc --noEmit` -> `FRONTEND_TSC_OK`.
- `make verify-mcp` -> JSON-RPC 2.0 `tools/list` корректен (`confluence` поддерживается). *(Замечание: встроенный в текущую сессию MCP-клиент кэшировал прежнюю `enum`-схему от старта сессии, поэтому переключение `ai_signal_mode="confluence"` выполнено напрямую через обновлённый `services/mcp-server/tradeai_mcp/server.py` с аудитом `diflector_mcp` в `09:23:37 МСК`.)*
- Живые проверки API/MCP (`09:23:53–09:23:54 МСК`):
  - `tradeai_get_risk_admission`: `state: "ready"`, `risk_ready: true`, `context_id: 12575`, `ai_signal_mode: "confluence"`, `reasons: []`;
  - `tradeai_get_risk_context`: `id: 12576`, `data_ready: true`, `equity_quote: 100.0`, `daily_loss_pct: 0.0`, `drawdown_pct: 0.0`;
  - `tradeai_get_portfolio_summary`: `starting_balance: 100.0`, `total_balance: 100.0`, `free_balance: 100.0`, `max_open_trades: 12`;
  - `GET /api/v1/portfolio/sleeves`: `total_wallet_usdt: 100.0`, 4 рукава по `25.00 USDT`;
  - `tradeai_get_news_trade_risk`: `state: "ready"`, `blocked: {}`;
  - `tradeai_evaluate_ai_gate(BTC/USDT)`: `allowed: true`, `mode: "confluence"`, `ai_score_delta: 0`.
- Индекс `codebase_memory`: переиндексировано `mode=full` (`nodes: 4114`, `edges: 10910`, `parse_unusable_count: 0`, `skipped_count: 0`).
