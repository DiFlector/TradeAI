# Отчёт: проверка гипотез восстановления (П.2) и запуск гибридного AI-рукава `s5_ai_direct` (П.1)

**Дата:** `2026-12-10` (все отметки времени приведены по стандарту **МСК, Europe/Moscow, UTC+3**)  
**Контур:** `Bybit Spot`, строго `dry_run: true`, без плеча, шорта, деривативов и live-ключей. Единственный исполнитель ордеров: `Freqtrade`.

---

## 1. Резюме

1. **Причина 0 сделок за 10 дней (диагностика):**
   - Технические рукава `s1..s4` в [MultiSleeveDryRunStrategy.py](file:///srv/tradeAI/services/freqtrade/user_data/strategies/MultiSleeveDryRunStrategy.py) для трендовых и отбойных входов требуют подтверждения дневного аптренда BTC (`btc_1d_bull_200 == 1.0`), тогда как дневное закрытие `BTC/USDT` (`~50 265 USDT`) оставалось на `-28.8%` ниже `1D EMA200` (`~70 636 USDT`), а сигналов `sweep_breadth >= 4` после `2026-12-03 15:00 МСК` не возникало.
   - Стратегия работала в режиме `ai_signal_mode="confluence"` (с `2026-12-06 09:23 МСК`), где AI лишь корректирует балл технического якоря `s3` (`+1 / 0 / -1`) и не может инициировать самостоятельный вход при `conf_anchor == 0`.
   - Ранее (`2026-12-01 22:25 МСК — 2026-12-06 09:23 МСК`) в режиме `signal` при `AIAssistedDualRegimeStrategy` технические входы были отключены, а единичные `AI BUY` по `OP/NEAR/DOGE` отсеивались фильтрами ликвидности (`< 5M USDT` за 24ч) или `risk_check_passed=False`.
2. **Итог по П.2 (исследование гипотез восстановления `R1..R7` ниже BTC `1D EMA200`):**
   - Полный аудит каузальности на `20` парах × `4` временны́х срезах (`486 260` строк) подтвердил `0` расхождений (`passed=True`).
   - **Все 7 гипотез `R1..R7` провалили обязательный gate (`passed_gate=False`)** как по отдельности (`Dev -2.71% .. -5.99%` и `OOS 2026 -1.33% .. -5.95%` в stress-режиме на кошельке `200 USDT`), так и при добавлении к базовому портфелю `B1_baseline_confluence_4` (ухудшили результат `B1` во всех 7 вариантах).
   - **Решение:** технические рукава `s1..s4` оставлены **без изменений**; все 7 экспериментов сохранены в `app.experiments` (`stage='bear_recovery_study_v1'`, `id 279..285`, статус `rejected`).
3. **Итог по П.1 (гибридный режим `hybrid` и изолированный AI-рукав `s5_ai_direct`):**
   - В систему добавлен пятый изолированный рукав `s5_ai_direct` (`20%` капитала = `40 USDT` из `200 USDT`, до `2` слотов, базовая ставка `25%` от капитала рукава с ограничением не ниже `6.0 USDT`) и новый режим `ai_signal_mode="hybrid"`, в котором `s1..s4` продолжают работать по `confluence + S4 + Qwen veto`, а `s5_ai_direct` исполняет свежие `AI BUY` при отсутствии технического сигнала и прохождении всех проверок риска, ликвидности (`>= 5M USDT`), `R:R` (`>= 1.65` после комиссий/спреда) и атомарного `claim`.
   - Перезапущены `dry-run` сервисы, включён режим `ai_signal_mode="hybrid"` (`2026-12-10 03:27:09 МСК`), все ключевые эндпоинты и юнит-тесты пройдены, lookahead на индикаторах не выявлен.

---

## 2. П.2 — Исследование контртрендовых / recovery-гипотез (`R1..R7`)

### 2.1. Конфигурация исследования и аудит утечек

- Модуль: [bear_recovery_study.py](file:///srv/tradeAI/services/ai-worker/tradeai_ai_worker/bear_recovery_study.py)
- Скрипт прогона: [run_bear_recovery_study_2026_12_10.py](file:///srv/tradeAI/scripts/run_bear_recovery_study_2026_12_10.py)
- Хвост закрытых свечей Bybit Spot (до `2026-12-09 23:00 МСК` / `2026-12-09T20:00:00Z`): [bybit_forward_tail_2026_12_10.json](file:///srv/tradeAI/docs/datasets/bybit_forward_tail_2026_12_10.json)
- Полные результаты: [bear_recovery_study_2026-12-10.json](file:///srv/tradeAI/docs/bear_recovery_study_2026-12-10.json)
- Срезы каузального теста (UTC -> МСК): `2024-06-01 03:00 МСК`, `2025-06-01 03:00 МСК`, `2026-06-01 03:00 МСК`, `2026-12-01 03:00 МСК`. Проверка по всем 20 парам (`486 260` строк): **`total_diffs = 0`**, `passed = True`.
- Проверяемые модели кошельков и издержек: `wallet_200` (`200 USDT`, standalone stake `8 USDT`, max `5` открытых) и `wallet_1000` (`1000 USDT`, stake `50 USDT`, max `10` открытых); `base` (`0.10%`/сторона) и `stress` (`0.25%`/сторона).

### 2.2. Проверяемые гипотезы `R1..R7`

| Код | Эксперимент DB | Краткое определение и выходы |
|---|---|---|
| `R1_v3_recovery_all` | `id=279` (`rejected`) | Первый бар `confirmed_recovery` (все режимы BTC) + `bvol>=1.0`, `ovh>2.5%`, `BTC>EMA20`, `mkt>=40%`, `~shock`, `>=5M` (SL `1.5x` / TP `3.0x` / `96h`). |
| `R2_v3_recovery_bear_only` | `id=280` (`rejected`) | То же `R1`, но строго при `btc_1d_bull_200 == 0.0` (SL `1.5x` / TP `3.0x` / `96h`). |
| `R3_v3_recovery_tight_exit_bear` | `id=281` (`rejected`) | То же `R2` с укороченным выходом для отскоков (SL `1.5x` / TP `2.5x` / `60h`). |
| `R4_recovery_hl_volratio_bear` | `id=282` (`rejected`) | Медвежий 1D BTC, первый бар `confirmed_recovery`, база HL, `vol_ratio>=1.15`, `mkt>=50%`, `bb_z<=2.2`, `>=5M` (SL `1.5x` / TP `3.0x` / `96h`). |
| `R5_recovery_pullback_retest_bear` | `id=283` (`rejected`) | Откат к `max(EMA20,VWAP20)*1.005` внутри `confirmed_recovery` ниже `EMA200`, зелёное закрытие выше обоих, база HL, cooldown `24ч` (SL `1.5x` / TP `2.5x` / `72h`). |
| `R6_bear_breadth_thrust_leaders` | `id=284` (`rejected`) | Рывок широты `mkt_above_ema20_pct >= 55%` (в пределах 3 баров) ниже `EMA200` на лидерах `>=10M`, RSI `45..68`, рост MACD hist (SL `1.5x` / TP `2.5x` / `72h`). |
| `R7_bear_donch20_reclaim` | `id=285` (`rejected`) | Пробой `close > prev_high_20` ниже `EMA200`, `vol_ratio>=1.25`, `confirmed_recovery|normal`, `mkt>=50%`, `bb_z<=2.4`, `>=5M` (SL `1.5x` / TP `3.0x` / `72h`). |

### 2.3. Результаты на `wallet_200` (stress `0.25%/сторона` — основной критерий отбора)

**Бенчмарки (`wallet_200`, stress):**
- `BuyHold_BTC`: Dev `+185.10%` (`DD 32.03%`) | OOS 2026 `-32.79%` (`DD 39.52%`) | Crash 6d `-26.33%` | Forward 4d `+13.69%`
- `BuyHold_EW_20`: Dev `+89.29%` (`DD 55.83%`) | OOS 2026 `-39.71%` (`DD 47.53%`) | Crash 6d `-19.14%` | Forward 4d `+5.43%`
- `B0_baseline_tiered_softshock`: Dev `770` сд. `+16.50%`, `PF=1.15`, `Sh=0.76`, `DD=8.09%`, `WR=43.1%` | OOS `117` сд. `+3.33%`, `PF=1.32`, `Sh=0.73`, `DD=2.70%` | Crash `5` сд. `-0.78%` | Forward `0` сд. `0.00%`
- `B1_baseline_confluence_4`: Dev `767` сд. `+14.82%`, `PF=1.15`, `Sh=0.54`, `DD=11.58%`, `WR=43.5%` | OOS `146` сд. **`+11.90%`**, **`PF=2.14`**, `Sh=1.67`, `DD=2.11%`, `WR=51.4%` | Crash `5` сд. `-0.73%` | Forward `0` сд. `0.00%`

| Вариант | Gate (`200`) | Standalone Dev (сд. / Ret / PF / DD / WR) | Standalone OOS 2026 (сд. / Ret / PF / DD) | Crash 6d / Fwd 4d | Портфель `+B1` Dev / OOS 2026 (`PF`) |
|---|---|---|---|---|---|
| `R1_v3_recovery_all` | `False` (`2/5` пол.) | `280` / `-3.05%` / `0.91` / `8.60%` / `37.1%` | `62` / `-2.55%` / `0.65` / `3.53%` | `-0.04%` / `0.00%` | `+11.94%` (`1.09`) / `+9.48%` (`1.54`) |
| `R2_v3_recovery_bear_only` | `False` (`1/5` пол.) | `41` / `-3.59%` / `0.32` / `3.96%` / `22.0%` | `45` / `-2.29%` / `0.57` / `3.55%` | `-0.04%` / `0.00%` | `+10.43%` (`1.10`) / `+9.60%` (`1.60`) |
| `R3_v3_recovery_tight_exit_bear` | `False` (`1/5` пол.) | `43` / `-3.61%` / `0.30` / `3.73%` / `25.6%` | `52` / `-1.71%` / `0.68` / `3.11%` | `-0.08%` / `0.00%` | `+10.42%` (`1.10`) / `+10.28%` (`1.64`) |
| `R4_recovery_hl_volratio_bear` | `False` (`1/5` пол.) | `31` / `-3.42%` / `0.18` / `3.97%` / `12.9%` | `34` / `-1.33%` / `0.63` / `2.05%` | `0.00%` / `0.00%` | `+10.85%` (`1.11`) / `+10.89%` (`1.74`) |
| `R5_recovery_pullback_retest_bear` | `False` (`2/5` пол.) | `102` / `-3.38%` / `0.67` / `5.34%` / `35.3%` | `84` / `-4.05%` / `0.55` / `4.34%` | `+0.07%` / `-0.20%` | `+10.90%` (`1.10`) / `+8.18%` (`1.43`) |
| `R6_bear_breadth_thrust_leaders` | `False` (`0/5` пол.) | `126` / `-5.99%` / `0.53` / `6.01%` / `34.1%` | `154` / `-5.95%` / `0.55` / `7.10%` | `-0.60%` / `+0.17%` | `+9.56%` (`1.09`) / `+7.05%` (`1.29`) |
| `R7_bear_donch20_reclaim` | `False` (`1/5` пол.) | `56` / `-2.71%` / `0.52` / `4.21%` / `26.8%` | `111` / `-3.58%` / `0.65` / `4.48%` | `0.00%` / `0.00%` | `+12.08%` (`1.12`) / `+8.27%` (`1.38`) |

На `wallet_200` при базовой комиссии (`base 0.10%`) ни одна гипотеза также не показала положительной доходности на `OOS 2026` (`-0.92% .. -4.00%`, PF `0.64..0.79`), а в `Dev` только `R1` (работающий и в бычьих окнах) достиг `+0.30%` при `PF=1.01`, тогда как строго медвежьи `R2..R7` дали `-2.04% .. -4.48%`.

На `wallet_1000` (stress `0.25%`) результат полностью подтвердил отрицательный вердикт (`GATE=False` для всех 7 гипотез):
- `B1_baseline_confluence_4`: Dev `+14.81%` (`PF=1.15`), OOS `+11.91%` (`PF=2.14`).
- `R1..R7` standalone: Dev `-3.76% .. -8.00%` (`PF 0.17..0.84`), OOS `-1.68% .. -8.68%` (`PF 0.53..0.76`).
- В комбинации `+B1` все 7 гипотез снизили доходность `B1` на OOS (`+6.36% .. +10.92%` против `+11.91%` у чистого `B1`).

---

## 3. Аудит всех 18 исторических AI `BUY` в `app.ai_analyses`

По всем `18` записям `BUY` до `2026-12-10 03:01 МСК` проверено совпадение текущих жёстких фильтров (`risk_check_passed`, оборот 24ч `>= 5M USDT`, спред `<= 0.35%`, `exec_rr_allowed >= 1.65`) и поведение на закрытых 4ч свечах до `2026-12-09 23:00 МСК`:

- **Отклонены жёсткими фильтрами (`15` из `18`):**
  - `6` ранних сигналов `2026-12-01` (`#2 DOGE`, `#3..#6, #8 NEAR`): `risk_check_passed=False` и неизвестные оборот/спред.
  - `6` сигналов `OP/USDT` (`#44`, `#59`, `#61`, `#77`, `#81`, `#89` с `02.12 11:03` по `04.12 07:23 МСК`): 24ч оборот `401k..798k USDT < 5M USDT` (у `#44` ещё `risk_check_passed=False`).
  - `2` сигнала `NEAR/USDT` (`#96` на `04.12 11:03 МСК` и `#135` на `08.12 11:03 МСК`): достаточный оборот (`54.6M` и `11.3M USDT`), но `risk_check_passed=False`.
  - Новейший сигнал `#164 XLM/USDT` (`2026-12-10 03:01:07 МСК`): `risk_check_passed=False` и оборот `1 413 956 USDT < 5M USDT`.
- **Прошли все фильтры (`3` из `18` — микровыборка `N=3`):**
  - `#126 BTC/USDT` (`2026-12-07 23:01:09 МСК`, conf `0.65`, оборот `831.7M`, спред `0.0002%`): вход по `47 685.7`, на срезе (`51ч`, `time_open`, `50 432.6`) расчётный `+5.26%` (stress) как по SL/TP LLM (`45 400 / 52 600`), так и по ATR-выходам (`45 013.4 / 53 030.2`).
  - `#132 XRP/USDT` (`2026-12-08 07:01:33 МСК`, conf `0.65`, оборот `35.7M`, спред `0.0127%`): вход по `0.7883`, на срезе (`43ч`, `time_open`, `0.8152`) расчётный `+2.91%` (stress).
  - `#158 BTC/USDT` (`2026-12-09 19:17:38 МСК`, conf `0.72`, оборот `670.4M`, спред `0.0002%`): вход по `50 638.2`, на срезе (`7ч`, `time_open`, `50 432.6`) расчётный `-0.91%` (stress).

> [!IMPORTANT]
> Выборка допущенных `AI BUY` на данный момент состоит всего из **3 открытых позиций** (`time_open`), ни одна из которых ещё не завершилась по SL/TP/тайм-стопу. Она не может служить доказательством статистического преимущества LLM и лишь оправдывает запуск изолированного **наблюдательного** `dry-run` рукава `s5_ai_direct` с ограниченным риском для накопления фактов.

---

## 4. П.1 — Реализация гибридного режима и 5-рукавного портфеля

### 4.1. Политика 5 рукавов и БД

- Единый реестр: [sleeve_policy.py](file:///srv/tradeAI/services/shared/tradeai_shared/sleeve_policy.py) — распределяет бюджет равномерно по `20%` (`40.0 USDT` при кошельке `200.0 USDT`):
  - `s1_liq5m_softshock` (`max_slots=4`, `base_stake_pct=20%`)
  - `s2_tiered_2m5m_softshock` (`max_slots=4`, `base_stake_pct=20%`)
  - `s3_confluence_softshock` (`max_slots=4`, `base_stake_pct=20%`, для `s3_conf5_4h` — `28%`)
  - `s4_top10m_softshock` (`max_slots=4`, `base_stake_pct=20%`)
  - `s5_ai_direct` (`max_slots=2`, `base_stake_pct=25%`, теги `ai_<id>`)
- Минимальная безопасная ставка Bybit Spot: `MIN_SAFE_BYBIT_STAKE_USDT = 6.0`.
- Миграция БД применена: [030_hybrid_ai_mode_constraint.sql](file:///srv/tradeAI/infra/postgres/migrations/030_hybrid_ai_mode_constraint.sql) (ограничение `app.runtime_settings` расширено до `('off', 'veto', 'signal', 'confluence', 'hybrid')`).

### 4.2. Контракты AI-гейта, Backend, Worker, Frontend и MCP

- [ai_signal_gate.py](file:///srv/tradeAI/services/shared/tradeai_shared/ai_signal_gate.py) и [ai.py](file:///srv/tradeAI/services/backend/tradeai_backend/routers/ai.py): в `hybrid` разделена логика по `entry_type`:
  - `entry_type="technical"` -> поведение `confluence` (окно AI-разбора `4ч`, возврат `ai_score_delta` и news-veto).
  - `entry_type="ai"` -> строгий режим `signal` (свежесть разбора в пределах 20 мин по `now_utc`, `risk_check_passed`, ликвидность `evaluate_ai_entry_liquidity >= 5M USDT`, спред `<= 0.35%`).
- [schemas.py](file:///srv/tradeAI/services/shared/tradeai_shared/schemas.py), [main.py](file:///srv/tradeAI/services/backend/tradeai_backend/main.py), [risk_admission.py](file:///srv/tradeAI/services/backend/tradeai_backend/routers/risk_admission.py): поддержка `"hybrid"`, а `/api/v1/portfolio/sleeves` опирается на `tradeai_shared.sleeve_policy` (возвращает `max_slots` и `40.0 USDT` на каждый из 5 рукавов).
- [ai_analysis_service.py](file:///srv/tradeAI/services/shared/tradeai_shared/ai_analysis_service.py) и [news_trade_events.py](file:///srv/tradeAI/services/ai-worker/tradeai_ai_worker/news_trade_events.py): в `hybrid` планировщик авто-анализа и триггер позитивного новостного речека работают со строгим порогом `5M USDT`.
- [api.ts](file:///srv/tradeAI/services/frontend/lib/api.ts), [operator-controls.tsx](file:///srv/tradeAI/services/frontend/components/operator-controls.tsx), [tools.py](file:///srv/tradeAI/services/mcp-server/tradeai_mcp/tools.py): добавлена опция `hybrid` в UI (`Гибрид: Confluence + AI-рукав`) и MCP-валидацию (интерфейс `base-lyra` без скруглений углов).

### 4.3. Стратегия Freqtrade (`MultiSleeveDryRunStrategy`)

В [MultiSleeveDryRunStrategy.py](file:///srv/tradeAI/services/freqtrade/user_data/strategies/MultiSleeveDryRunStrategy.py):
- Внедрено 30-секундное опросное окно `bot_loop_start` только в `DRY_RUN + hybrid + admission ready`, со сверкой `_reconcile_ai_claims` против фактических сделок в `freqtrade.ai_signal_consumptions`.
- В `populate_indicators` добавлен кэш расчёта индикаторов `_indicator_cache` строго для `DRY_RUN`, инвалидирующийся при изменении последней свечи любой пары (бэктест и `recursive-analysis` кэш не используют).
- В `populate_entry_trend` (`DRY_RUN`):
  - пред-AI теги для `last_idx` предварительно очищаются (`chosen_tag[last_idx] = ""`), чтобы вето AI на `s3` не могло случайно пропустить `s3_conf_4h`;
  - технические рукава `s1..s4` защищены `_traded_on_current_candle` от повторных входов на той же 4ч-свече и имеют безусловный приоритет над `s5_ai_direct`;
  - только при пустом техническом выборе и `ai_mode == "hybrid"` опрашивается `entry_type="ai"`, проверяются `_valid_ai_gate`, `_ai_signal_used`, лимит `max_slots=2` и свободный бюджет рукава `s5_ai_direct`, с дедупликацией записей в `freqtrade.strategy_sleeve_signals`.
- В `confirm_trade_entry`: TOCTOU-повторная проверка бюджета и слотов рукава, риск-оценки `evaluate_precomputed_entry_risk`, повторного AI-гейта, свежего стакана и `exec_rr >= 1.65`, и атомарная запись `_claim_ai_signal` (один раз на `analysis_id`).

---

## 5. Выполненные проверки и состояние живого контура

### 5.1. Конфигурация, тесты и отсутствие утечки

| Проверка | Команда / среда | Результат |
|---|---|---|
| Конфигурация безопасности | `make verify-config` | **PASS** (`[CONFIG_GUARD][OK]` для `dry_run` [20 пар] и `research` [BTC], `dry_run=True`, `mode=spot`, `live_keys=False`) |
| Каузальность `bear_recovery` | `test_bear_recovery_study.py` + полный прогон `20×4` | **PASS** (`total_diffs=0`, `486 260` строк) |
| Юнит-тесты `backend` + `mcp` | `pytest` (`backend`, 7 файлов, вкл. `test_ai_gate_provenance.py`, `test_mcp_server.py`, `test_risk_guard.py`, `test_config_guard.py`, `test_observability_admission.py`, `test_news_trade_policy.py`, `test_backend_readonly.py`) | **64 passed, 0 failed** |
| Юнит-тесты новостной прозрачности | `pytest` (`backend`, `test_news_scanner_transparency.py`) | **13 passed, 0 failed** |
| Юнит-тесты `ai-worker` | `pytest` (`ai-worker`, `test_bear_recovery_study.py`, `test_post_drop_analyzer.py`) | **7 passed, 0 failed** |
| Юнит-тесты `freqtrade` стратегии | `pytest` (`freqtrade`, `test_news_false_blocks_and_confluence.py`, `test_strategy_ai_initiator.py`) | **29 passed, 0 failed** |
| Типизация фронтенда | `docker compose exec -T frontend pnpm exec tsc --noEmit` | **exit 0** (0 ошибок) |
| Lookahead индикаторов | `freqtrade recursive-analysis` (`BTC/USDT`, `4h`, `20260101-20261206`, startup `200`, `400`) | **exit 0**, `No lookahead bias on indicators found` (`ema50: -0.001%/-0.000%`, `rsi14: -0.000%/0.000%`, `ema20: -0.000%/-`, `bb_z: -0.000%/-0.000%`, `adx14: 0.000%/0.000%`) |

### 5.2. Состояние живых сервисов (`2026-12-10 03:27 МСК`)

- Контейнеры перезапущены (`backend`, `ai-worker`, `risk-collector`, `freqtrade`): `docker compose ps` показывает статус **`healthy`** (`postgres`, `backend`, `ai-worker`, `freqtrade`, `frontend`) и `Up` (`risk-collector`, `gemini-proxy`).
- Переключение `ai_signal_mode` на `"hybrid"` зафиксировано аудитом в `app.risk_events` от оператора `diflector_mcp` (`2026-12-10 03:27:09 МСК`).
- Живые HTTP-проверки на `127.0.0.1:8100`:
  - `GET /healthz`: `status="ok"`, `database="ok"`, `config_guard_ok=true`, `dry_run=true`, `trading_mode="spot"`, `read_only_api=true`.
  - `GET /api/v1/portfolio/sleeves`: `total_wallet_usdt=200.0`; все 5 рукавов присутствуют (`40.0 USDT` каждый), `s5_ai_direct` имеет `max_slots=2` и уже зафиксировал первую проверку (`shadow_or_taken_signals_24h=1`).
  - `GET /api/v1/risk/admission`: `state="ready"`, `risk_ready=true`, `operator_entries_enabled=true`, `kill_switch_active=false`, `ai_signal_mode="hybrid"`; `last_entry_decision` уже отразил fail-closed проверку устаревшего `ai_132` (`XRP/USDT`, `2026-12-10 03:27:13 МСК`).
  - `GET /api/v1/ai/gate/BTC-USDT?entry_type=technical` и `?entry_type=ai`: оба возвращают `mode="hybrid"`.
- Логи `freqtrade`, `backend`, `risk-collector`, `ai-worker`: стратегия `MultiSleeveDryRunStrategy` активна, `[CONFIG_GUARD][OK]`, `risk_collector` стабильно сохраняет контекст (`#23031`, `#23032`, `equity=200.0`). Внешний факт среды в логах `ai-worker` (`03:26 МСК`): квота `gemini-3.8-flash` (20 RPD) временно исчерпана до `10.12.2026 11:00 МСК`, fallback `gemini-3.5-flash-lite` отдавал временный `503 UNAVAILABLE`, а `coindesk` RSS — `429` с бэкоффом до `03:41 МСК`. При деградации внешних AI/новостных источников гейт корректно работает в режиме fail-closed (`s1/s2/s4` и сопровождение открытых сделок не блокируются, а `s3` и `s5_ai_direct` безопасны от непроверенных входов).

---

## 6. Ограничения и напоминания по безопасности

1. Исторические бэктесты `R1..R7`, `B0/B1`, а также прохождение юнит-тестов и `recursive-analysis` **не гарантируют будущую доходность** и **не являются разрешением на запуск live-торговли**.
2. Режим остаётся строго исследовательским и симуляционным (`Bybit Spot`, `dry_run: true`, `dry_run_wallet: 200 USDT`).
3. Среда LLM-провайдера подвержена дневным квотам и временным отказам `503`; при недоступности свежего `AI BUY` в течение 20 минут или при `risk_check_passed=False` рукав `s5_ai_direct` осознанно остаётся без новых входов до появления валидного сигнала.
