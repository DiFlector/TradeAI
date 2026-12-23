# Итоговый отчёт: апгрейд Qwen-новостей, 200 USDT Dry-Run, Meta-Labeling ML и деривативы Bybit V5, расширение новостной базы

**Дата:** 06.12.2026 `14:50 МСК` (`Europe/Moscow`, `UTC+3`)  
**Контур:** строго `Bybit Spot` + `dry_run: true` (без реальных ордеров, без торговых ключей, без плеча/шортов).  
**Эксперименты в БД (`app.experiments`):** `id=252..255` (общее число записей увеличено с `172` до `176` без удаления прежних строк).  

---

## 1. Переработка промптов Qwen (`news_advisory` -> `grounded_v6_directional` и `news_trade_events` -> `qwen_event_v5`)

### Что изменено
- **Справочная оценка новостей (`services/ai-worker/tradeai_ai_worker/news_advisory.py`):**
  - Версия обновлена до `grounded_v6_directional`.
  - Промпт переработан для локальной модели `qwen3:4b-instruct-2507-q4_K_M`: заданы явные критерии `positive`, `negative`, `neutral` и `uncertain`, чтобы модель не уходила в «вечный отказ» на явных фактах роста, падения, ETF-притоков или нейтральных отчётов, сохраняя при этом строгую привязку к тексту.
  - В `_ground_asset` добавлена нормализация типографских символов (умные кавычки `“...”`/`«...»`, длинные/короткие тире, апострофы), чтобы реальные цитаты не сбрасывались в `uncertain` из-за форматирования.
  - Устранена синтаксическая ошибка скобок в SQL-выборке `_claim_news` (`OR a.analysis_version <> :version)))`) и добавлен юнит-тест баланса скобок.
- **Классификация торгового риска (`services/shared/tradeai_shared/news_event_policy.py`, `services/ai-worker/tradeai_ai_worker/news_trade_events.py`, `micro_spot_news_study.py`):**
  - Версия повышена до `qwen_event_v5`; в `build_event_prompt()` явно закреплено возвращать `{"events": []}` для общих мнений, прогнозов, промо-акций, лотерей и турниров.
  - Историческое исследование `micro_spot_news_study.py` обновлено на чтение актуальной `NEWS_EVENT_VERSION` с fallback на `qwen_event_v4`.

### Подтверждённые результаты в PostgreSQL (`14:50 МСК`)
| Версия `news_advisory` | `positive` | `negative` | `neutral` | `uncertain` | Без активов `(no_assets)` | Доля направленных (`не uncertain`) среди оценённых активов |
|---|---:|---:|---:|---:|---:|---:|
| `grounded_v5_compact` (до изменений) | 0 | 1 | 0 | 109 | 48 | **0.9%** (`1 / 110`) |
| `grounded_v6_directional` (после) | 6 | 1 | 3 | 1 | 11 | **90.9%** (`10 / 11`, лишь 1 `uncertain`) |

- **Примеры реальной разметки `grounded_v6_directional`:**
  - `#50156` (`theblock`, ранее в `v5` было `uncertain`) -> `BTC/USDT: positive (strength=6, impact=low)`.
  - `#65788` (`forklog`, русскоязычная): *«Биткоин отыграл часть потерь...»* -> `BTC/USDT: positive (k=6)`, `ETH/USDT: neutral (k=0)`.
  - `#68747` (`forklog`, русскоязычная): *«Гарлингхаус назвал квантовую защиту XRP Ledger приоритетом...»* -> `XRP/USDT: positive (k=6)`.
  - `#71383` (`tg_wublockchain`): *«Elon Musk Says “True” to Claim Bitcoin Is Extremely Secure...»* -> `BTC/USDT: positive (k=6)` с подтверждённой нормализацией умных кавычек.
  - `#71384` (*«CoinEx Founder Predicts Bitcoin Could Bottom at $20,000–$30,000»*) -> консервативно `BTC/USDT: uncertain` (прогноз без факта события).
  - Непрофильные заголовки (`Meta`, `YouTube`, отсрочка `MEXC`) корректно получили `assets: []` без выдуманных тикеров.
  - **Языковой фильтр сработал штатно:** `#71386` (пояснение не на русском языке) был отклонён до записи в базу.
- **`qwen_event_v5` и `tradeai_get_news_trade_risk`:** `state = "ready"`, `blocked = {}` (`exit_signals = []`), обработано 4 свежие записи (`status = 'ready'`, 0 ложных блокировок — например, новость о фиксации `$9B` убытков классифицирована как `market_move` без ложного блока `hack`/`insolvency`).
- **Наблюдение последующих цен (`app.news_price_observations`):** всего `580` записей (`516` завершены — по `129` прежним `uncertain`-предсказаниям и `1` `negative` на 4 горизонтах `15m/60m/240m/1440m`; ещё `64` новые направленные оценки находятся в ожидании закрытия горизонтов).

---

## 2. Meta-Labeling ML + исторические деривативы Bybit V5 (`Set A` vs `Set B`)

### Загруженные публичные данные деривативов Bybit V5
- Скрипт `scripts/fetch_bybit_derivatives_2026_12_06.py` скачал из публичных read-only эндпоинтов Bybit V5 (`category=linear`, без API-ключей) историю за **`2023-06-15 .. 2026-12-06 UTC`** по **всем 20 парам whitelist** в `docs/datasets/bybit_derivatives/`:
  - `funding/history`: по **`3 812`** записей на каждую пару;
  - `open-interest (4h)`: по **`7 623`** записей на каждую пару;
  - `account-ratio (4h)`: по **`7 623`** записей на каждую пару;
  - Целостность по `manifest.json`: **0 дубликатов, `monotonic_increasing = True` у 20/20 пар**, покрытие кандидатов **100.0%**.

### Причинно-корректная методология и аудит утечек (`meta_labeling_study.py`)
- **Каузальное выравнивание:** точка решения по 4ч свече `date` — момент её закрытия `decision_ts = date + 4h`; `funding` берётся при `funding_ts <= decision_ts`, а `oi4h` и `ls4h` сдвинуты на `+4h` (`avail = date + 4h <= decision_ts`) через `merge_asof(direction="backward")`.
- **Prefix-invariance тест (`cutoff = 2025-06-15 00:00 UTC`):** **`causality_diffs = 0`**, **`max_abs_diff = 0.0`** по всем **`45`** вычисляемым признакам (проверено на 5 парах, включая `BTC`, `ETH`, `SOL`, `SUI`, `LINK`).
- **Purged Walk-Forward (`purge + embargo = 120 часов`):** обучающая выборка строго `exit_time <= f_start - 120ч`, скейлер и импьютер обучаются строго внутри фолда на `train`. **`leakage_violations = 0` на всех 12 прогонах.**
- **Кандидаты и разметка:** реальные кандидаты входа `DualRegime_5M_S4` (`N = 1 913`: `1 511` Dev 2024–2025, `192` замороженный 2026 OOS; `pos_rate = 44.8%`) и `DualRegime_2M_S4` (`N = 2 036`: `1 558` Dev, `228` OOS; `pos_rate = 44.7%`) при stress-издержках **`0.25%/сторону`** (`0.50%` на круг) и реальных ограничениях лота/номинала Bybit Spot (`min_notional = 5 USDT`).
- **Наборы признаков:** `Set A` (`24` признака: OHLCV + структура + BTC 1d/4h + Fear & Greed) против `Set B` (`46` признаков: `Set A + 22` признака Funding, OI, Long/Short по паре и рынку).

### Классификационные метрики: Dev OOF (2024–2025) vs Замороженный 2026 OOS (`DualRegime_5M_S4`)
| Набор и модель | Dev OOF AUC | Dev Brier Skill | 2026 OOS AUC | 2026 OOS Brier (vs Const `0.2513`) | Top-50% vs Bot-50% доходность 2026 OOS | Фолды по полугодиям (`24H1 / 24H2 / 25H1 / 25H2 / 26OOS`) |
|---|---:|---:|---:|---:|---:|---|
| `Set A` · `LogisticRegression` | `0.5248` | `-0.0566` | **`0.7473`** | `0.2116` (`+0.1581`) | `+3.608%` vs `-1.104%` | `0.527 / 0.440 / 0.634 / 0.571 / 0.737` |
| `Set A` · `LightGBM` | `0.4686` | `-0.0993` | `0.6855` | `0.2203` (`+0.1234`) | `+2.742%` vs `-0.238%` | `0.496 / 0.410 / 0.515 / 0.521 / 0.673` |
| `Set A` · `MetaMLP` | `0.5300` | `-0.0308` | `0.6364` | `0.2322` (`+0.0761`) | `+1.914%` vs `+0.590%` | `0.468 / 0.449 / 0.620 / 0.612 / 0.623` |
| `Set B` · `LogisticRegression` | `0.5234` | `-0.1010` | **`0.7496`** | **`0.2110`** (`+0.1604`) | `+3.381%` vs `-0.877%` | `0.537 / 0.420 / 0.672 / 0.551 / 0.752` |
| `Set B` · `LightGBM` | `0.4924` | `-0.0782` | **`0.7138`** | `0.2165` (`+0.1384`) | `+2.828%` vs `-0.324%` | `0.466 / 0.444 / 0.568 / 0.560 / 0.701` |
| `Set B` · `MetaMLP` | `0.5207` | `-0.0820` | `0.5430` | `0.2785` (`-0.1082`) | `+1.073%` vs `+1.431%` | `0.457 / 0.417 / 0.619 / 0.625 / 0.528` |

- **Вклад деривативов (`Set B − Set A` в 2026 OOS):**
  - В `LightGBM` добавление Funding/OI/LS дало прирост **`+0.0283 AUC`** на `5M` (`Brier -0.0038`) и **`+0.0138 AUC`** на `2M` (`Brier -0.0033`), а в Топ-10 признаков `LightGBM` (`5M`) вошли `btc_oi_chg_24h`, `btc_funding_rate`, `btc_ls_buy_ratio`, `funding_ma21`, `mkt_neg_funding_share`.
  - В `LogisticRegression` эффект около нуля (`+0.0023 AUC` на `5M`, `-0.0101` на `2M`).
  - В `MetaMLP` расширение с `24` до `46` признаков резко ухудшило OOS (`-0.0934 AUC` на `5M`) — классическое переобучение малой нейросети.

### Портфельное сравнение (`200 USDT`, ставка `10 USDT`, `20` слотов, `stress 0.25%/сторону`, `require_executable_stop = True`)
Порог вероятности `p_thr` отбирался **строго на Dev (2024–2025)** по Sharpe (без подглядывания в 2026).

| Стратегия / фильтр (`5M_S4`) | Порог (Dev) | Dev (2024–2025): Сделки / Доход / MaxDD / Sharpe / PF | 2026 OOS (`01.01–29.11`): Сделки / Доход / MaxDD / Sharpe / PF | Краш `6d` (`30.11–06.12`) | Perm `p` vs Baseline (2026 OOS) |
|---|---:|---|---|---|---:|
| **Без сделок (кэш)** | — | `0` / `0.00%` / `0.00%` | `0` / `0.00%` / `0.00%` | `0.00%` | — |
| **Buy & Hold BTC** (stress) | — | `+97.41%` / DD `32.03%` / Sharpe `0.95` | **`-32.79%`** / DD `39.52%` / Sharpe `-0.74` | **`-26.33%`** | — |
| **Baseline `DualRegime_5M_S4`** | без ML | `860` / `+$53.85 (+26.93%)` / DD `9.57%` / Sharpe `0.98` / PF `1.22` | `133` / `+$22.25 (+8.77%)` / DD `2.67%` / Sharpe `1.44` / PF `1.92` | `-0.59%` (4 сд.) | — |
| `LogReg Set A` (фильтр) | `0.44` | `548` / `+$59.33 (+29.67%)` / DD `7.66%` / Sharpe `1.37` / PF `1.42` | `102` / `+$22.78 (+8.78%)` / DD `2.65%` / Sharpe `1.54` / PF `2.24` | `-0.58%` (4 сд.) | `0.4645` (незнач.) |
| `LogReg Set A` (**Meta-Sizing**) | `0.6x/1.0x/1.3x` | `860` / `+$52.12 (+26.06%)` / DD `10.68%` / Sharpe `1.00` | `133` / `+$28.94 (+11.48%)` / DD `2.64%` / Sharpe `1.62` / PF `2.37` | — | — |
| `LightGBM Set B` (фильтр) | `0.44` | `485` / **`+$15.82 (+7.91%)`** / DD `13.15%` / Sharpe `0.40` | `90` / `+$29.47 (+13.65%)` / DD `1.65%` / Sharpe `2.01` / PF `3.19` | `-0.67%` (4 сд.) | `0.0509` |
| `LogReg Set B` (фильтр) | `0.44` | `412` / `+$22.95 (+11.47%)` / DD `10.69%` / Sharpe `0.59` | `108` / `+$21.37 (+9.59%)` / DD `3.11%` / Sharpe `1.46` / PF `2.08` | `-0.20%` (1 сд.) | `0.6963` |

- **На одном рукаве `50 USDT` (`stake = 6 USDT`, `5` слотов):** `Baseline 5M` дал `+$14.07 (+28.17%, DD 17.96%)` на Dev и `+$5.77 (+9.01%, DD 5.31%, PF 1.48)` в 2026 OOS; `LogReg Set A` дал `+51.44%` на Dev (DD `10.30%`) и `+8.82%` (PF `1.72`) в 2026 OOS; `LightGBM Set B` провалился на Dev (`+7.54%, DD 16.5%`), но показал `+16.20%` в 2026 OOS.

### Честный научный вывод по Meta-Labeling ML (`status = rejected` для автогейта)
1. **Вторичный Meta-Labeling на готовых кандидатах `DualRegime` качественно превосходит ML по всем свечам подряд:** когда обучающая выборка достигает `train_n >= 1000` (начиная с `2025_H1`), OOS AUC поднимается с `0.49–0.50` (`PatternMLP`/`LightGBM` по всем свечам) до **`0.63–0.75`** при строгом `diffs=0` и `leak=0`.
2. **Однако для автоматической блокировки сделок в боевой dry-run стратегии модель ОТКЛОНЕНА:**
   - На агрегированном `Dev OOF (2024–2025)` **все 12 прогонов имеют отрицательный `Brier Skill` (`-0.013..-0.145`)**, а ранняя выборка `2024_H1/2024_H2` давала AUC `0.40–0.53`.
   - `LightGBM Set B` потерял `-71%` прибыли на Dev (`+26.93% -> +7.91%`), что указывает на неустойчивость деревьев при смене бычьего рынка 2024 на медвежий 2026.
   - `LogReg Set A` в 2026 OOS дал почти такую же абсолютную прибыль, как базовый алгоритм (`+$22.78` vs `+$22.25`, permutation `p = 0.4645` — статистически неотличимо от шума), хотя `Meta-Sizing` выглядит перспективным направлением дальнейшего накопления статистики.
3. **Итог:** действующая логика `MultiSleeveDryRunStrategy` v3 в dry-run оставлена **без ML-блокировки**; база исторических деривативов и каузальный пайплайн сохранены для будущей проверки на живом потоке.

---

## 3. Переход Dry-Run на 200 USDT и безопасный минимум 6 USDT (`> 5 USDT` Bybit Spot)

- **`configs/dry_run/freqtrade.config.json`:** `dry_run: true`, `trading_mode: "spot"`, `dry_run_wallet: 200`, `stake_amount: 6`, `max_open_trades: 20`. Проверка `make verify-config` -> `[CONFIG_GUARD][OK]`.
- **`MultiSleeveDryRunStrategy.py` v3:** `SLEEVE_MAX_SLOTS = 5`, `MIN_SAFE_BYBIT_STAKE_USDT = 6.0`. Бюджет разделён на **4 изолированных рукава по `50.0 USDT`** (`s1_liq5m_softshock`, `s2_tiered_2m5m_softshock`, `s3_confluence_softshock`, `s4_top10m_softshock`).
  - При `minOrderAmt = 5.0 USDT` на всех 20 парах Bybit Spot вход от `6.0 USDT` гарантирует исполнимость даже максимального `-12%` стоп-лосса (`6.0 * 0.88 = 5.28 USDT > 5.0 USDT`).
- **Live-состояние (`14:50 МСК`):** `app.runtime_settings.max_open_trades = 20` (обновлено через `tradeai` MCP с аудитом `diflector_mcp`), `ai_signal_mode = "confluence"`, бейзлайн `app.dry_run_equity_baselines` `id=9` = `200.0 USDT`, `/api/v1/portfolio/sleeves` показывает `200.0 USDT` (`4 × 50.0 USDT`), `risk_admission.risk_ready = true`.

---

## 4. Расширенная база проверенных новостных источников (`15/15 ok`)

- В `services/ai-worker/tradeai_ai_worker/news_engine.py` подключены и работают **все 15/15 источников** (`fetched = 241` за цикл синхронизации, последний успешный опрос `14:45:32 МСК`):
  - **Биржевые и сентимент (2):** `bybit_announcements` (`20`), `fear_and_greed` (`1`).
  - **Базовые и новые RSS (9):** `coindesk` (`20`), `cointelegraph` (`20`), `decrypt` (`20`), `theblock` (`20`), `dlnews` (`20`), `bitcoinmagazine` (`10`), `unchained` (`10`), `forklog` (`20`, RU), `sec_press` (`20`, регуляторика США).
  - **Публичные Telegram-каналы через web-ленту `t.me/s/` и санкционированный прокси `TELEGRAM_HTTPS_PROXY` (4):** `tg_wublockchain` (`15`), `tg_tree_of_alpha` (`15`), `tg_unfolded` (`15`), `tg_binance_ann` (`15`). Никакие защиты/CAPTCHA не обходятся; в парсере очищаются хвостовые рекламные ссылки.
- **Кириллическое сопоставление тикеров (`services/shared/tradeai_shared/news_symbols.py`):** добавлен словарь `PAIR_CYRILLIC_STEMS` с негативным lookahead для разделения `биткоин` (`BTC`) vs `биткоин кэш` (`BCH`) и исключением ложных срабатываний от слова *«эфир»* (*«в прямом эфире»*).
- **Отклонённые при аудите кандидаты (не подключались):** `CryptoSlate` и `AMBCrypto` (`HTTP 403` / антибот), `Cointelegraph RU` (`410 Gone`), `Wu Blockchain Substack` (таймаут SSL), `Blockworks` и `Rekt` (устаревшие фиды с зимы/весны 2026), `TG Whale Alert` (перегрузка очереди 6ч лимита Qwen массой транзакционных алертов), `TG Incrypted` и `TG Watcher.Guru` (мемы/промо/кликбейт), `TG CoinDesk/Cointelegraph/Bybit Ann/ForkLog` (дубликаты или голые ссылки без текста).

---

## Проверки и ограничения

- `make verify-config`: `[CONFIG_GUARD][OK]` для `dry_run` и `research`.
- `tests/test_news_false_blocks_and_confluence.py` (в контейнере `freqtrade`): **`11/11 OK`** (`11.95s`).
- Регрессия `backend` (`pytest_runner.py` на `test_news_trade_policy`, `test_ai_gate_provenance`, `test_risk_guard`, `test_config_guard`): **`29/29 passed`**; проверка `evaluate_ai_gate_for_symbol` (`news_advisory` / `news_price_observations` не читаются в гейте): **`OK`**.
- Регрессия `ai-worker` (`test_news_scanner_transparency`, `test_data_quality`): **`15/16 passed`** внутри `ai-worker` (единственный тест импорта `tradeai_backend.routers.ai`, требующий зависимостей `backend`, проверен напрямую в `backend` -> **`OK`**, итого все `16/16` проверок подтверждены раздельно по контейнерам).
- `pnpm exec tsc --noEmit` (в контейнере `frontend`): **0 ошибок (exit 0)**.
- `codebase_memory.index_repository` (`/srv/tradeAI`, `mode="full"`): индекс обновлён (`4 298` узлов, `11 336` рёбер).
- **Ограничения:** исторический бэктест и симуляции на `200 USDT`/`50 USDT` оценивают стратегию при гипотезе исполнения по `open` следующей 4ч свечи и фикс. стресс-комиссии `0.25%/сторону`; они **не являются гарантией будущей доходности** и служат исключительно базой для безопасного наблюдения в `dry_run`.
