# Технический аудит новостной нейросети, словарных правил и AI-сканера TradeAI

**Дата аудита:** 06.12.2026 09:10 МСК
**Охваченные модули:** `news_engine.py`, `news_symbols.py`, `news_trade_events.py`, `news_event_policy.py`, `news_trade_risk.py`, `news_advisory.py`, `ta_engine.py`, `market_scanner.py`, `ai_analysis_service.py`, `ai_signal_gate.py`, `routers/ai.py`, `routers/news.py`, `main.py` (`ai-worker`).

---

## 1. Как работает контур новостей (две независимые нейросетевые ветки + правила)

### 1.1. Сбор, санитизация и привязка пар (`news_engine.py`, `news_symbols.py`)
1. Каждые `300` секунд (`AI_NEWS_INTERVAL_SECS`) `ai-worker` опрашивает **6 источников**: `fear_and_greed` (alternative.me), `bybit_announcements`, `coindesk`, `cointelegraph`, `decrypt`, `theblock`.
   - На 06.12.2026 08:55 МСК все 6 источников `ok`, всего собрано `381` запись (`coindesk`: 106, `theblock`: 101, `decrypt`: 75, `bybit_announcements`: 52, `cointelegraph`: 41, `fear_and_greed`: 6).
2. `sanitize_untrusted_text()` вырезает HTML-теги, управляющие символы и паттерны prompt-injection (EN/RU), обрезает заголовок до `240`, описание до `400`, комбинированный текст до `500` символов.
3. Время публикации проверяется строго (`publication_time_verified = True` только если дата валидна, имеет часовой пояс и не в будущем; для `bybit_announcements` берётся строго `publishTime`, а не `dateTimestamp`). Доля записей с подтверждённым временем — `250 / 381` (`65.6%`).
4. `extract_related_symbols()` сопоставляет слова по регулярным выражениям (отличая `Bitcoin Cash` от `Bitcoin`, и требуя заглавный регистр для неоднозначных тикеров `LINK/NEAR/OP/UNI/DOT/FIL`).

### 1.2. Проблема №1: Ложные словарные блокировки (`keywords_v2` + дублирование в `routers/ai.py`)
Поверх новостей работают словарные регулярки `_HIGH_IMPACT_RE`, `_NEGATIVE_RE`, `_POSITIVE_RE` (`NEWS_RULE_VERSION = "keywords_v2"`), результаты сохраняются в `app.news_rule_assessments` (`231` оценка).
Критическая архитектурная проблема: в `services/backend/tradeai_backend/routers/ai.py` (строки `112–136`) **одновременно** с верифицированным контуром `Qwen` (`load_news_trade_risk`) остался старый SQL-запрос `neg_news`, который жёстко блокирует вход на 6 часов при любом совпадении `impact = 'high'` и `sentiment = 'negative'` по таблице `keywords_v2` / `news_items`.

**Фактический аудит всех 4 срабатываний `keywords_v2` (`high + negative + whitelist`) в БД:**
1. **`#13358`** (`theblock`): *«JPMorgan says bitcoin short covering has begun after ‘extreme’ bearish positioning»* — слова `ETF outflows`, `bearish`. Статья про закрытие шортов (скорее бычий сигнал), а не фундаментальный риск; **ложная блокировка `BTC/USDT`**.
2. **`#8989`** (`decrypt`): *«The Record Bitcoin ETF Exodus Isn’t Entirely What It Looks Like, Analysts Say»* — аналитический разбор методологии оттоков. **Ложная блокировка `BTC/USDT`**.
3. **`#8318`** (`decrypt`): *«You've Been Served: Binance Sends Court Orders to Hackers Using Bitcoin Dust»* — слова `Hackers`, `hack`. Юридическое уведомление Binance хакерам через dust-транзакции, а не взлом Bitcoin. **Ложная блокировка `BTC/USDT`**.
4. **`#7820`** (`coindesk`): *«Binance serves North Korean hackers a court order via 23,444 tiny bitcoin payments»* — аналогично (дубль другой ленты). **Ложная блокировка `BTC/USDT`**.

Дополнительно в наследии `app.news_items` (`keywords_v1`) таким же образом ложно помечалась статья `#4089` (*«Binance dusts thousands of bitcoin addresses with court orders tied to $6.4 billion hack»*). Итого среди привязанных к whitelist `high+negative` записей `keywords_v2` **4 из 4 (100%) оказались ложноположительными**. А среди непривязанных (`syms=[]`, `15` штук) регулярно срабатывают шумовые слова: `GPT-6.2 Astra Cracked ... Hacking Test`, `If an AI Helps Hack Your Company`, `FinCEN delays U.S. transfer ban`, `unemployment rate dropped`.

### 1.3. Ветка торгового риск-фильтра на нейросети (`news_trade_events.py` + `news_event_policy.py`, `qwen_event_v4`)
- Модель: локальная `qwen3:4b-instruct-2507-q4_K_M` в Ollama (`/api/chat`, `temperature=0.1`, `num_ctx=2048`, `num_predict=512`, JSON Schema `NewsEventAnalysis`, TTL свежести health-пробы `3` минуты).
- На `qwen_event_v4` (`38` готовых оценок на 06.12.2026) архитектура работает по принципу: Qwen извлекает `(symbol, event, claim, relation, importance, evidence_quote, reason)`, а Python-верификатор `evaluate_news_event()` проверяет подлинность цитаты в заголовке/саммари, наличие тикера и ключевых слов события, отсутствие отрицаний и сомнительной модальности (`may/could/might`).
- **Обнаруженные причины 0 подтверждённых блоков и 8 избыточных `uncertain` в реальном архиве:**
  1. **Неполный промпт в `build_event_prompt()`:** перечисляет только 5 из 13 допустимых событий схемы (`hack`, `delisting`, `asset_sale`, `etf_approval`, `market_move`), из-за чего Qwen «натягивает» неподходящие метки: подачу заявки на ETF (`Fidelity files for NEAR ETF`, `#24319`) называет `etf_approval`, покупку 521 BTC (`Twenty One has acquired 521.14 BTC`, `#25531`) называет `asset_sale`, квантовые апгрейды (`#18704` Ethereum quantum security) — `hack`.
  2. **Блокировка из-за `uncertain` на позитивных/нейтральных новостях:** `evaluate_news_event()` не видит слова `approved` в цитате `files for ... ETF` (`#24319`) → ставит `action="uncertain"`, а `news_trade_risk.py` (строка 94) **кладёт ANY `uncertain` в словарь `blocked`**! Таким образом позитивная новость о заявке Fidelity на NEAR ETF заблокировала покупки `NEAR/USDT`.
  3. **Конфликт слова `liquidation`:** маржинальные ликвидации трейдеров по займам/фьючерсам (`#24703`, `#22542` Trump Media loan liquidation risk) Qwen верно классифицировал как `market_move`, но `news_event_policy.py` (строка 130) проверяет все `_EVENT_PATTERNS` для `_NEGATIVE`, где `insolvency` содержит `\bliquidation\b`, превращая ценовое движение в `uncertain` → вето по `BTC/USDT`.
  4. **Узкое исключение квантовых апгрейдов:** `_QUANTUM_SECURITY_UPGRADE` ловил только `quantum-safe`/`quantum-resistant`, пропустив `#18704` (`quantum security`).
  5. **Затирание причины в `resolve_news_event_decisions()`:** даже при одном элементе `uncertain` его точная причина затиралась общей фразой `«Противоречивые или неподтверждённые выводы Qwen»`.

### 1.4. Справочная ветка нейросети + наблюдение за ценой (`news_advisory.py`, `grounded_v5_compact`)
- Модель: та же `qwen3:4b-instruct-2507-q4_K_M` (`num_ctx=4096`, `num_predict=1024`, строгая проверка русского языка `_require_russian`).
- Изолирована от торгового гейта (что защищено тестом `test_model_advisory_and_future_prices_are_not_read_by_trade_gate`).
- **Критическое наблюдение из БД (`app.news_advisory` и `app.news_price_observations`):**
  - В текущей версии `grounded_v5_compact` из `150` готовых новостей при разборе активов модель вернула `direction = "uncertain"` в **`109` случаях из `110`** (`99.1%`), `negative` — **1 раз**, `positive` — **0 раз**!
  - Причина: системный промпт жёстко инструктирует модель ставить `direction="uncertain"` и `strength=null` при любом сомнении, а `4B`-модель на коротких RSS-выжимках (240+400 символов) выбирает безопасный ответ `uncertain`.
  - В итоге в `app.news_price_observations` по всем 4 горизонтам (`15м`, `60м`, `240м`, `1440м`) из `130` завершённых наблюдений **`129` (`99.2%`) имеют `predicted_direction = 'uncertain'`** и `comparable = 0`, то есть статистика точности новостных прогнозов фактически не накапливается (имеет всего 1 направленное наблюдение).

---

## 2. Как работает Market Scanner и AI-анализатор (`market_scanner.py`, `ta_engine.py`, `ai_analysis_service.py`)

### 2.1. Пайплайн Market Scanner (каждые 600 секунд + перед 4h автоанализом)
1. Одним batch-запросом `GET /v5/market/tickers?category=spot` сканер забирает цены, 24ч оборот в USDT и `bid1/ask1` спред; параллельно по 20 парам загружаются 220 свечей `4h` (`/v5/market/kline`).
2. `compute_ta_snapshot()` удаляет незакрытую свечу (`drop_unclosed_candles`) и считает strictly-causal индикаторы: `EMA(9/20/50/100/200)`, `SMA(50/200)`, `RSI(14)`, `StochRSI`, `MACD`, `Bollinger Bands(20,2)`, `ATR(14)`, `ADX(14)`, `VWAP(20)`, `OBV delta(10)`, `volume z-score`, поддержку/сопротивление по *предшествующим* 20 барам и 24-барную дивергенцию RSI.
3. `score_pair_snapshot()` начинает от базового балла `50.0` и детерминированно добавляет/вычитает очки (`uptrend +14`, `downtrend -14`, `high_volatility -6`, `breakout +12`, `breakdown -12`, `macd +7`, `oversold +8`, `overbought -7`, `bull_div +9`, `bear_div -9`, `volume_spike +2/+8`, `above_vwap +4`, `wide_spread -15`, `low_liquidity <5M -12`).

### 2.2. Почему в текущем цикле автоанализ и режим `signal` «ослепли»
1. **Штраф `-12` за `< 5M USDT` и жёсткий отбор `score >= 52.0` (`ai_analysis_service.py:690`):**
   - В фазе падения рынка (run `#804`, 06.12.2026 09:00 МСК) все 20 пар имеют `downtrend (-14)` и `high_volatility (-6)`, т.е. старт фактически равен `30.0` (или `38.0` при `RSI <= 32`), плюс пары `< 5M` (`AVAX, UNI, DOT, XLM, BCH, ICP, FIL, OP`) теряют ещё `-12` (падают до `18–26`).
   - Максимальный балл по всему рынку — **`38.0`** (`0 / 20` пар достигли `52.0`). Поэтому плановый автоанализ в `09:00 МСК` и каждые 4 часа **не находит ни одного кандидата** из сканера.
2. **Узкое окно исполнения `TICKER_MAX_AGE = 20 минут` (`market_freshness.py`):**
   - Автоанализ в `signal`-режиме ограничивает `expires_at <= ticker_at + 20 минут`. Если за эти 20 минут свечной слот или стакан не совпали (или был высокий спред / провален `R:R >= 2.0`), сигнал навсегда протухает и больше никогда не используется.
3. **Итог на реальном архиве (`104` разбора Gemini):**
   - `13` `BUY`-сигналов: `6` отсеяны на `risk_check` (`R:R < 2.0` или отсутствие снимка), ещё `6` `OP/USDT` отсеяны по `volume_24h < 5M` (`0.4–0.8M USDT`), `1` истёк по TTL. Фактические сделки в `dry-run` — **`0`**.
