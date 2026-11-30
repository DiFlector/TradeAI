# Спецификация рынка Bybit Spot (корзина из 10 пар)

Дата проверки: `2026-11-30` (публичный endpoint `GET https://api.bybit.com/v5/market/instruments-info?category=spot`, без API-ключей).

## Фактические параметры инструментов (`BTC/USDT` и whitelist)

Все 10 пар из `configs/dry_run/freqtrade.config.json` активны (`status = Trading`) на Bybit Spot:

| Пара (Freqtrade) | `symbol` | `status` | `tickSize` | `basePrecision` | `minOrderQty` | `minOrderAmt` (USDT) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `BTC/USDT` | `BTCUSDT` | `Trading` | `0.1` | `0.000001` | `0.000001` | `5` |
| `ETH/USDT` | `ETHUSDT` | `Trading` | `0.01` | `0.00001` | `0.00001` | `5` |
| `SOL/USDT` | `SOLUSDT` | `Trading` | `0.01` | `0.0001` | `0.0001` | `5` |
| `XRP/USDT` | `XRPUSDT` | `Trading` | `0.0001` | `0.01` | `0.01` | `5` |
| `DOGE/USDT` | `DOGEUSDT` | `Trading` | `0.00001` | `0.1` | `0.1` | `5` |
| `ADA/USDT` | `ADAUSDT` | `Trading` | `0.0001` | `0.01` | `0.01` | `5` |
| `LINK/USDT` | `LINKUSDT` | `Trading` | `0.001` | `0.001` | `0.001` | `5` |
| `AVAX/USDT` | `AVAXUSDT` | `Trading` | `0.001` | `0.001` | `0.001` | `5` |
| `LTC/USDT` | `LTCUSDT` | `Trading` | `0.01` | `0.00001` | `0.00001` | `5` |
| `SUI/USDT` | `SUIUSDT` | `Trading` | `0.0001` | `0.01` | `0.01` | `5` |

- Верхние лимиты `BTC/USDT`: `maxOrderQty = 230` BTC, `maxOrderAmt = 8 000 000` USDT.
- Текущий `stake_amount = 100 USDT` в `dry_run` проходит `minOrderAmt = 5 USDT` с запасом.
- Режим счёта на Bybit — **Unified Trading Account (UTA)**; для соблюдения правил проекта (`trading_mode: spot`, без плеча и шорта) на субаккаунте Bybit должна быть отключена спотовая маржа (Margin Trading / Borrow).

## Комиссии и издержки (базовые допущения симуляции)

- **Стандартная комиссия Bybit Spot Non-VIP**: Maker `0.10%`, Taker `0.10%` ([Bybit Fee Schedule](https://www.bybit.com/en/help-center/article/Trading-Fee-Structure)).
- **Консервативная ставка в Freqtrade backtest / dry-run**: `fee = 0.001` (`0.10%` на каждую сторону, `0.20%` round-trip).
- **Сценарный анализ спреда и проскальзывания** (OHLCV не содержит стакана и реального исполнения):
  - Базовый сценарий: `0.10%` комиссия + `0.05%` спред/проскальзывание на сторону (`0.30%` round-trip).
  - Стресс-сценарий: `0.10%` комиссия + `0.15%` спред/проскальзывание на сторону (`0.50%` round-trip).

## Воспроизводимый backtest и аудит утечек на Bybit Spot (`2026-11-30`)

- **Стратегия:** `LiquiditySweepBasketStrategy` (`4h` + `1d` режим `BTC/USDT`), конфиг `configs/research/basket_sweep_4h.config.json`, 10 пар, `dry_run_wallet = 1000 USDT`, `stake_amount = 100 USDT`, `max_open_trades = 10`.
- **Период:** `2023-07-01` — `2026-11-29` (первые 6 месяцев с `2023-01-01` оставлены на прогрев индикаторов и листинг `SUI/USDT`).

| Сценарий издержек | Сделок | Win Rate | Чистая прибыль | Max DD (closed / wallet) | Sharpe / Calmar |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Базовый (`fee = 0.10%` на сторону, `0.20%` RT)** | 292 | 46.2% (135/157) | `+326.12 USDT` (`+32.61%`) | `12.56%` / `13.19%` | `0.76` / `3.79` |
| **Стресс (`fee = 0.25%` на сторону, `0.50%` RT)** | 292 | 43.5% (127/165) | `+241.38 USDT` (`+24.14%`) | `13.18%` / `13.69%` | `0.58` / `2.70` |

- **Разбивка базового бэктеста по годам:**
  - `2023` (с июля): 5 сделок, `+1.05 USDT` (PF `1.18`, Win `40.0%`)
  - `2024`: 98 сделок, `+20.50 USDT` (PF `1.08`, Win `40.8%`)
  - `2025`: 113 сделок, `+168.28 USDT` (PF `1.68`, Win `46.0%`)
  - `2026` (до 29.11): 76 сделок, `+136.29 USDT` (PF `2.28`, Win `53.9%`)
- **Аудит утечек (`2025-11-01` — `2026-11-29`):**
  - `recursive-analysis`: **пройден чисто** (`No variance on indicator(s) found due to recursive formula`, `No lookahead bias on indicators found`, `ema50: -0.001%`, `rsi14: 0.000%`).
  - `lookahead-analysis`: `biased_entry_signal_count = 0`, `biased_exit_signal_count = 0` на 20 проверенных сделках; флаг `biased_indicators` (`sweep_breadth`, `min_breadth_req`, `eff_breadth_req`, `enter_long`) вызван известной особенностью Freqtrade `lookahead-analysis`, который при пересчёте отдельной сделки передаёт `whitelist` из 1 пары вместо 10, меняя кросс-парный порог `min(2, len(whitelist))`. Реального заглядывания в будущее по свечам нет.

## Ограничения

- Исторические результаты симуляции на OHLCV **не являются прогнозом будущей доходности** и не моделируют реальный стакан, ликвидность и частичное исполнение.
- Перед любым обсуждением Этапа 6 (live) необходимо накопить непрерывное наблюдение `dry-run` на Bybit (минимум 30 дней и достаточное число сигналов).
