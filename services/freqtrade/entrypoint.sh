#!/usr/bin/env bash
set -euo pipefail

# Собираем все переданные --config / -c аргументы для обязательной проверки безопасности
CONFIG_ARGS=()
ARGS=("$@")
i=0
while [ $i -lt ${#ARGS[@]} ]; do
  arg="${ARGS[$i]}"
  if [ "$arg" = "--config" ] || [ "$arg" = "-c" ]; then
    next_idx=$((i + 1))
    if [ $next_idx -lt ${#ARGS[@]} ]; then
      CONFIG_ARGS+=("--config" "${ARGS[$next_idx]}")
    fi
  elif [[ "$arg" == --config=* ]]; then
    CONFIG_ARGS+=("--config" "${arg#--config=}")
  fi
  i=$((i + 1))
done

# Для запуска trade/backtesting/dry-run обязательна проверка config_guard
if [ ${#CONFIG_ARGS[@]} -gt 0 ]; then
  python -m tradeai_shared.config_guard "${CONFIG_ARGS[@]}" --env "${TRADEAI_ENV:-dry_run}"
elif [ "${1:-}" = "trade" ]; then
  echo "[CONFIG_GUARD][FAIL] Запуск 'trade' без явного --config запрещён." >&2
  exit 1
fi

exec freqtrade "$@"
