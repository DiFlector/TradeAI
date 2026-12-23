import { formatMskDateTime, type PortfolioSummary } from "@/lib/api"

interface PortfolioPositionsTableProps {
  portfolio: PortfolioSummary | null
}

export function PortfolioPositionsTable({ portfolio }: PortfolioPositionsTableProps) {
  const openTrades = (portfolio?.trades ?? []).filter((t) => t.is_open)
  const cashSharePct =
    portfolio && portfolio.total_balance > 0
      ? ((portfolio.free_balance / portfolio.total_balance) * 100).toFixed(1)
      : "—"

  return (
    <section className="space-y-3 border border-border bg-card p-4">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border pb-2.5">
        <div>
          <h2 className="text-sm font-semibold">Детализированный портфель и ограничения позиций</h2>
          <p className="font-mono text-[11px] text-muted-foreground">
            Свободно: {portfolio ? `${portfolio.free_balance.toFixed(2)} ${portfolio.stake_currency} (${cashSharePct}%)` : "—"} ·
            Позиций: {portfolio ? `${portfolio.active_trades_count} / ${portfolio.max_open_trades}` : "—"} ·
            Лимит дневного убытка: {portfolio?.max_daily_loss_pct != null ? `${portfolio.max_daily_loss_pct}%` : "—"} ·
            Макс. просадка: {portfolio?.max_drawdown_pct != null ? `${portfolio.max_drawdown_pct}%` : "—"}
          </p>
        </div>
      </div>

      {openTrades.length === 0 ? (
        <div className="border border-border/70 bg-background p-4 text-xs text-muted-foreground">
          {portfolio ? "Открытых спотовых позиций сейчас нет." : "Данные портфеля недоступны."}
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-border bg-muted/40 font-mono text-[11px] uppercase text-muted-foreground">
                <th className="px-2.5 py-2">Монета / Доля</th>
                <th className="px-2.5 py-2">Объём</th>
                <th className="px-2.5 py-2">Вход / Текущая</th>
                <th className="px-2.5 py-2">PnL</th>
                <th className="px-2.5 py-2">Stop-Loss</th>
                <th className="px-2.5 py-2">Ограничения Bybit Spot</th>
                <th className="px-2.5 py-2">Стратегия / МСК</th>
              </tr>
            </thead>
            <tbody>
              {openTrades.map((t) => {
                const pnlAbs = t.current_profit_abs
                const pnlPct = t.current_profit_pct
                return (
                  <tr key={t.id} className="border-b border-border/60 font-mono text-[11px]">
                    <td className="px-2.5 py-2">
                      <div className="font-semibold text-foreground">{t.pair}</div>
                      <div className="text-muted-foreground">
                        Доля: {t.portfolio_share_pct !== null && t.portfolio_share_pct !== undefined ? `${t.portfolio_share_pct}%` : "—"}
                      </div>
                    </td>
                    <td className="px-2.5 py-2">
                      <div>{t.amount}</div>
                      <div className="text-muted-foreground">{t.stake_amount.toFixed(2)} USDT</div>
                    </td>
                    <td className="px-2.5 py-2">
                      <div>Вход: {t.open_rate}</div>
                      <div className="text-muted-foreground">Тек.: {t.current_rate ?? "—"}</div>
                    </td>
                    <td className={`px-2.5 py-2 font-semibold ${pnlAbs == null ? "text-muted-foreground" : pnlAbs >= 0 ? "text-emerald-500" : "text-destructive"}`}>
                      <div>{pnlAbs == null ? "—" : `${pnlAbs >= 0 ? "+" : ""}${pnlAbs.toFixed(2)} USDT`}</div>
                      <div>{pnlPct == null ? "—" : `${pnlPct >= 0 ? "+" : ""}${pnlPct.toFixed(2)}%`}</div>
                    </td>
                    <td className="px-2.5 py-2">
                      <div>{t.stop_loss ?? "по стратегии"}</div>
                      <div className="text-muted-foreground">
                        {t.stop_loss_pct !== null && t.stop_loss_pct !== undefined ? `${t.stop_loss_pct}%` : "—"}
                      </div>
                    </td>
                    <td className="px-2.5 py-2 text-muted-foreground">
                      <div>min: {t.min_qty ?? "—"} / {t.min_notional_usdt ?? "—"} USDT</div>
                      <div>tick: {t.tick_size ?? "—"} · step: {t.step_size ?? "—"}</div>
                    </td>
                    <td className="px-2.5 py-2 text-muted-foreground">
                      <div className="text-foreground">{t.strategy || "—"}</div>
                      <div>{formatMskDateTime(t.open_date)}</div>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}
