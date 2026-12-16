"""Structured audit logging (`trade_audit.log`), CSV trade ledger (`trades.csv`),
and real-time terminal status dashboard (`rich`).
"""

from __future__ import annotations

import csv
import logging
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Iterable, Mapping

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from broker import AccountSnapshot, BrokerOrder, BrokerPosition, MarketClock
from config import BotConfig
from risk_manager import TradePlan
from state_store import DailyState, TrackedPosition
from strategy import IndicatorSnapshot, SignalAction, StrategyDecision

TRADES_CSV_HEADERS = [
    "Time (UTC)",
    "Symbol",
    "Action",
    "Qty",
    "Entry Price",
    "Current Price",
    "Exit Price",
    "Stop Loss",
    "Take Profit",
    "Profit/Loss ($)",
    "Profit/Loss (%)",
    "Cumulative P&L ($)",
    "Status",
    "Order ID",
    "Reason",
]


def _utc_now_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _fmt_num(value: float | None, decimals: int = 2) -> str:
    if value is None:
        return ""
    return f"{value:.{decimals}f}"


class TradeAuditLogger:
    """Handles compact auto-rotating audit logs, clean Excel-ready P&L CSV, and Rich dashboards."""

    def __init__(
        self,
        config: BotConfig,
        console: Console | None = None,
        logger_name: str | None = None,
    ) -> None:
        self.config = config
        self.audit_log_path = Path(config.audit_log_path)
        self.trades_csv_path = Path(config.trades_csv_path)
        self.console = console or Console()
        self._cumulative_pnl: float = 0.0

        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.trades_csv_path.parent.mkdir(parents=True, exist_ok=True)

        name = logger_name or f"trading_bot.audit.{id(self)}"
        self.logger = logging.getLogger(name)
        self.logger.setLevel(getattr(logging, config.log_level, logging.INFO))
        self.logger.propagate = False

        # Clear any pre-existing handlers for clean initialization
        self.logger.handlers.clear()

        # Auto-trim log file at 1 MB (keeps at most 1 backup so logs never grow huge)
        file_handler = RotatingFileHandler(
            filename=str(self.audit_log_path),
            maxBytes=1 * 1024 * 1024,
            backupCount=1,
            encoding="utf-8",
        )
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%SZ",
        )
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)

        self._ensure_csv_header()
        self._cumulative_pnl = self._load_last_cumulative_pnl()

    def _ensure_csv_header(self) -> None:
        if not self.trades_csv_path.exists() or self.trades_csv_path.stat().st_size == 0:
            with self.trades_csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(TRADES_CSV_HEADERS)

    def _load_last_cumulative_pnl(self) -> float:
        if not self.trades_csv_path.exists():
            return 0.0
        last_val = 0.0
        try:
            with self.trades_csv_path.open("r", newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    raw = (row.get("Cumulative P&L ($)") or "").strip()
                    if raw:
                        last_val = float(raw)
        except Exception:
            return 0.0
        return last_val

    def _append_csv_row(self, row: dict[str, object]) -> None:
        self._ensure_csv_header()
        with self.trades_csv_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=TRADES_CSV_HEADERS)
            writer.writerow({k: row.get(k, "") for k in TRADES_CSV_HEADERS})

    def refresh_csv_prices(
        self,
        positions: Mapping[str, BrokerPosition],
        live_prices: Mapping[str, float] | None = None,
        pending_symbols: Iterable[str] | None = None,
    ) -> None:
        """Update `Current Price` (and live unrealized P&L on OPEN rows) in trades.csv."""
        if not self.trades_csv_path.exists():
            return
        try:
            with self.trades_csv_path.open("r", newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
        except Exception:
            return
        if not rows:
            return

        pending_set = {s.upper() for s in (pending_symbols or ())}
        prices_map = {k.upper(): float(v) for k, v in (live_prices or {}).items() if v and v > 0}
        for sym, pos in positions.items():
            if sym.upper() not in prices_map and pos.current_price > 0:
                prices_map[sym.upper()] = float(pos.current_price)

        updated = False
        for row in rows:
            sym = (row.get("Symbol") or "").strip().upper()
            status = (row.get("Status") or "").strip().upper()
            curr_px = prices_map.get(sym)

            if curr_px is not None:
                new_px_str = _fmt_num(curr_px)
                if row.get("Current Price") != new_px_str:
                    row["Current Price"] = new_px_str
                    updated = True

            if status == "OPEN":
                pos = positions.get(sym)
                if pos is None:
                    if sym not in pending_set:
                        # Position was closed since the BUY row was written
                        row["Status"] = "FILLED"
                        updated = True
                else:
                    entry_p = pos.avg_entry_price
                    px = curr_px if curr_px is not None else pos.current_price
                    qty = pos.qty
                    if entry_p > 0 and px > 0 and qty > 0:
                        upl = (px - entry_p) * qty
                        upl_pct = (upl / (entry_p * qty)) * 100.0
                        row["Entry Price"] = _fmt_num(entry_p)
                        row["Current Price"] = _fmt_num(px)
                        row["Profit/Loss ($)"] = f"{upl:+.2f}"
                        row["Profit/Loss (%)"] = f"{upl_pct:+.2f}%"
                        updated = True

        if updated:
            tmp_path = self.trades_csv_path.with_suffix(".csv.tmp")
            with tmp_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=TRADES_CSV_HEADERS)
                writer.writeheader()
                for row in rows:
                    writer.writerow({k: row.get(k, "") for k in TRADES_CSV_HEADERS})
            tmp_path.replace(self.trades_csv_path)

    # ------------------------------------------------------------------
    # Structured Event Logging
    # ------------------------------------------------------------------

    def log_cycle_start(
        self,
        cycle_number: int,
        trading_date: str,
        market_open: bool,
        session_label: str = "",
    ) -> None:
        # Log cycle heartbeat on Cycle #1 and every 20 cycles (~5 min) to keep audit log compact
        level = logging.INFO if (cycle_number == 1 or cycle_number % 20 == 0) else logging.DEBUG
        self.logger.log(
            level,
            "SCAN_CYCLE | cycle=%d | date=%s | session=%s",
            cycle_number,
            trading_date,
            session_label or ("REGULAR" if market_open else "CLOSED"),
        )

    def log_indicator_reading(self, decision: StrategyDecision) -> None:
        # Keep verbose per-ticker indicator readings at DEBUG so trade_audit.log stays clean
        snap = decision.snapshot
        if snap is None:
            self.logger.debug(
                "INDICATOR_READING | symbol=%s | action=%s | reason=%s",
                decision.symbol,
                decision.action.value,
                decision.reason,
            )
            return

        self.logger.debug(
            "INDICATOR_READING | symbol=%s | close=%.2f | bb_low=%.2f | bb_mid=%.2f | "
            "rsi=%.2f | ema_trend=%.2f | atr=%.4f | action=%s | reason=%s",
            decision.symbol,
            snap.close,
            snap.bb_lower,
            snap.bb_mid,
            snap.rsi,
            snap.ema_200,
            snap.atr,
            decision.action.value,
            decision.reason,
        )

    def log_rejected_signal(
        self,
        symbol: str,
        reason: str,
        snapshot: IndicatorSnapshot | None = None,
        stage: str = "STRATEGY",
    ) -> None:
        # Record rejections in audit log only (keep trades.csv clean for actual trades & P&L)
        event_type = f"REJECTED_{stage.upper()}"
        self.logger.info("%s | symbol=%s | reason=%s", event_type, symbol, reason)

    def log_order_submitted(
        self,
        order: BrokerOrder,
        trade_plan: TradePlan | None = None,
        snapshot: IndicatorSnapshot | None = None,
        reason: str = "",
    ) -> None:
        stop_loss = trade_plan.stop_loss if trade_plan else order.stop_price
        take_profit = trade_plan.take_profit if trade_plan else order.limit_price
        price = (
            order.filled_avg_price
            if order.filled_avg_price is not None
            else (trade_plan.entry_price if trade_plan else (snapshot.close if snapshot else None))
        )

        self.logger.info(
            "ORDER_SUBMITTED | order_id=%s | symbol=%s | side=%s | qty=%.2f | price=%s | "
            "sl=%s | tp=%s | status=%s | reason=%s",
            order.order_id,
            order.symbol,
            order.side,
            order.qty,
            _fmt_num(price),
            _fmt_num(stop_loss),
            _fmt_num(take_profit),
            order.status,
            reason,
        )

        # Write BUY entries cleanly into trades.csv (SELL exits write full P&L on fill/close)
        if order.side.lower() == "buy":
            self._append_csv_row(
                {
                    "Time (UTC)": _utc_now_str(),
                    "Symbol": order.symbol,
                    "Action": "BUY",
                    "Qty": _fmt_num(order.qty, 4).rstrip("0").rstrip("."),
                    "Entry Price": _fmt_num(price),
                    "Current Price": _fmt_num(snapshot.close if snapshot else price),
                    "Exit Price": "",
                    "Stop Loss": _fmt_num(stop_loss),
                    "Take Profit": _fmt_num(take_profit),
                    "Profit/Loss ($)": "+0.00",
                    "Profit/Loss (%)": "+0.00%",
                    "Cumulative P&L ($)": _fmt_num(self._cumulative_pnl),
                    "Status": "OPEN",
                    "Order ID": order.order_id[:12],
                    "Reason": reason,
                }
            )

    def log_fill_confirmation(
        self,
        symbol: str,
        side: str,
        qty: float,
        fill_price: float,
        order_id: str = "",
        realized_pnl: float | None = None,
        reason: str = "",
        entry_price: float | None = None,
    ) -> None:
        self.logger.info(
            "FILL_CONFIRMED | order_id=%s | symbol=%s | side=%s | qty=%.2f | fill_price=%.2f | "
            "realized_pnl=%s | reason=%s",
            order_id,
            symbol,
            side,
            qty,
            fill_price,
            _fmt_num(realized_pnl),
            reason,
        )

        # Append closed SELL trade with simple Profit/Loss ($), Profit/Loss (%), and Cumulative P&L ($)
        if side.lower() == "sell":
            pnl_val = float(realized_pnl) if realized_pnl is not None else 0.0
            self._cumulative_pnl = round(self._cumulative_pnl + pnl_val, 2)
            inferred_entry = entry_price
            if inferred_entry is None and qty > 0 and realized_pnl is not None:
                inferred_entry = round(fill_price - (realized_pnl / qty), 4)
            pnl_pct: float | None = None
            if inferred_entry and inferred_entry > 0 and qty > 0:
                pnl_pct = (pnl_val / (inferred_entry * qty)) * 100.0

            self._append_csv_row(
                {
                    "Time (UTC)": _utc_now_str(),
                    "Symbol": symbol.upper(),
                    "Action": "SELL",
                    "Qty": _fmt_num(qty, 4).rstrip("0").rstrip("."),
                    "Entry Price": _fmt_num(inferred_entry),
                    "Current Price": _fmt_num(fill_price),
                    "Exit Price": _fmt_num(fill_price),
                    "Stop Loss": "",
                    "Take Profit": "",
                    "Profit/Loss ($)": f"{pnl_val:+.2f}",
                    "Profit/Loss (%)": f"{pnl_pct:+.2f}%" if pnl_pct is not None else "",
                    "Cumulative P&L ($)": f"{self._cumulative_pnl:+.2f}",
                    "Status": "CLOSED",
                    "Order ID": order_id[:12],
                    "Reason": reason,
                }
            )

    def log_circuit_breaker(self, reason: str) -> None:
        self.logger.warning("CIRCUIT_BREAKER_TRIGGERED | %s", reason)

    def log_info(self, message: str) -> None:
        self.logger.info(message)

    def log_error(self, message: str, exc_info: bool = False) -> None:
        self.logger.error(message, exc_info=exc_info)

    # ------------------------------------------------------------------
    # Real-Time Terminal Dashboard
    # ------------------------------------------------------------------

    def render_dashboard(
        self,
        account: AccountSnapshot,
        daily_state: DailyState,
        clock: MarketClock,
        positions: Mapping[str, BrokerPosition],
        tracked_positions: Mapping[str, TrackedPosition],
        open_orders: Iterable[BrokerOrder],
        decisions: Iterable[StrategyDecision],
        cycle_number: int,
        session_label: str | None = None,
    ) -> None:
        """Render a clean real-time status dashboard to the terminal."""
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        if session_label == "REGULAR" or (session_label is None and clock.is_open):
            market_badge = "[bold green]OPEN (REGULAR)[/bold green]"
        elif session_label in {"OVERNIGHT", "PRE_MARKET", "AFTER_HOURS"}:
            market_badge = f"[bold cyan]{session_label} (24/5 LIMIT)[/bold cyan]"
        else:
            market_badge = f"[bold yellow]{session_label or 'CLOSED'}[/bold yellow]"
        breaker_badge = (
            "[bold red]HALTED (3% LOSS BREAKER)[/bold red]"
            if daily_state.circuit_breaker_triggered
            else "[bold green]ACTIVE[/bold green]"
        )

        daily_pnl = daily_state.total_daily_pnl
        daily_pnl_pct = (
            (daily_pnl / daily_state.starting_equity) * 100.0
            if daily_state.starting_equity > 0
            else 0.0
        )
        pnl_color = "green" if daily_pnl >= 0 else "red"

        summary_text = (
            f"[bold]Cycle:[/bold] #{cycle_number}   "
            f"[bold]Time:[/bold] {now_utc}   "
            f"[bold]Market:[/bold] {market_badge}   "
            f"[bold]Trading Status:[/bold] {breaker_badge}\n"
            f"[bold]Paper Equity:[/bold] ${account.equity:,.2f}   "
            f"[bold]Buying Power:[/bold] ${account.buying_power:,.2f}   "
            f"[bold]Cash:[/bold] ${account.cash:,.2f}\n"
            f"[bold]Daily P&L:[/bold] [{pnl_color}]${daily_pnl:+,.2f} ({daily_pnl_pct:+.2f}%)[/{pnl_color}]   "
            f"[bold]Realized:[/bold] ${daily_state.realized_pnl:+,.2f}   "
            f"[bold]Unrealized:[/bold] ${daily_state.unrealized_pnl:+,.2f}   "
            f"[bold]Positions:[/bold] {len(positions)}/{self.config.max_concurrent_positions}"
        )
        self.console.print(
            Panel(
                summary_text,
                title="[bold cyan]Alpaca Autonomous Paper-Trading Bot (PAPER ONLY)[/bold cyan]",
                border_style="cyan",
            )
        )

        # Active Positions Table
        pos_table = Table(title="Active Paper Positions", expand=True)
        pos_table.add_column("Symbol", style="bold cyan")
        pos_table.add_column("Qty", justify="right")
        pos_table.add_column("Entry", justify="right")
        pos_table.add_column("Last", justify="right")
        pos_table.add_column("Stop-Loss", justify="right", style="red")
        pos_table.add_column("Take-Profit", justify="right", style="green")
        pos_table.add_column("Unrealized P&L", justify="right")
        pos_table.add_column("P&L %", justify="right")

        if positions:
            for sym, pos in sorted(positions.items()):
                tracked = tracked_positions.get(sym)
                sl_str = f"${tracked.stop_loss:.2f}" if tracked and tracked.stop_loss else "—"
                tp_str = f"${tracked.take_profit:.2f}" if tracked and tracked.take_profit else "—"
                pl_style = "green" if pos.unrealized_pl >= 0 else "red"
                pos_table.add_row(
                    sym,
                    f"{pos.qty:g}",
                    f"${pos.avg_entry_price:.2f}",
                    f"${pos.current_price:.2f}",
                    sl_str,
                    tp_str,
                    Text(f"${pos.unrealized_pl:+,.2f}", style=pl_style),
                    Text(f"{pos.unrealized_plpc * 100:+.2f}%", style=pl_style),
                )
        else:
            pos_table.add_row("—", "—", "—", "—", "—", "—", "No open positions", "—")
        self.console.print(pos_table)

        # Open Orders Table
        orders_list = list(open_orders)
        order_table = Table(title="Open Paper Orders", expand=True)
        order_table.add_column("Order ID", style="dim")
        order_table.add_column("Symbol", style="bold")
        order_table.add_column("Side")
        order_table.add_column("Class / Type")
        order_table.add_column("Qty", justify="right")
        order_table.add_column("Limit", justify="right")
        order_table.add_column("Stop", justify="right")
        order_table.add_column("Status")

        if orders_list:
            for o in orders_list:
                order_table.add_row(
                    o.order_id[:12],
                    o.symbol,
                    o.side.upper(),
                    f"{o.order_class}/{o.order_type}",
                    f"{o.qty:g}",
                    f"${o.limit_price:.2f}" if o.limit_price is not None else "—",
                    f"${o.stop_price:.2f}" if o.stop_price is not None else "—",
                    o.status,
                )
        else:
            order_table.add_row("—", "—", "—", "No open orders", "—", "—", "—", "—")
        self.console.print(order_table)

        # Watchlist Signal Scan Table
        scan_table = Table(title="1H Watchlist Signal Scan", expand=True)
        scan_table.add_column("Symbol", style="bold")
        scan_table.add_column("Close", justify="right")
        scan_table.add_column("BB Low", justify="right")
        scan_table.add_column("BB Mid", justify="right")
        scan_table.add_column("RSI(14)", justify="right")
        scan_table.add_column("EMA(200)", justify="right")
        scan_table.add_column("RelVol", justify="right")
        scan_table.add_column("Signal")
        scan_table.add_column("Notes", overflow="fold")

        for dec in decisions:
            snap = dec.snapshot
            action_style = {
                SignalAction.BUY: "bold green",
                SignalAction.EXIT: "bold yellow",
                SignalAction.HOLD: "dim",
            }[dec.action]
            if snap:
                scan_table.add_row(
                    dec.symbol,
                    f"${snap.close:.2f}",
                    f"${snap.bb_lower:.2f}",
                    f"${snap.bb_mid:.2f}",
                    f"{snap.rsi:.1f}",
                    f"${snap.ema_200:.2f}",
                    f"{snap.rel_volume:.2f}x",
                    Text(dec.action.value, style=action_style),
                    dec.reason,
                )
            else:
                scan_table.add_row(
                    dec.symbol, "—", "—", "—", "—", "—", "—",
                    Text(dec.action.value, style=action_style),
                    dec.reason,
                )
        self.console.print(scan_table)
