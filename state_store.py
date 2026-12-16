"""SQLite persistence ledger for restart-safe bot state management.

Stores:
- Daily starting equity, realized/unrealized P&L, and daily loss circuit-breaker status.
- Open & closed tracked positions with entry prices, ATR, stop-loss, and take-profit levels.
- Submitted order history for auditability and reconciliation across restarts.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator
from zoneinfo import ZoneInfo

US_EASTERN = ZoneInfo("America/New_York")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def current_trading_date_et(now: datetime | None = None) -> str:
    dt = now or datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(US_EASTERN).strftime("%Y-%m-%d")


@dataclass
class DailyState:
    trading_date: str
    starting_equity: float
    current_equity: float
    realized_pnl: float
    unrealized_pnl: float
    circuit_breaker_triggered: bool
    halted_reason: str | None
    updated_at: str

    @property
    def total_daily_pnl(self) -> float:
        return self.realized_pnl + self.unrealized_pnl

    @property
    def equity_change_pnl(self) -> float:
        return self.current_equity - self.starting_equity

    @property
    def daily_drawdown_pct(self) -> float:
        if self.starting_equity <= 0:
            return 0.0
        # Use the more conservative of tracked (realized+unrealized) vs equity delta
        effective_pnl = min(self.total_daily_pnl, self.equity_change_pnl)
        return max(0.0, -effective_pnl / self.starting_equity)


@dataclass
class TrackedPosition:
    symbol: str
    qty: float
    entry_price: float
    entry_time: str
    stop_loss: float | None
    take_profit: float | None
    atr_at_entry: float | None
    entry_order_id: str | None
    status: str = "OPEN"
    exit_price: float | None = None
    exit_time: str | None = None
    exit_reason: str | None = None
    realized_pnl: float = 0.0
    updated_at: str = ""


@dataclass
class OrderRecord:
    order_id: str
    symbol: str
    side: str
    qty: float
    order_class: str
    entry_price: float | None
    stop_loss: float | None
    take_profit: float | None
    status: str
    filled_avg_price: float | None = None
    submitted_at: str = ""
    updated_at: str = ""


@dataclass
class ClosedTradeRecord:
    id: int
    trading_date: str
    symbol: str
    qty: float
    entry_price: float
    exit_price: float
    realized_pnl: float
    exit_reason: str | None
    entry_order_id: str | None
    closed_at: str

    @property
    def notional(self) -> float:
        return round(self.entry_price * self.qty, 2)

    @property
    def proceeds(self) -> float:
        return round(self.exit_price * self.qty, 2)

    @property
    def price_move(self) -> float:
        return round(self.exit_price - self.entry_price, 4)

    @property
    def pnl_pct(self) -> float:
        cost = self.entry_price * self.qty
        return round((self.realized_pnl / cost) * 100.0, 2) if cost > 0 else 0.0


class StateStore:
    """Thread-safe SQLite state ledger for the autonomous paper-trading bot."""

    def __init__(self, db_path: str | Path = "bot_state.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS daily_metrics (
                    trading_date TEXT PRIMARY KEY,
                    starting_equity REAL NOT NULL,
                    current_equity REAL NOT NULL,
                    realized_pnl REAL NOT NULL DEFAULT 0.0,
                    unrealized_pnl REAL NOT NULL DEFAULT 0.0,
                    circuit_breaker_triggered INTEGER NOT NULL DEFAULT 0,
                    halted_reason TEXT,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS tracked_positions (
                    symbol TEXT PRIMARY KEY,
                    qty REAL NOT NULL,
                    entry_price REAL NOT NULL,
                    entry_time TEXT NOT NULL,
                    stop_loss REAL,
                    take_profit REAL,
                    atr_at_entry REAL,
                    entry_order_id TEXT,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    exit_price REAL,
                    exit_time TEXT,
                    exit_reason TEXT,
                    realized_pnl REAL NOT NULL DEFAULT 0.0,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS closed_trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trading_date TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    qty REAL NOT NULL,
                    entry_price REAL NOT NULL,
                    exit_price REAL NOT NULL,
                    realized_pnl REAL NOT NULL,
                    exit_reason TEXT,
                    entry_order_id TEXT,
                    closed_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS order_history (
                    order_id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    qty REAL NOT NULL,
                    order_class TEXT NOT NULL,
                    entry_price REAL,
                    stop_loss REAL,
                    take_profit REAL,
                    status TEXT NOT NULL,
                    filled_avg_price REAL,
                    submitted_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

    # ------------------------------------------------------------------
    # Daily Metrics & Circuit Breaker State
    # ------------------------------------------------------------------

    def init_or_get_daily_state(
        self, trading_date: str, starting_equity: float
    ) -> DailyState:
        """Fetch existing daily state or initialize it if this is the first run today."""
        now_iso = utc_now_iso()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM daily_metrics WHERE trading_date = ?",
                (trading_date,),
            ).fetchone()
            if row is None:
                conn.execute(
                    """
                    INSERT INTO daily_metrics (
                        trading_date, starting_equity, current_equity,
                        realized_pnl, unrealized_pnl, circuit_breaker_triggered,
                        halted_reason, updated_at
                    ) VALUES (?, ?, ?, 0.0, 0.0, 0, NULL, ?)
                    """,
                    (trading_date, starting_equity, starting_equity, now_iso),
                )
                row = conn.execute(
                    "SELECT * FROM daily_metrics WHERE trading_date = ?",
                    (trading_date,),
                ).fetchone()
        return self._row_to_daily_state(row)

    def get_daily_state(self, trading_date: str) -> DailyState | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM daily_metrics WHERE trading_date = ?",
                (trading_date,),
            ).fetchone()
        return self._row_to_daily_state(row) if row is not None else None

    def update_daily_metrics(
        self,
        trading_date: str,
        current_equity: float,
        realized_pnl: float,
        unrealized_pnl: float,
        circuit_breaker_triggered: bool | None = None,
        halted_reason: str | None = None,
    ) -> DailyState:
        """Update equity and P&L metrics while preserving an already-tripped breaker."""
        existing = self.init_or_get_daily_state(trading_date, current_equity)
        tripped = existing.circuit_breaker_triggered
        reason = existing.halted_reason
        if circuit_breaker_triggered is True:
            tripped = True
            reason = halted_reason or reason
        elif circuit_breaker_triggered is False and not existing.circuit_breaker_triggered:
            tripped = False

        now_iso = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE daily_metrics
                SET current_equity = ?,
                    realized_pnl = ?,
                    unrealized_pnl = ?,
                    circuit_breaker_triggered = ?,
                    halted_reason = ?,
                    updated_at = ?
                WHERE trading_date = ?
                """,
                (
                    current_equity,
                    realized_pnl,
                    unrealized_pnl,
                    int(tripped),
                    reason,
                    now_iso,
                    trading_date,
                ),
            )
            row = conn.execute(
                "SELECT * FROM daily_metrics WHERE trading_date = ?",
                (trading_date,),
            ).fetchone()
        return self._row_to_daily_state(row)

    def trip_circuit_breaker(self, trading_date: str, reason: str) -> DailyState:
        """Persistently lock out new entries for the rest of the trading day."""
        now_iso = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE daily_metrics
                SET circuit_breaker_triggered = 1,
                    halted_reason = ?,
                    updated_at = ?
                WHERE trading_date = ?
                """,
                (reason, now_iso, trading_date),
            )
            row = conn.execute(
                "SELECT * FROM daily_metrics WHERE trading_date = ?",
                (trading_date,),
            ).fetchone()
        if row is None:
            raise ValueError(f"Daily metrics row not initialized for {trading_date}")
        return self._row_to_daily_state(row)

    def get_realized_pnl_for_date(self, trading_date: str) -> float:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(realized_pnl), 0.0) AS total FROM closed_trades WHERE trading_date = ?",
                (trading_date,),
            ).fetchone()
        return float(row["total"]) if row is not None else 0.0

    def get_total_realized_pnl(self) -> float:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(realized_pnl), 0.0) AS total FROM closed_trades"
            ).fetchone()
        return float(row["total"]) if row is not None else 0.0

    def get_closed_trades(self) -> list[ClosedTradeRecord]:
        """Return all closed trades in chronological order."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM closed_trades ORDER BY closed_at ASC, id ASC"
            ).fetchall()
        return [
            ClosedTradeRecord(
                id=int(r["id"]),
                trading_date=r["trading_date"],
                symbol=r["symbol"],
                qty=float(r["qty"]),
                entry_price=float(r["entry_price"]),
                exit_price=float(r["exit_price"]),
                realized_pnl=float(r["realized_pnl"]),
                exit_reason=r["exit_reason"],
                entry_order_id=r["entry_order_id"],
                closed_at=r["closed_at"],
            )
            for r in rows
        ]

    def get_daily_metrics_history(self) -> list[DailyState]:
        """Return all stored daily metrics ordered chronologically by trading_date."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM daily_metrics ORDER BY trading_date ASC"
            ).fetchall()
        return [self._row_to_daily_state(r) for r in rows]

    def get_pnl_summary_by_period(
        self, reference_date: str | None = None
    ) -> dict[str, float]:
        """Compute realized P&L totals for Day, Month, Year, and All-Time."""
        ref = reference_date or current_trading_date_et()
        month_prefix = ref[:7]
        year_prefix = ref[:4]
        with self._connect() as conn:
            day_val = conn.execute(
                "SELECT COALESCE(SUM(realized_pnl), 0.0) AS total FROM closed_trades WHERE trading_date = ?",
                (ref,),
            ).fetchone()["total"]
            month_val = conn.execute(
                "SELECT COALESCE(SUM(realized_pnl), 0.0) AS total FROM closed_trades WHERE trading_date LIKE ?",
                (f"{month_prefix}%",),
            ).fetchone()["total"]
            year_val = conn.execute(
                "SELECT COALESCE(SUM(realized_pnl), 0.0) AS total FROM closed_trades WHERE trading_date LIKE ?",
                (f"{year_prefix}%",),
            ).fetchone()["total"]
            all_val = conn.execute(
                "SELECT COALESCE(SUM(realized_pnl), 0.0) AS total FROM closed_trades"
            ).fetchone()["total"]
        return {
            "day": round(float(day_val), 2),
            "month": round(float(month_val), 2),
            "year": round(float(year_val), 2),
            "all_time": round(float(all_val), 2),
        }

    # ------------------------------------------------------------------
    # Position Ledger
    # ------------------------------------------------------------------

    def upsert_open_position(self, position: TrackedPosition) -> None:
        now_iso = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tracked_positions (
                    symbol, qty, entry_price, entry_time, stop_loss, take_profit,
                    atr_at_entry, entry_order_id, status, exit_price, exit_time,
                    exit_reason, realized_pnl, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', NULL, NULL, NULL, 0.0, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    qty = excluded.qty,
                    entry_price = excluded.entry_price,
                    entry_time = excluded.entry_time,
                    stop_loss = COALESCE(excluded.stop_loss, tracked_positions.stop_loss),
                    take_profit = COALESCE(excluded.take_profit, tracked_positions.take_profit),
                    atr_at_entry = COALESCE(excluded.atr_at_entry, tracked_positions.atr_at_entry),
                    entry_order_id = COALESCE(excluded.entry_order_id, tracked_positions.entry_order_id),
                    status = 'OPEN',
                    exit_price = NULL,
                    exit_time = NULL,
                    exit_reason = NULL,
                    realized_pnl = 0.0,
                    updated_at = excluded.updated_at
                """,
                (
                    position.symbol.upper(),
                    position.qty,
                    position.entry_price,
                    position.entry_time or now_iso,
                    position.stop_loss,
                    position.take_profit,
                    position.atr_at_entry,
                    position.entry_order_id,
                    now_iso,
                ),
            )

    def get_open_positions(self) -> dict[str, TrackedPosition]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM tracked_positions WHERE status = 'OPEN' ORDER BY symbol"
            ).fetchall()
        return {row["symbol"]: self._row_to_position(row) for row in rows}

    def get_position(self, symbol: str) -> TrackedPosition | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM tracked_positions WHERE symbol = ?",
                (symbol.upper(),),
            ).fetchone()
        return self._row_to_position(row) if row is not None else None

    def close_position(
        self,
        symbol: str,
        exit_price: float,
        exit_reason: str,
        trading_date: str | None = None,
        exit_time: str | None = None,
    ) -> TrackedPosition | None:
        """Mark an open position CLOSED, log realized P&L into closed_trades, and return it."""
        pos = self.get_position(symbol)
        if pos is None or pos.status != "OPEN":
            return None

        now_iso = exit_time or utc_now_iso()
        t_date = trading_date or current_trading_date_et()
        realized_pnl = round((exit_price - pos.entry_price) * pos.qty, 4)

        with self._connect() as conn:
            conn.execute(
                """
                UPDATE tracked_positions
                SET status = 'CLOSED',
                    exit_price = ?,
                    exit_time = ?,
                    exit_reason = ?,
                    realized_pnl = ?,
                    updated_at = ?
                WHERE symbol = ?
                """,
                (exit_price, now_iso, exit_reason, realized_pnl, now_iso, pos.symbol),
            )
            conn.execute(
                """
                INSERT INTO closed_trades (
                    trading_date, symbol, qty, entry_price, exit_price,
                    realized_pnl, exit_reason, entry_order_id, closed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    t_date,
                    pos.symbol,
                    pos.qty,
                    pos.entry_price,
                    exit_price,
                    realized_pnl,
                    exit_reason,
                    pos.entry_order_id,
                    now_iso,
                ),
            )
            row = conn.execute(
                "SELECT * FROM tracked_positions WHERE symbol = ?",
                (pos.symbol,),
            ).fetchone()
        return self._row_to_position(row)

    # ------------------------------------------------------------------
    # Order History
    # ------------------------------------------------------------------

    def record_order(self, order: OrderRecord) -> None:
        now_iso = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO order_history (
                    order_id, symbol, side, qty, order_class, entry_price,
                    stop_loss, take_profit, status, filled_avg_price,
                    submitted_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(order_id) DO UPDATE SET
                    status = excluded.status,
                    filled_avg_price = COALESCE(excluded.filled_avg_price, order_history.filled_avg_price),
                    updated_at = excluded.updated_at
                """,
                (
                    order.order_id,
                    order.symbol.upper(),
                    order.side.lower(),
                    order.qty,
                    order.order_class,
                    order.entry_price,
                    order.stop_loss,
                    order.take_profit,
                    order.status,
                    order.filled_avg_price,
                    order.submitted_at or now_iso,
                    now_iso,
                ),
            )

    def get_order(self, order_id: str) -> OrderRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM order_history WHERE order_id = ?",
                (order_id,),
            ).fetchone()
        if row is None:
            return None
        return OrderRecord(
            order_id=row["order_id"],
            symbol=row["symbol"],
            side=row["side"],
            qty=float(row["qty"]),
            order_class=row["order_class"],
            entry_price=row["entry_price"],
            stop_loss=row["stop_loss"],
            take_profit=row["take_profit"],
            status=row["status"],
            filled_avg_price=row["filled_avg_price"],
            submitted_at=row["submitted_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _row_to_daily_state(row: sqlite3.Row) -> DailyState:
        return DailyState(
            trading_date=row["trading_date"],
            starting_equity=float(row["starting_equity"]),
            current_equity=float(row["current_equity"]),
            realized_pnl=float(row["realized_pnl"]),
            unrealized_pnl=float(row["unrealized_pnl"]),
            circuit_breaker_triggered=bool(row["circuit_breaker_triggered"]),
            halted_reason=row["halted_reason"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _row_to_position(row: sqlite3.Row) -> TrackedPosition:
        return TrackedPosition(
            symbol=row["symbol"],
            qty=float(row["qty"]),
            entry_price=float(row["entry_price"]),
            entry_time=row["entry_time"],
            stop_loss=row["stop_loss"],
            take_profit=row["take_profit"],
            atr_at_entry=row["atr_at_entry"],
            entry_order_id=row["entry_order_id"],
            status=row["status"],
            exit_price=row["exit_price"],
            exit_time=row["exit_time"],
            exit_reason=row["exit_reason"],
            realized_pnl=float(row["realized_pnl"]),
            updated_at=row["updated_at"],
        )
