"""Sanitized GitHub Pages publisher for live public paper-trading results.

Exports:
  - `docs/status.json`: Account equity, open positions with current prices,
    closed trades, win-rate statistics, and intraday equity history.
  - `docs/trades.csv`: Clean Excel-ready Buy/Sell P&L ledger.

Security guarantee: Never reads, serializes, or commits API keys, secrets,
`.env`, or local SQLite databases.
"""

from __future__ import annotations

import csv
import json
import logging
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from broker import AccountSnapshot, BrokerOrder, BrokerPosition
from config import BotConfig
from state_store import DailyState, TrackedPosition

MAX_EQUITY_HISTORY_POINTS = 500


class GitHubPagesPublisher:
    """Writes sanitized dashboard JSON/CSV into `docs/` and optionally auto-pushes to GitHub."""

    def __init__(
        self,
        config: BotConfig,
        docs_dir: str | Path = "docs",
        auto_push: bool = False,
        push_interval_seconds: int = 120,
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.docs_dir = Path(docs_dir)
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self.status_json_path = self.docs_dir / "status.json"
        self.public_csv_path = self.docs_dir / "trades.csv"
        self.auto_push = auto_push
        self.push_interval_seconds = max(30, push_interval_seconds)
        self.logger = logger or logging.getLogger("trading_bot.publisher")
        self._last_push_mono: float = 0.0

    def _load_existing_equity_history(self) -> list[dict[str, Any]]:
        if not self.status_json_path.exists():
            return []
        try:
            data = json.loads(self.status_json_path.read_text(encoding="utf-8"))
            history = data.get("equity_history", [])
            if isinstance(history, list):
                return history[-MAX_EQUITY_HISTORY_POINTS:]
        except Exception:
            return []
        return []

    def _read_trades_csv(self) -> list[dict[str, str]]:
        csv_path = Path(self.config.trades_csv_path)
        if not csv_path.exists():
            return []
        try:
            with csv_path.open("r", newline="", encoding="utf-8") as fh:
                return list(csv.DictReader(fh))
        except Exception:
            return []

    def publish(
        self,
        account: AccountSnapshot,
        daily_state: DailyState,
        session_label: str,
        strategy_name: str,
        positions: Mapping[str, BrokerPosition],
        tracked_positions: Mapping[str, TrackedPosition],
        open_orders: list[BrokerOrder],
        live_prices: Mapping[str, float] | None = None,
        force_push: bool = False,
    ) -> dict[str, Any]:
        """Write sanitized `docs/status.json` and `docs/trades.csv`, then push if enabled."""
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        prices_map = {k.upper(): float(v) for k, v in (live_prices or {}).items() if v and v > 0}

        # Copy clean trades.csv into docs/trades.csv for direct public Excel download
        src_csv = Path(self.config.trades_csv_path)
        if src_csv.exists():
            shutil.copyfile(src_csv, self.public_csv_path)

        trade_rows = self._read_trades_csv()
        closed_rows = [r for r in trade_rows if (r.get("Status") or "").upper() == "CLOSED"]

        wins = 0
        losses = 0
        total_realized = 0.0
        for row in closed_rows:
            raw_pnl = (row.get("Profit/Loss ($)") or "").replace("+", "").strip()
            try:
                val = float(raw_pnl)
                total_realized += val
                if val > 0:
                    wins += 1
                elif val < 0:
                    losses += 1
            except ValueError:
                pass

        closed_count = len(closed_rows)
        win_rate_pct = round((wins / closed_count) * 100.0, 1) if closed_count > 0 else 0.0

        open_positions_payload: list[dict[str, Any]] = []
        total_unrealized = 0.0
        for sym, pos in sorted(positions.items()):
            tracked = tracked_positions.get(sym)
            curr_px = prices_map.get(sym, pos.current_price)
            if curr_px <= 0:
                curr_px = pos.avg_entry_price
            upl = round((curr_px - pos.avg_entry_price) * pos.qty, 2)
            upl_pct = (
                round((upl / (pos.avg_entry_price * pos.qty)) * 100.0, 2)
                if pos.avg_entry_price > 0 and pos.qty > 0
                else 0.0
            )
            total_unrealized += upl
            open_positions_payload.append(
                {
                    "symbol": sym,
                    "qty": pos.qty,
                    "entry_price": round(pos.avg_entry_price, 2),
                    "current_price": round(curr_px, 2),
                    "market_value": round(curr_px * pos.qty, 2),
                    "stop_loss": round(tracked.stop_loss, 2) if tracked and tracked.stop_loss else None,
                    "take_profit": round(tracked.take_profit, 2) if tracked and tracked.take_profit else None,
                    "unrealized_pnl": upl,
                    "unrealized_pnl_pct": upl_pct,
                }
            )

        open_orders_payload = [
            {
                "order_id": o.order_id[:12],
                "symbol": o.symbol,
                "side": o.side.upper(),
                "qty": o.qty,
                "type": o.order_type.upper(),
                "limit_price": round(o.limit_price, 2) if o.limit_price is not None else None,
                "stop_price": round(o.stop_price, 2) if o.stop_price is not None else None,
                "status": o.status,
            }
            for o in open_orders
        ]

        history = self._load_existing_equity_history()
        rounded_eq = round(account.equity, 2)
        if not history or abs(history[-1].get("equity", 0.0) - rounded_eq) >= 0.01 or len(history) < 2:
            history.append({"t": now_iso, "equity": rounded_eq})
            history = history[-MAX_EQUITY_HISTORY_POINTS:]

        daily_pnl = round(account.equity - daily_state.starting_equity, 2)
        daily_pnl_pct = (
            round((daily_pnl / daily_state.starting_equity) * 100.0, 2)
            if daily_state.starting_equity > 0
            else 0.0
        )

        payload: dict[str, Any] = {
            "updated_at": now_iso,
            "mode": "PAPER TRADING (SIMULATED)",
            "session": session_label,
            "strategy": strategy_name,
            "timeframe": self.config.bar_timeframe,
            "scan_interval_seconds": self.config.poll_interval_seconds,
            "watchlist_count": len(self.config.watchlist),
            "account": {
                "equity": rounded_eq,
                "starting_daily_equity": round(daily_state.starting_equity, 2),
                "cash": round(account.cash, 2),
                "buying_power": round(account.buying_power, 2),
                "daily_pnl": daily_pnl,
                "daily_pnl_pct": daily_pnl_pct,
                "unrealized_pnl": round(total_unrealized, 2),
                "realized_pnl": round(total_realized, 2),
                "circuit_breaker_triggered": bool(daily_state.circuit_breaker_triggered),
                "max_concurrent_positions": self.config.max_concurrent_positions,
            },
            "stats": {
                "closed_trades": closed_count,
                "wins": wins,
                "losses": losses,
                "win_rate_pct": win_rate_pct,
            },
            "open_positions": open_positions_payload,
            "open_orders": open_orders_payload,
            "trades": list(reversed(trade_rows[-100:])),
            "equity_history": history,
        }

        tmp_json = self.status_json_path.with_suffix(".json.tmp")
        tmp_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_json.replace(self.status_json_path)

        if self.auto_push:
            self._maybe_git_push(force=force_push)

        return payload

    def _maybe_git_push(self, force: bool = False) -> bool:
        """Commit and push ONLY sanitized `docs/status.json` and `docs/trades.csv` to GitHub."""
        now_mono = time.monotonic()
        if not force and (now_mono - self._last_push_mono) < self.push_interval_seconds:
            return False

        repo_root = self.docs_dir.parent
        if not (repo_root / ".git").exists():
            return False

        try:
            subprocess.run(
                ["git", "add", "docs/status.json", "docs/trades.csv"],
                cwd=str(repo_root),
                check=True,
                capture_output=True,
                timeout=15,
            )
            diff_check = subprocess.run(
                ["git", "diff", "--cached", "--quiet"],
                cwd=str(repo_root),
                capture_output=True,
                timeout=15,
            )
            if diff_check.returncode == 0:
                self._last_push_mono = now_mono
                return False

            ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            subprocess.run(
                ["git", "commit", "-m", f"chore(dashboard): update live paper results ({ts})"],
                cwd=str(repo_root),
                check=True,
                capture_output=True,
                timeout=20,
            )
            subprocess.run(
                ["git", "push", "origin", "HEAD"],
                cwd=str(repo_root),
                check=True,
                capture_output=True,
                timeout=30,
            )
            self._last_push_mono = now_mono
            self.logger.info("Published live dashboard update to GitHub Pages.")
            return True
        except Exception as exc:
            self.logger.warning("GitHub Pages auto-push skipped/failed: %s", exc)
            return False
