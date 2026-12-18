"""Sanitized GitHub Pages publisher for live public paper-trading results.

Exports:
  - `docs/status.json`: Account equity, Day/Week/Month/Year/Symbol profit breakdowns,
    open positions with entry/current prices & hold times, transaction-by-transaction
    profit ledger, cumulative profit curve, and sanitized recent audit log events.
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
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from broker import AccountSnapshot, BrokerOrder, BrokerPosition
from config import BotConfig
from logger import format_hold_duration, parse_audit_log_events
from state_store import DailyState, StateStore, TrackedPosition

MAX_EQUITY_HISTORY_POINTS = 500
MAX_AUDIT_EVENTS = 100


def _parse_num(raw: Any) -> float | None:
    if raw is None:
        return None
    cleaned = str(raw).replace("$", "").replace(",", "").replace("+", "").replace("%", "").strip()
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _parse_utc_date(raw_ts: str | None, fallback_date: str) -> datetime:
    if raw_ts:
        txt = raw_ts.strip()
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d"):
            try:
                return datetime.strptime(txt[:19], fmt).replace(tzinfo=timezone.utc)
            except ValueError:
                continue
        try:
            dt = datetime.fromisoformat(txt.replace("Z", "+00:00"))
            return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
        except ValueError:
            pass
    try:
        return datetime.strptime(fallback_date[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except ValueError:
        return datetime.now(timezone.utc)


def _aggregate_period_buckets(
    closed_records: list[dict[str, Any]],
    key_fn: Any,
    label_fn: Any,
    current_key: str,
    current_label: str,
    open_unrealized: float,
) -> list[dict[str, Any]]:
    """Aggregate closed trades into sorted period rows with running cumulative realized P&L."""
    buckets: dict[str, dict[str, Any]] = {}
    for rec in closed_records:
        key = key_fn(rec["dt"])
        if key not in buckets:
            buckets[key] = {
                "period": key,
                "label": label_fn(rec["dt"]),
                "trades": 0,
                "wins": 0,
                "losses": 0,
                "realized_pnl": 0.0,
                "notional": 0.0,
                "best_trade_pnl": None,
                "worst_trade_pnl": None,
            }
        b = buckets[key]
        pnl = rec["pnl"]
        b["trades"] += 1
        if pnl > 0:
            b["wins"] += 1
        elif pnl < 0:
            b["losses"] += 1
        b["realized_pnl"] += pnl
        b["notional"] += rec["notional"]
        b["best_trade_pnl"] = pnl if b["best_trade_pnl"] is None else max(b["best_trade_pnl"], pnl)
        b["worst_trade_pnl"] = pnl if b["worst_trade_pnl"] is None else min(b["worst_trade_pnl"], pnl)

    # Always include the current period so live open unrealized P&L is visible even before a close
    if current_key not in buckets:
        buckets[current_key] = {
            "period": current_key,
            "label": current_label,
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "realized_pnl": 0.0,
            "notional": 0.0,
            "best_trade_pnl": None,
            "worst_trade_pnl": None,
        }

    running_realized = 0.0
    ordered: list[dict[str, Any]] = []
    for key in sorted(buckets.keys()):
        b = buckets[key]
        realized = round(b["realized_pnl"], 2)
        running_realized = round(running_realized + realized, 2)
        is_current = key == current_key
        unrealized = round(open_unrealized, 2) if is_current else 0.0
        total_pnl = round(realized + unrealized, 2)
        trades = b["trades"]
        win_rate = round((b["wins"] / trades) * 100.0, 1) if trades > 0 else 0.0
        ordered.append(
            {
                "period": key,
                "label": b["label"],
                "trades": trades,
                "wins": b["wins"],
                "losses": b["losses"],
                "win_rate_pct": win_rate,
                "realized_pnl": realized,
                "unrealized_pnl": unrealized,
                "total_pnl": total_pnl,
                "cumulative_realized_pnl": running_realized,
                "notional": round(b["notional"], 2),
                "best_trade_pnl": round(b["best_trade_pnl"], 2) if b["best_trade_pnl"] is not None else None,
                "worst_trade_pnl": round(b["worst_trade_pnl"], 2) if b["worst_trade_pnl"] is not None else None,
                "is_current": is_current,
            }
        )
    return ordered


def build_pnl_breakdown(
    trade_rows: list[dict[str, str]],
    open_positions_payload: list[dict[str, Any]],
    daily_state: DailyState,
    daily_history: list[DailyState] | None = None,
) -> dict[str, Any]:
    """Build Day / Week / Month / Year / Symbol profit analytics and per-trade cumulative curve."""
    today_date = daily_state.trading_date
    today_dt = _parse_utc_date(today_date, today_date)
    cur_day_key = today_dt.strftime("%Y-%m-%d")
    cur_week_iso = today_dt.isocalendar()
    cur_week_key = f"{cur_week_iso.year}-W{cur_week_iso.week:02d}"
    cur_month_key = today_dt.strftime("%Y-%m")
    cur_year_key = today_dt.strftime("%Y")

    open_unrealized = round(
        sum(float(p.get("unrealized_pnl", 0.0)) for p in open_positions_payload), 2
    )

    closed_records: list[dict[str, Any]] = []
    running_cum = 0.0
    for row in trade_rows:
        if (row.get("Status") or "").strip().upper() != "CLOSED":
            continue
        pnl = _parse_num(row.get("Profit/Loss ($)"))
        if pnl is None:
            continue
        qty = _parse_num(row.get("Qty")) or 0.0
        entry_p = _parse_num(row.get("Entry Price")) or 0.0
        exit_p = _parse_num(row.get("Exit Price")) or _parse_num(row.get("Current Price")) or 0.0
        notional = _parse_num(row.get("Notional ($)")) or round(entry_p * qty, 2)
        pnl_pct = _parse_num(row.get("Profit/Loss (%)"))
        if pnl_pct is None and notional > 0:
            pnl_pct = round((pnl / notional) * 100.0, 2)
        dt = _parse_utc_date(row.get("Time (UTC)"), today_date)
        running_cum = round(running_cum + pnl, 2)
        closed_records.append(
            {
                "dt": dt,
                "time_utc": (row.get("Time (UTC)") or "").strip(),
                "symbol": (row.get("Symbol") or "").strip().upper(),
                "qty": qty,
                "entry_price": round(entry_p, 2),
                "exit_price": round(exit_p, 2),
                "notional": round(notional, 2),
                "pnl": round(pnl, 2),
                "pnl_pct": round(pnl_pct, 2) if pnl_pct is not None else 0.0,
                "cumulative_pnl": running_cum,
                "reason": (row.get("Reason") or "").strip(),
                "order_id": (row.get("Order ID") or "").strip(),
            }
        )

    # Sort closed records chronologically for accurate running cumulative totals
    closed_records.sort(key=lambda r: r["dt"])
    running_cum = 0.0
    for rec in closed_records:
        running_cum = round(running_cum + rec["pnl"], 2)
        rec["cumulative_pnl"] = running_cum

    daily_rows = _aggregate_period_buckets(
        closed_records,
        key_fn=lambda d: d.strftime("%Y-%m-%d"),
        label_fn=lambda d: d.strftime("%b %d, %Y"),
        current_key=cur_day_key,
        current_label=today_dt.strftime("%b %d, %Y"),
        open_unrealized=open_unrealized,
    )
    weekly_rows = _aggregate_period_buckets(
        closed_records,
        key_fn=lambda d: f"{d.isocalendar().year}-W{d.isocalendar().week:02d}",
        label_fn=lambda d: f"W{d.isocalendar().week:02d} · {d.isocalendar().year}",
        current_key=cur_week_key,
        current_label=f"W{cur_week_iso.week:02d} · {cur_week_iso.year}",
        open_unrealized=open_unrealized,
    )
    monthly_rows = _aggregate_period_buckets(
        closed_records,
        key_fn=lambda d: d.strftime("%Y-%m"),
        label_fn=lambda d: d.strftime("%b %Y"),
        current_key=cur_month_key,
        current_label=today_dt.strftime("%b %Y"),
        open_unrealized=open_unrealized,
    )
    yearly_rows = _aggregate_period_buckets(
        closed_records,
        key_fn=lambda d: d.strftime("%Y"),
        label_fn=lambda d: d.strftime("%Y"),
        current_key=cur_year_key,
        current_label=cur_year_key,
        open_unrealized=open_unrealized,
    )

    # Enrich daily rows with stored starting/ending equity when available from SQLite
    if daily_history:
        hist_map = {d.trading_date: d for d in daily_history}
        for row in daily_rows:
            dm = hist_map.get(row["period"])
            if dm is not None:
                row["starting_equity"] = round(dm.starting_equity, 2)
                row["ending_equity"] = round(dm.current_equity, 2)
                row["equity_change"] = round(dm.current_equity - dm.starting_equity, 2)

    # Per-symbol breakdown combining closed trades and open positions
    sym_map: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "symbol": "",
            "closed_trades": 0,
            "wins": 0,
            "losses": 0,
            "realized_pnl": 0.0,
            "open_qty": 0.0,
            "open_entry_price": None,
            "open_current_price": None,
            "unrealized_pnl": 0.0,
            "notional_traded": 0.0,
            "best_trade_pnl": None,
            "worst_trade_pnl": None,
            "_entry_sum": 0.0,
            "_exit_sum": 0.0,
        }
    )
    for rec in closed_records:
        s = sym_map[rec["symbol"]]
        s["symbol"] = rec["symbol"]
        s["closed_trades"] += 1
        if rec["pnl"] > 0:
            s["wins"] += 1
        elif rec["pnl"] < 0:
            s["losses"] += 1
        s["realized_pnl"] += rec["pnl"]
        s["notional_traded"] += rec["notional"]
        s["_entry_sum"] += rec["entry_price"]
        s["_exit_sum"] += rec["exit_price"]
        s["best_trade_pnl"] = (
            rec["pnl"] if s["best_trade_pnl"] is None else max(s["best_trade_pnl"], rec["pnl"])
        )
        s["worst_trade_pnl"] = (
            rec["pnl"] if s["worst_trade_pnl"] is None else min(s["worst_trade_pnl"], rec["pnl"])
        )

    for pos in open_positions_payload:
        sym = str(pos.get("symbol", "")).upper()
        if not sym:
            continue
        s = sym_map[sym]
        s["symbol"] = sym
        s["open_qty"] = float(pos.get("qty", 0.0))
        s["open_entry_price"] = pos.get("entry_price")
        s["open_current_price"] = pos.get("current_price")
        s["unrealized_pnl"] = round(float(pos.get("unrealized_pnl", 0.0)), 2)

    by_symbol: list[dict[str, Any]] = []
    for sym, s in sym_map.items():
        ct = s["closed_trades"]
        realized = round(s["realized_pnl"], 2)
        unrealized = round(s["unrealized_pnl"], 2)
        by_symbol.append(
            {
                "symbol": sym,
                "closed_trades": ct,
                "wins": s["wins"],
                "losses": s["losses"],
                "win_rate_pct": round((s["wins"] / ct) * 100.0, 1) if ct > 0 else 0.0,
                "realized_pnl": realized,
                "open_qty": s["open_qty"],
                "open_entry_price": s["open_entry_price"],
                "open_current_price": s["open_current_price"],
                "unrealized_pnl": unrealized,
                "net_pnl": round(realized + unrealized, 2),
                "avg_entry_price": round(s["_entry_sum"] / ct, 2) if ct > 0 else s["open_entry_price"],
                "avg_exit_price": round(s["_exit_sum"] / ct, 2) if ct > 0 else None,
                "notional_traded": round(s["notional_traded"], 2),
                "best_trade_pnl": round(s["best_trade_pnl"], 2) if s["best_trade_pnl"] is not None else None,
                "worst_trade_pnl": round(s["worst_trade_pnl"], 2) if s["worst_trade_pnl"] is not None else None,
            }
        )
    by_symbol.sort(key=lambda r: r["net_pnl"], reverse=True)

    # Summary KPIs across Day / Month / Year / All-Time
    wins_list = [r["pnl"] for r in closed_records if r["pnl"] > 0]
    losses_list = [r["pnl"] for r in closed_records if r["pnl"] < 0]
    gross_profit = round(sum(wins_list), 2)
    gross_loss = round(sum(losses_list), 2)
    profit_factor = (
        round(gross_profit / abs(gross_loss), 2)
        if gross_loss < 0
        else (None if gross_profit == 0 else 999.0)
    )
    closed_count = len(closed_records)
    all_time_realized = round(sum(r["pnl"] for r in closed_records), 2)

    cur_day_row = next((r for r in daily_rows if r["period"] == cur_day_key), None)
    cur_month_row = next((r for r in monthly_rows if r["period"] == cur_month_key), None)
    cur_year_row = next((r for r in yearly_rows if r["period"] == cur_year_key), None)

    best_rec = max(closed_records, key=lambda r: r["pnl"], default=None)
    worst_rec = min(closed_records, key=lambda r: r["pnl"], default=None)

    profit_curve: list[dict[str, Any]] = []
    if closed_records:
        profit_curve.append(
            {
                "tx": 0,
                "t": closed_records[0]["time_utc"],
                "symbol": "START",
                "trade_pnl": 0.0,
                "pnl_pct": 0.0,
                "cumulative_pnl": 0.0,
            }
        )
        for idx, rec in enumerate(closed_records, start=1):
            profit_curve.append(
                {
                    "tx": idx,
                    "t": rec["time_utc"],
                    "symbol": rec["symbol"],
                    "qty": rec["qty"],
                    "entry_price": rec["entry_price"],
                    "exit_price": rec["exit_price"],
                    "trade_pnl": rec["pnl"],
                    "pnl_pct": rec["pnl_pct"],
                    "cumulative_pnl": rec["cumulative_pnl"],
                    "reason": rec["reason"],
                }
            )

    summary = {
        "today_date": cur_day_key,
        "today_realized_pnl": cur_day_row["realized_pnl"] if cur_day_row else 0.0,
        "today_unrealized_pnl": open_unrealized,
        "today_total_pnl": cur_day_row["total_pnl"] if cur_day_row else open_unrealized,
        "today_trades": cur_day_row["trades"] if cur_day_row else 0,
        "today_wins": cur_day_row["wins"] if cur_day_row else 0,
        "today_losses": cur_day_row["losses"] if cur_day_row else 0,
        "mtd_key": cur_month_key,
        "mtd_label": cur_month_row["label"] if cur_month_row else cur_month_key,
        "mtd_realized_pnl": cur_month_row["realized_pnl"] if cur_month_row else 0.0,
        "mtd_total_pnl": cur_month_row["total_pnl"] if cur_month_row else open_unrealized,
        "mtd_trades": cur_month_row["trades"] if cur_month_row else 0,
        "mtd_wins": cur_month_row["wins"] if cur_month_row else 0,
        "mtd_losses": cur_month_row["losses"] if cur_month_row else 0,
        "ytd_key": cur_year_key,
        "ytd_realized_pnl": cur_year_row["realized_pnl"] if cur_year_row else 0.0,
        "ytd_total_pnl": cur_year_row["total_pnl"] if cur_year_row else open_unrealized,
        "ytd_trades": cur_year_row["trades"] if cur_year_row else 0,
        "ytd_wins": cur_year_row["wins"] if cur_year_row else 0,
        "ytd_losses": cur_year_row["losses"] if cur_year_row else 0,
        "all_time_realized_pnl": all_time_realized,
        "all_time_total_pnl": round(all_time_realized + open_unrealized, 2),
        "open_unrealized_pnl": open_unrealized,
        "closed_trades": closed_count,
        "wins": len(wins_list),
        "losses": len(losses_list),
        "win_rate_pct": round((len(wins_list) / closed_count) * 100.0, 1) if closed_count > 0 else 0.0,
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "profit_factor": profit_factor,
        "avg_win": round(gross_profit / len(wins_list), 2) if wins_list else 0.0,
        "avg_loss": round(gross_loss / len(losses_list), 2) if losses_list else 0.0,
        "avg_trade_pnl": round(all_time_realized / closed_count, 2) if closed_count > 0 else 0.0,
        "total_notional_traded": round(sum(r["notional"] for r in closed_records), 2),
        "best_trade": (
            {
                "symbol": best_rec["symbol"],
                "pnl": best_rec["pnl"],
                "pnl_pct": best_rec["pnl_pct"],
                "time_utc": best_rec["time_utc"],
            }
            if best_rec
            else None
        ),
        "worst_trade": (
            {
                "symbol": worst_rec["symbol"],
                "pnl": worst_rec["pnl"],
                "pnl_pct": worst_rec["pnl_pct"],
                "time_utc": worst_rec["time_utc"],
            }
            if worst_rec
            else None
        ),
    }

    return {
        "summary": summary,
        "daily": daily_rows,
        "weekly": weekly_rows,
        "monthly": monthly_rows,
        "yearly": yearly_rows,
        "by_symbol": by_symbol,
        "profit_curve": profit_curve,
    }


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

    def _sanitize_audit_events(self, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Ensure no configured API secrets can ever appear inside exported audit strings."""
        secrets = [
            s
            for s in (
                self.config.alpaca_api_key.strip(),
                self.config.alpaca_secret_key.strip(),
                self.config.gemini_api_key.strip(),
                self.config.openai_api_key.strip(),
            )
            if len(s) >= 6
        ]
        if not secrets:
            return events

        def _scrub(val: str) -> str:
            out = val
            for sec in secrets:
                if sec in out:
                    out = out.replace(sec, "[REDACTED]")
            return out

        cleaned: list[dict[str, Any]] = []
        for ev in events:
            cleaned.append(
                {
                    **ev,
                    "summary": _scrub(str(ev.get("summary", ""))),
                    "fields": {k: _scrub(str(v)) for k, v in (ev.get("fields") or {}).items()},
                }
            )
        return cleaned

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
        state_store: StateStore | None = None,
        ai_status: dict[str, Any] | None = None,
        breakout_radar: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Write sanitized `docs/status.json` and `docs/trades.csv`, then push if enabled."""
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        prices_map = {k.upper(): float(v) for k, v in (live_prices or {}).items() if v and v > 0}

        # Copy clean trades.csv into docs/trades.csv for direct public Excel download
        src_csv = Path(self.config.trades_csv_path)
        if src_csv.exists():
            shutil.copyfile(src_csv, self.public_csv_path)

        trade_rows = self._read_trades_csv()

        open_positions_payload: list[dict[str, Any]] = []
        total_unrealized = 0.0
        for sym, pos in sorted(positions.items()):
            tracked = tracked_positions.get(sym)
            curr_px = prices_map.get(sym, pos.current_price)
            if curr_px <= 0:
                curr_px = pos.avg_entry_price
            cost_basis = round(pos.avg_entry_price * pos.qty, 2)
            market_val = round(curr_px * pos.qty, 2)
            price_move = round(curr_px - pos.avg_entry_price, 2)
            upl = round((curr_px - pos.avg_entry_price) * pos.qty, 2)
            upl_pct = (
                round((upl / cost_basis) * 100.0, 2)
                if cost_basis > 0
                else 0.0
            )
            total_unrealized += upl
            entry_time = tracked.entry_time if tracked else None
            open_positions_payload.append(
                {
                    "symbol": sym,
                    "qty": pos.qty,
                    "entry_price": round(pos.avg_entry_price, 2),
                    "current_price": round(curr_px, 2),
                    "price_move": price_move,
                    "cost_basis": cost_basis,
                    "market_value": market_val,
                    "stop_loss": round(tracked.stop_loss, 2) if tracked and tracked.stop_loss else None,
                    "take_profit": round(tracked.take_profit, 2) if tracked and tracked.take_profit else None,
                    "unrealized_pnl": upl,
                    "unrealized_pnl_pct": upl_pct,
                    "entry_time": entry_time,
                    "hold_duration": format_hold_duration(entry_time) if entry_time else "",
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

        daily_history = state_store.get_daily_metrics_history() if state_store is not None else None
        pnl_breakdown = build_pnl_breakdown(
            trade_rows=trade_rows,
            open_positions_payload=open_positions_payload,
            daily_state=daily_state,
            daily_history=daily_history,
        )
        ps = pnl_breakdown["summary"]

        # Enrich trade rows with 1-based tx_number and computed Notional / Price Move if missing
        enriched_trades: list[dict[str, Any]] = []
        running_realized = 0.0
        for idx, raw in enumerate(trade_rows, start=1):
            row = dict(raw)
            qty_v = _parse_num(row.get("Qty"))
            entry_v = _parse_num(row.get("Entry Price"))
            exit_v = _parse_num(row.get("Exit Price"))
            curr_v = _parse_num(row.get("Current Price"))
            pnl_v = _parse_num(row.get("Profit/Loss ($)"))
            status_u = (row.get("Status") or "").strip().upper()
            if status_u == "CLOSED" and pnl_v is not None:
                running_realized = round(running_realized + pnl_v, 2)
                row["Cumulative P&L ($)"] = f"{running_realized:+.2f}"
            elif not (row.get("Cumulative P&L ($)") or "").strip():
                row["Cumulative P&L ($)"] = f"{running_realized:+.2f}"

            if not (row.get("Notional ($)") or "").strip() and qty_v and entry_v:
                row["Notional ($)"] = f"{(entry_v * qty_v):.2f}"
            if not (row.get("Price Move ($)") or "").strip() and entry_v:
                ref_p = exit_v if exit_v is not None else curr_v
                if ref_p is not None:
                    row["Price Move ($)"] = f"{(ref_p - entry_v):+.2f}"
            row["tx_number"] = idx
            enriched_trades.append(row)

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

        audit_events = self._sanitize_audit_events(
            parse_audit_log_events(self.config.audit_log_path, limit=MAX_AUDIT_EVENTS)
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
                "realized_pnl": ps["all_time_realized_pnl"],
                "circuit_breaker_triggered": bool(daily_state.circuit_breaker_triggered),
                "max_concurrent_positions": self.config.max_concurrent_positions,
            },
            "stats": {
                "closed_trades": ps["closed_trades"],
                "wins": ps["wins"],
                "losses": ps["losses"],
                "win_rate_pct": ps["win_rate_pct"],
                "profit_factor": ps["profit_factor"],
                "avg_win": ps["avg_win"],
                "avg_loss": ps["avg_loss"],
                "avg_trade_pnl": ps["avg_trade_pnl"],
                "best_trade": ps["best_trade"],
                "worst_trade": ps["worst_trade"],
            },
            "pnl_breakdown": pnl_breakdown,
            "open_positions": open_positions_payload,
            "open_orders": open_orders_payload,
            "trades": list(reversed(enriched_trades[-250:])),
            "equity_history": history,
            "audit_events": audit_events,
            "ai_engine": ai_status,
            "breakout_radar": breakout_radar,
        }

        if breakout_radar and isinstance(breakout_radar.get("signals"), list):
            sig_csv_path = self.docs_dir / "signals.csv"
            sig_headers = [
                "Detected (UTC)",
                "Symbol",
                "Source",
                "Score",
                "Vol Surge",
                "Suggested Buy ($)",
                "Current Price ($)",
                "Peak Price ($)",
                "Stop Loss ($)",
                "Take Profit ($)",
                "Live Return (%)",
                "If Bought $1k ($)",
                "Max Gain (%)",
                "Status",
                "Catalyst Headline",
                "AI Summary",
            ]
            tmp_sig = sig_csv_path.with_suffix(".csv.tmp")
            with tmp_sig.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(sig_headers)
                for s in breakout_radar["signals"]:
                    writer.writerow([
                        s.get("detected_at", ""),
                        s.get("symbol", ""),
                        s.get("source_tag", ""),
                        s.get("signal_score", ""),
                        f"{s.get('volume_ratio', '')}x",
                        s.get("suggested_buy_price", ""),
                        s.get("current_price", ""),
                        s.get("peak_price", ""),
                        s.get("stop_loss", ""),
                        s.get("take_profit", ""),
                        f"{s.get('sim_pnl_pct', 0):+.2f}%",
                        f"{s.get('sim_pnl_usd', 0):+.2f}",
                        f"{s.get('max_gain_pct', 0):+.2f}%",
                        s.get("status", ""),
                        s.get("catalyst_headline", ""),
                        s.get("ai_summary", ""),
                    ])
            tmp_sig.replace(sig_csv_path)

        tmp_json = self.status_json_path.with_suffix(".json.tmp")
        tmp_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_json.replace(self.status_json_path)

        if self.auto_push:
            self._maybe_git_push(force=force_push)

        return payload

    def _maybe_git_push(self, force: bool = False) -> bool:
        """Commit and push ONLY sanitized `docs/status.json`, `docs/trades.csv`, and `docs/signals.csv`."""
        now_mono = time.monotonic()
        if not force and (now_mono - self._last_push_mono) < self.push_interval_seconds:
            return False

        repo_root = self.docs_dir.parent
        if not (repo_root / ".git").exists():
            return False

        try:
            files_to_add = ["docs/status.json", "docs/trades.csv"]
            if (self.docs_dir / "signals.csv").exists():
                files_to_add.append("docs/signals.csv")
            subprocess.run(
                ["git", "add", *files_to_add],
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
                ["git", "pull", "--rebase", "origin", "main"],
                cwd=str(repo_root),
                capture_output=True,
                timeout=30,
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
