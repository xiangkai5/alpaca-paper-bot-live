"""Autonomous Alpaca live paper-trading bot orchestration loop and CLI entrypoint."""

from __future__ import annotations

import argparse
import signal
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Collection

import schedule

from ai_engine import HybridAIGatekeeper
from breakout_radar import (
    detect_early_volume_breakout,
    fetch_market_wide_movers,
    fetch_market_wide_news_candidates,
)
from broker import (
    AlpacaPaperBroker,
    BrokerOrder,
    MarketSession,
    determine_market_session,
)
from config import BotConfig
from data_feed import MarketDataFeed
from logger import TradeAuditLogger
from publisher import GitHubPagesPublisher
from risk_manager import RiskManager
from state_store import (
    OrderRecord,
    StateStore,
    TrackedPosition,
    current_trading_date_et,
    utc_now_iso,
)
from strategy import BaseStrategy, SignalAction, build_strategy


@dataclass
class CycleSummary:
    cycle_number: int
    session: str = "REGULAR"
    skipped_market_closed: bool = False
    circuit_breaker_active: bool = False
    entries_submitted: list[str] = field(default_factory=list)
    exits_submitted: list[str] = field(default_factory=list)
    rejected_signals: dict[str, str] = field(default_factory=dict)


class AutonomousTradingBot:
    """Orchestrates market-hour checks, data polling, signal evaluation, risk guards, and execution."""

    def __init__(
        self,
        config: BotConfig,
        broker: AlpacaPaperBroker | None = None,
        data_feed: MarketDataFeed | None = None,
        strategy: BaseStrategy | None = None,
        state_store: StateStore | None = None,
        risk_manager: RiskManager | None = None,
        audit_logger: TradeAuditLogger | None = None,
        publisher: GitHubPagesPublisher | None = None,
        ai_gatekeeper: HybridAIGatekeeper | None = None,
    ) -> None:
        self.config = config
        self.audit = audit_logger or TradeAuditLogger(config)
        self.state = state_store or StateStore(config.state_db_path)
        self.strategy = strategy or build_strategy(config)
        self.risk_manager = risk_manager or RiskManager(config, self.state)
        self.broker = broker or AlpacaPaperBroker(config, logger=self.audit.logger)
        self.data_feed = data_feed or MarketDataFeed(config, logger=self.audit.logger)
        self.ai_gatekeeper = ai_gatekeeper or HybridAIGatekeeper(
            config=config, logger=self.audit.logger
        )
        self.publisher = publisher or (
            GitHubPagesPublisher(
                config=config,
                docs_dir=config.github_pages_docs_dir,
                auto_push=config.github_pages_auto_push,
                push_interval_seconds=config.github_pages_push_interval_seconds,
                logger=self.audit.logger,
            )
            if config.github_pages_enabled
            else None
        )

        self.cycle_count = 0
        self._stop_requested = False
        self._cached_bars: dict[str, Any] = {}
        self._last_bars_fetch_mono: float = 0.0
        self._dynamic_symbols: list[str] = []
        self._last_screener_mono: float = 0.0
        self._recent_exit_mono: dict[str, float] = {}
        self._last_radar_mono: float = 0.0
        self._last_radar_scanned_count: int = 0
        self._last_radar_news_count: int = 0
        self._last_rejection_key: dict[str, tuple[str, str]] = {}

    def _run_breakout_radar(
        self,
        session: MarketSession,
        clock: Any,
        bars_by_symbol: dict[str, Any],
        live_price_map: dict[str, float],
    ) -> tuple[dict[str, Any] | None, bool]:
        """Scan entire US market for breaking news + early high-volume breakouts and track live profit."""
        if not self.config.breakout_radar_enabled:
            return None, False

        existing_signals = self.state.get_breakout_signals(limit=80)
        tracked_syms = list({str(s["symbol"]) for s in existing_signals if s.get("symbol")})

        # Refresh live prices for all tracked breakout suggestions every cycle
        radar_prices = dict(live_price_map)
        missing_tracked = [s for s in tracked_syms if s not in radar_prices]
        if missing_tracked:
            try:
                extra_snaps = self.data_feed.fetch_live_snapshots(
                    missing_tracked,
                    use_overnight_feed=(session == MarketSession.OVERNIGHT),
                    reference_time=clock.timestamp,
                )
                for sym, snap in extra_snaps.items():
                    if snap and snap.price > 0:
                        radar_prices[sym] = snap.price
            except Exception as exc:
                self.audit.log_error(f"Breakout radar tracked-price refresh error: {exc}")

        self.state.update_breakout_signal_prices(radar_prices)

        new_signals_found = False
        now_mono = time.monotonic()
        if (now_mono - self._last_radar_mono) >= self.config.breakout_scan_interval_seconds:
            self._last_radar_mono = now_mono
            try:
                news_map = fetch_market_wide_news_candidates(
                    self.config, limit=50, logger=self.audit.logger
                )
                movers = fetch_market_wide_movers(
                    self.config,
                    top=20,
                    min_price=max(5.0, self.config.min_entry_price),
                    logger=self.audit.logger,
                )
                self._last_radar_news_count = len(news_map)

                # Prioritize tickers with breaking news + top market movers (cap 40 for speed)
                candidates: list[str] = []
                seen_c: set[str] = set()
                for sym in (*news_map.keys(), *movers):
                    if sym not in seen_c:
                        seen_c.add(sym)
                        candidates.append(sym)
                    if len(candidates) >= 40:
                        break
                self._last_radar_scanned_count = len(candidates)

                # Fetch 5-min bars for candidates not already in our bar cache
                need_bars = [s for s in candidates if s not in bars_by_symbol]
                radar_bars: dict[str, Any] = {
                    s: bars_by_symbol[s] for s in candidates if s in bars_by_symbol
                }
                if need_bars:
                    fetched = self.data_feed.fetch_hourly_bars(need_bars)
                    radar_bars.update(fetched)

                radar_snaps = self.data_feed.fetch_live_snapshots(
                    candidates,
                    use_overnight_feed=(session == MarketSession.OVERNIGHT),
                    reference_time=clock.timestamp,
                )
                freq = self.data_feed.pandas_freq
                min_px = max(5.0, self.config.min_entry_price)
                relax_vol = session.is_extended and self.config.relax_volume_extended_hours

                for sym in candidates:
                    snap = radar_snaps.get(sym)
                    if snap and snap.price > 0:
                        radar_prices[sym] = snap.price
                    if self.state.has_recent_breakout_signal(sym, cooldown_minutes=120):
                        continue
                    df = MarketDataFeed.merge_live_snapshot_into_bars(
                        radar_bars.get(sym), snap, freq=freq
                    )
                    suggestion = detect_early_volume_breakout(
                        symbol=sym,
                        df=df,
                        news_items=news_map.get(sym),
                        min_price=min_px,
                        atr_stop_mult=self.config.atr_stop_multiplier,
                        atr_tp_mult=max(3.0, self.config.atr_tp_multiplier),
                        relax_volume=relax_vol,
                    )
                    if suggestion is None:
                        continue

                    # Enrich catalyst summary & sentiment via Gemini / lexicon when available
                    ai_summary = suggestion.ai_summary
                    sentiment_score: float | None = None
                    if self.config.ai_enabled and self.config.ai_llm_enabled:
                        try:
                            news_res = self.ai_gatekeeper.news_analyzer.analyze(
                                symbol=sym,
                                strategy_reason=suggestion.ai_summary,
                            )
                            if news_res.provider in {"gemini", "openai", "lexicon_fallback"}:
                                sentiment_score = news_res.sentiment_score
                                if news_res.summary:
                                    ai_summary = news_res.summary
                        except Exception:
                            pass

                    self.state.record_breakout_signal(
                        symbol=suggestion.symbol,
                        suggested_buy_price=suggestion.suggested_buy_price,
                        stop_loss=suggestion.stop_loss,
                        take_profit=suggestion.take_profit,
                        volume_ratio=suggestion.volume_ratio,
                        rsi=suggestion.rsi,
                        breakout_pct=suggestion.breakout_pct,
                        signal_score=suggestion.signal_score,
                        source_tag=suggestion.source_tag,
                        catalyst_headline=suggestion.catalyst_headline,
                        ai_summary=ai_summary,
                        sentiment_score=sentiment_score,
                        sim_invested=self.config.breakout_sim_stake,
                        detected_at=suggestion.detected_at,
                    )
                    new_signals_found = True
                    self.audit.log_info(
                        f"BREAKOUT_SIGNAL | symbol={suggestion.symbol} | "
                        f"suggested_buy=${suggestion.suggested_buy_price:.2f} | "
                        f"vol={suggestion.volume_ratio:.1f}x | score={suggestion.signal_score:.0f} | "
                        f"sl=${suggestion.stop_loss:.2f} | tp=${suggestion.take_profit:.2f} | "
                        f"source={suggestion.source_tag} | summary={ai_summary}"
                    )

                self.state.update_breakout_signal_prices(radar_prices)
            except Exception as exc:
                self.audit.log_error(f"Breakout radar scan error: {exc}")

        payload = {
            "enabled": True,
            "signal_only_mode": self.config.signal_only_mode,
            "sim_stake": self.config.breakout_sim_stake,
            "scanned_candidates": self._last_radar_scanned_count,
            "news_tickers_count": self._last_radar_news_count,
            "summary": self.state.get_breakout_signal_summary(limit=80),
            "signals": self.state.get_breakout_signals(limit=80),
        }
        return payload, new_signals_found

    def request_stop(self, *_args: Any) -> None:
        self._stop_requested = True
        self.audit.log_info("Shutdown signal received; finishing current step cleanly.")

    def _is_session_tradable(self, session: MarketSession) -> bool:
        if session == MarketSession.REGULAR:
            return True
        if self.config.allow_extended_hours and session.is_extended:
            return True
        return False

    def _get_active_watchlist(self, open_position_symbols: Collection[str] = ()) -> list[str]:
        """Combine core watchlist + open positions + live Alpaca Top Movers / Most Actives."""
        if self.config.dynamic_screener_enabled:
            now_mono = time.monotonic()
            if (
                not self._dynamic_symbols
                or (now_mono - self._last_screener_mono) >= self.config.dynamic_screener_refresh_seconds
            ):
                try:
                    found = self.data_feed.fetch_dynamic_screener_symbols(
                        top=self.config.dynamic_screener_top
                    )
                    if found:
                        self._dynamic_symbols = found
                        self._last_screener_mono = now_mono
                        self.audit.log_info(
                            f"Dynamic Market Screener refreshed: +{len(found)} hot tickers ({','.join(found)})"
                        )
                except Exception as exc:
                    self.audit.log_error(f"Dynamic screener refresh failed: {exc}")

        merged: list[str] = []
        seen: set[str] = set()
        for sym in (*self.config.watchlist, *open_position_symbols, *self._dynamic_symbols):
            s = str(sym).upper()
            if s and s not in seen:
                seen.add(s)
                merged.append(s)
        return merged

    def _get_bars_with_live_snapshots(
        self,
        session: MarketSession,
        reference_time: datetime | None = None,
        symbols: list[str] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Refresh historical bars periodically and overlay live snapshots every cycle."""
        active_symbols = symbols or list(self.config.watchlist)
        now_mono = time.monotonic()
        missing_cached = any(s not in self._cached_bars for s in active_symbols)
        if (
            not self._cached_bars
            or missing_cached
            or (now_mono - self._last_bars_fetch_mono) >= self.config.bar_refresh_seconds
        ):
            self._cached_bars = self.data_feed.fetch_hourly_bars(active_symbols)
            self._last_bars_fetch_mono = now_mono

        use_overnight = session == MarketSession.OVERNIGHT
        live_snaps = self.data_feed.fetch_live_snapshots(
            active_symbols,
            use_overnight_feed=use_overnight,
            reference_time=reference_time,
        )

        merged_bars: dict[str, Any] = {}
        freq = self.data_feed.pandas_freq
        for sym in active_symbols:
            base_df = self._cached_bars.get(sym)
            snap = live_snaps.get(sym)
            merged_bars[sym] = MarketDataFeed.merge_live_snapshot_into_bars(
                base_df, snap, freq=freq
            )

        return merged_bars, live_snaps

    # ------------------------------------------------------------------
    # State Reconciliation (Startup & Every Cycle)
    # ------------------------------------------------------------------

    def reconcile_state(
        self,
        trading_date: str,
        broker_positions: dict[str, Any],
        open_orders: list[BrokerOrder],
    ) -> None:
        """Sync SQLite ledger with live Alpaca positions & closed fills."""
        local_open = self.state.get_open_positions()
        pending_buy_symbols = {o.symbol for o in open_orders if o.side == "buy"}
        closed_orders_cache: list[BrokerOrder] | None = None

        # 1. Detect locally tracked positions that closed server-side (e.g., bracket SL/TP or extended limit sell filled)
        for sym, tracked in local_open.items():
            if sym not in broker_positions and sym not in pending_buy_symbols:
                if closed_orders_cache is None:
                    closed_orders_cache = self.broker.get_recent_closed_orders(limit=50)

                matching_sell = next(
                    (
                        o
                        for o in closed_orders_cache
                        if o.symbol == sym
                        and o.side == "sell"
                        and o.status == "filled"
                        and o.filled_avg_price is not None
                    ),
                    None,
                )
                exit_price = (
                    matching_sell.filled_avg_price
                    if matching_sell and matching_sell.filled_avg_price is not None
                    else tracked.entry_price
                )
                exit_order_id = matching_sell.order_id if matching_sell else ""
                exit_reason = "Server-side bracket SL/TP fill"
                if tracked.take_profit and exit_price >= tracked.take_profit * 0.999:
                    exit_reason = "Bracket Take-Profit filled"
                elif tracked.stop_loss and exit_price <= tracked.stop_loss * 1.001:
                    exit_reason = "Bracket Stop-Loss filled"

                closed_pos = self.state.close_position(
                    symbol=sym,
                    exit_price=exit_price,
                    exit_reason=exit_reason,
                    trading_date=trading_date,
                )
                self._recent_exit_mono[sym] = time.monotonic()
                realized = closed_pos.realized_pnl if closed_pos else 0.0
                if matching_sell:
                    self.state.record_order(
                        OrderRecord(
                            order_id=matching_sell.order_id,
                            symbol=sym,
                            side="sell",
                            qty=matching_sell.qty,
                            order_class=matching_sell.order_class,
                            entry_price=None,
                            stop_loss=matching_sell.stop_price,
                            take_profit=matching_sell.limit_price,
                            status=matching_sell.status,
                            filled_avg_price=exit_price,
                            submitted_at=matching_sell.created_at,
                        )
                    )
                self.audit.log_fill_confirmation(
                    symbol=sym,
                    side="sell",
                    qty=tracked.qty,
                    fill_price=exit_price,
                    order_id=exit_order_id,
                    realized_pnl=realized,
                    reason=exit_reason,
                    entry_price=tracked.entry_price,
                    entry_time=tracked.entry_time,
                    period_pnl=self.state.get_pnl_summary_by_period(trading_date),
                )

        # 2. Import or update any live Alpaca positions into SQLite
        for sym, pos in broker_positions.items():
            existing = local_open.get(sym)
            # Extract attached stop/limit prices from open sell legs if available
            sym_sell_orders = [o for o in open_orders if o.symbol == sym and o.side == "sell"]
            inferred_sl = next(
                (o.stop_price for o in sym_sell_orders if o.stop_price is not None),
                existing.stop_loss if existing else None,
            )
            inferred_tp = next(
                (
                    o.limit_price
                    for o in sym_sell_orders
                    if o.limit_price is not None and o.limit_price > pos.avg_entry_price
                ),
                existing.take_profit
                if (existing and existing.take_profit is not None and existing.take_profit > pos.avg_entry_price)
                else None,
            )

            # Log entry fill confirmation when an entry order transitions into a live position
            if existing is not None and existing.entry_order_id:
                ord_rec = self.state.get_order(existing.entry_order_id)
                if ord_rec is not None and ord_rec.status != "filled":
                    self.state.record_order(
                        OrderRecord(
                            order_id=ord_rec.order_id,
                            symbol=sym,
                            side=ord_rec.side,
                            qty=pos.qty,
                            order_class=ord_rec.order_class,
                            entry_price=pos.avg_entry_price,
                            stop_loss=inferred_sl,
                            take_profit=inferred_tp,
                            status="filled",
                            filled_avg_price=pos.avg_entry_price,
                            submitted_at=ord_rec.submitted_at,
                        )
                    )
                    self.audit.log_fill_confirmation(
                        symbol=sym,
                        side="buy",
                        qty=pos.qty,
                        fill_price=pos.avg_entry_price,
                        order_id=ord_rec.order_id,
                        reason="Entry order filled",
                    )

            self.state.upsert_open_position(
                TrackedPosition(
                    symbol=sym,
                    qty=pos.qty,
                    entry_price=pos.avg_entry_price,
                    entry_time=existing.entry_time if existing else utc_now_iso(),
                    stop_loss=inferred_sl,
                    take_profit=inferred_tp,
                    atr_at_entry=existing.atr_at_entry if existing else None,
                    entry_order_id=existing.entry_order_id if existing else None,
                    status="OPEN",
                )
            )

    def _execute_exit(
        self,
        symbol: str,
        pos: Any,
        reference_price: float,
        reason: str,
        session: MarketSession,
        trading_date: str,
        snapshot: Any = None,
        live_bid: float | None = None,
    ) -> bool:
        """Close an open position using market close (Regular) or extended-hours Limit Sell (24/5)."""
        if session.is_extended:
            # Prefer tight live bid when close to reference price for faster extended-hours fills
            limit_override = (
                live_bid
                if live_bid is not None and 0.98 * reference_price <= live_bid <= 1.02 * reference_price
                else None
            )
            exit_order = self.broker.submit_extended_hours_limit_sell(
                symbol=symbol,
                qty=pos.qty,
                reference_price=reference_price,
                limit_price=limit_override,
            )
        else:
            exit_order = self.broker.close_position_safely(symbol)

        exit_price = (
            exit_order.filled_avg_price
            if exit_order and exit_order.filled_avg_price is not None
            else reference_price
        )
        if exit_order:
            self.state.record_order(
                OrderRecord(
                    order_id=exit_order.order_id,
                    symbol=symbol,
                    side="sell",
                    qty=pos.qty,
                    order_class=exit_order.order_class,
                    entry_price=exit_price,
                    stop_loss=None,
                    take_profit=None,
                    status=exit_order.status,
                    filled_avg_price=exit_order.filled_avg_price,
                    submitted_at=exit_order.created_at,
                )
            )
            self.audit.log_order_submitted(
                order=exit_order,
                snapshot=snapshot,
                reason=f"[{session.value}] {reason}",
                session=session.value,
            )

        # In Regular hours (market close) or immediate fill, mark closed now.
        # For resting extended-hours limit exits, reconcile_state will book exact fill once executed.
        if not session.is_extended or (exit_order and exit_order.status == "filled"):
            closed_pos = self.state.close_position(
                symbol=symbol,
                exit_price=exit_price,
                exit_reason=reason,
                trading_date=trading_date,
            )
            self._recent_exit_mono[symbol.upper()] = time.monotonic()
            if exit_order and exit_order.status == "filled":
                self.audit.log_fill_confirmation(
                    symbol=symbol,
                    side="sell",
                    qty=pos.qty,
                    fill_price=exit_price,
                    order_id=exit_order.order_id,
                    realized_pnl=closed_pos.realized_pnl if closed_pos else None,
                    reason=reason,
                    entry_price=closed_pos.entry_price if closed_pos else pos.avg_entry_price,
                    entry_time=closed_pos.entry_time if closed_pos else None,
                    session=session.value,
                    period_pnl=self.state.get_pnl_summary_by_period(trading_date),
                )
        return True

    def _log_rejection_deduped(
        self,
        symbol: str,
        reason: str,
        snapshot: Any,
        stage: str,
    ) -> None:
        """Avoid spamming identical rejection lines on 15-second loops; log once per bar & stage."""
        bar_ts = snapshot.timestamp if snapshot is not None else ""
        key = (bar_ts, stage)
        if self._last_rejection_key.get(symbol) != key:
            self._last_rejection_key[symbol] = key
            self.audit.log_rejected_signal(
                symbol=symbol,
                reason=reason,
                snapshot=snapshot,
                stage=stage,
            )

    # ------------------------------------------------------------------
    # Single Scan & Execution Cycle
    # ------------------------------------------------------------------

    def run_cycle(self) -> CycleSummary:
        """Execute one full autonomous market scan, risk check, order routing, and dashboard update."""
        self.cycle_count += 1
        summary = CycleSummary(cycle_number=self.cycle_count)

        clock = self.broker.get_clock()
        session = determine_market_session(clock)
        summary.session = session.value
        trading_date = current_trading_date_et(clock.timestamp)
        self.audit.log_cycle_start(
            self.cycle_count,
            trading_date,
            clock.is_open,
            session_label=session.value,
        )

        if not self._is_session_tradable(session):
            self.audit.log_info(
                f"Session {session.value} is non-tradable "
                f"(allow_extended_hours={self.config.allow_extended_hours}). "
                f"Next regular open: {clock.next_open.isoformat()}. Sleeping cleanly."
            )
            summary.skipped_market_closed = True
            return summary

        account = self.broker.get_account()
        broker_positions = self.broker.get_open_positions()
        open_orders = self.broker.get_open_orders()

        # Sync SQLite ledger with live Alpaca state & closed fills
        self.reconcile_state(trading_date, broker_positions, open_orders)

        # Evaluate 3% daily loss circuit breaker
        prev_daily = self.state.get_daily_state(trading_date)
        was_tripped = prev_daily.circuit_breaker_triggered if prev_daily else False
        total_unrealized_pnl = sum(p.unrealized_pl for p in broker_positions.values())

        breaker_active, daily_state = self.risk_manager.evaluate_daily_circuit_breaker(
            trading_date=trading_date,
            current_equity=account.equity,
            unrealized_pnl=total_unrealized_pnl,
        )
        summary.circuit_breaker_active = breaker_active
        if breaker_active and not was_tripped:
            self.audit.log_circuit_breaker(
                daily_state.halted_reason or "Daily 3% drawdown threshold breached"
            )

        # Build dynamic active watchlist (core tickers + open positions + Alpaca Top Movers / Most Actives)
        active_watchlist = self._get_active_watchlist(broker_positions.keys())

        # Fetch historical bars (cached) + fresh live snapshots (`OVERNIGHT` overnight, `IEX`/`SIP` daytime)
        bars_by_symbol, live_snaps = self._get_bars_with_live_snapshots(
            session, reference_time=clock.timestamp, symbols=active_watchlist
        )
        # Train/refresh Local ML confidence model periodically (0 API tokens, uses cached bars)
        if self.config.ai_enabled and self.config.ai_ml_enabled:
            try:
                self.ai_gatekeeper.maybe_train_ml(bars_by_symbol)
            except Exception as exc:
                self.audit.log_error(f"Local ML training error: {exc}")

        overnight_feed_active = session == MarketSession.OVERNIGHT and bool(live_snaps)
        relax_vol = session.is_extended and self.config.relax_volume_extended_hours

        decisions = []
        decision_map = {}
        for sym in active_watchlist:
            df = bars_by_symbol.get(sym)
            has_pos = sym in broker_positions
            decision = self.strategy.evaluate(
                sym,
                df,
                has_open_position=has_pos,
                relax_volume_filter=relax_vol,
            )
            decisions.append(decision)
            decision_map[sym] = decision
            self.audit.log_indicator_reading(decision)

        # Pass 1A: Local Stop-Loss (2x ATR) & Take-Profit (3x ATR) enforcement
        # Critical during Overnight/Extended hours where Alpaca cannot hold server-side bracket stops.
        tracked_open = self.state.get_open_positions()

        # Ensure every live open position (including positions imported from prior sessions)
        # always has an active Stop-Loss (2x ATR) and Take-Profit (3x ATR) guardrail.
        for sym, pos in broker_positions.items():
            tr = tracked_open.get(sym)
            if tr is None:
                continue
            needs_sl = tr.stop_loss is None or tr.stop_loss <= 0 or tr.stop_loss >= pos.avg_entry_price
            needs_tp = tr.take_profit is None or tr.take_profit <= pos.avg_entry_price
            if needs_sl or needs_tp:
                dec = decision_map.get(sym)
                atr_val = (
                    tr.atr_at_entry
                    if (tr.atr_at_entry is not None and tr.atr_at_entry > 0)
                    else (
                        dec.snapshot.atr
                        if (dec and dec.snapshot and dec.snapshot.atr > 0)
                        else round(pos.avg_entry_price * 0.01, 4)
                    )
                )
                new_sl = (
                    max(0.01, round(pos.avg_entry_price - self.config.atr_stop_multiplier * atr_val, 2))
                    if needs_sl
                    else tr.stop_loss
                )
                new_tp = (
                    round(pos.avg_entry_price + self.config.atr_tp_multiplier * atr_val, 2)
                    if needs_tp
                    else tr.take_profit
                )
                updated_tr = TrackedPosition(
                    symbol=tr.symbol,
                    qty=tr.qty,
                    entry_price=tr.entry_price,
                    entry_time=tr.entry_time,
                    stop_loss=new_sl,
                    take_profit=new_tp,
                    atr_at_entry=round(atr_val, 4),
                    entry_order_id=tr.entry_order_id,
                    status=tr.status,
                )
                self.state.upsert_open_position(updated_tr)
                tracked_open[sym] = updated_tr
                self.audit.log_info(
                    f"Backfilled ATR guardrails for {sym}: entry=${pos.avg_entry_price:.2f}, "
                    f"SL=${new_sl:.2f}, TP=${new_tp:.2f} (ATR=${atr_val:.4f})"
                )

        pending_extended_sell_orders: dict[str, BrokerOrder] = {
            o.symbol: o
            for o in open_orders
            if o.side == "sell" and o.order_class != "bracket" and o.order_type == "limit"
        }
        pending_extended_sell_symbols = set(pending_extended_sell_orders.keys())

        # Pass 1A-0: Re-price stale resting extended-hours limit sells that have been stuck
        # unfilled for >= 5 minutes with a limit price > 0.3% above the current market price.
        for sym, stale_order in list(pending_extended_sell_orders.items()):
            if sym not in broker_positions:
                continue
            pos = broker_positions[sym]
            live_snap = live_snaps.get(sym)
            dec = decision_map.get(sym)
            if live_snap and live_snap.price > 0:
                live_price = live_snap.price
            elif pos.current_price > 0:
                live_price = pos.current_price
            elif dec and dec.snapshot:
                live_price = dec.snapshot.close
            else:
                continue

            order_age_sec = 0.0
            if stale_order.created_at:
                try:
                    created_dt = datetime.fromisoformat(
                        stale_order.created_at.replace("Z", "+00:00")
                    )
                    if created_dt.tzinfo is None:
                        created_dt = created_dt.replace(tzinfo=timezone.utc)
                    order_age_sec = (clock.timestamp - created_dt).total_seconds()
                except ValueError:
                    order_age_sec = 0.0

            if (
                order_age_sec >= 300.0
                and stale_order.limit_price is not None
                and stale_order.limit_price > live_price * 1.003
            ):
                reprice_reason = (
                    f"Re-pricing stale exit limit (${stale_order.limit_price:.2f} -> "
                    f"near ${live_price:.2f}, age={int(order_age_sec // 60)}m)"
                )
                try:
                    self._execute_exit(
                        symbol=sym,
                        pos=pos,
                        reference_price=live_price,
                        reason=reprice_reason,
                        session=session,
                        trading_date=trading_date,
                        snapshot=dec.snapshot if dec else None,
                        live_bid=live_snap.bid if live_snap else None,
                    )
                    if not session.is_extended:
                        broker_positions.pop(sym, None)
                    summary.exits_submitted.append(sym)
                except Exception as exc:
                    self.audit.log_error(
                        f"Failed to re-price stale exit for {sym}: {exc}", exc_info=True
                    )

        for sym in list(broker_positions.keys()):
            if sym in pending_extended_sell_symbols:
                continue
            if overnight_feed_active and sym not in live_snaps:
                # No fresh overnight quote for this symbol — wait for regular hours rather than selling into a stale book
                continue
            pos = broker_positions[sym]
            tracked = tracked_open.get(sym)
            dec = decision_map.get(sym)
            live_snap = live_snaps.get(sym)
            if live_snap and live_snap.price > 0:
                live_price = live_snap.price
            elif pos.current_price > 0:
                live_price = pos.current_price
            elif dec and dec.snapshot:
                live_price = dec.snapshot.close
            else:
                live_price = pos.avg_entry_price

            trigger_reason: str | None = None
            if tracked and tracked.stop_loss is not None and live_price <= tracked.stop_loss:
                trigger_reason = (
                    f"Local 2x ATR Stop-Loss triggered: price ${live_price:.2f} <= SL ${tracked.stop_loss:.2f}"
                )
            elif tracked and tracked.take_profit is not None and live_price >= tracked.take_profit:
                trigger_reason = (
                    f"Local 3x ATR Take-Profit triggered: price ${live_price:.2f} >= TP ${tracked.take_profit:.2f}"
                )

            if trigger_reason:
                try:
                    self._execute_exit(
                        symbol=sym,
                        pos=pos,
                        reference_price=live_price,
                        reason=trigger_reason,
                        session=session,
                        trading_date=trading_date,
                        snapshot=dec.snapshot if dec else None,
                        live_bid=live_snap.bid if live_snap else None,
                    )
                    broker_positions.pop(sym, None)
                    summary.exits_submitted.append(sym)
                except Exception as exc:
                    self.audit.log_error(
                        f"Failed local SL/TP exit for {sym}: {exc}", exc_info=True
                    )

        # Pass 1B: Mean-reversion / active EXIT signals (always permitted even if breaker active)
        for dec in decisions:
            if (
                dec.action == SignalAction.EXIT
                and dec.symbol in broker_positions
                and dec.symbol not in pending_extended_sell_symbols
            ):
                if overnight_feed_active and dec.symbol not in live_snaps:
                    continue
                try:
                    pos = broker_positions[dec.symbol]
                    live_snap = live_snaps.get(dec.symbol)
                    ref_price = (
                        live_snap.price
                        if live_snap and live_snap.price > 0
                        else (
                            dec.snapshot.close
                            if dec.snapshot
                            else (pos.current_price or pos.avg_entry_price)
                        )
                    )
                    self._execute_exit(
                        symbol=dec.symbol,
                        pos=pos,
                        reference_price=ref_price,
                        reason=dec.reason,
                        session=session,
                        trading_date=trading_date,
                        snapshot=dec.snapshot,
                        live_bid=live_snap.bid if live_snap else None,
                    )
                    broker_positions.pop(dec.symbol, None)
                    summary.exits_submitted.append(dec.symbol)
                except Exception as exc:
                    self.audit.log_error(
                        f"Failed to exit position {dec.symbol}: {exc}", exc_info=True
                    )

        # Pass 1C: Cancel stale resting unfilled BUY limit orders (>= 15 min old)
        # Prevents buying power from staying locked all day in missed extended-hours limit buys.
        stale_cancelled_buy_syms: set[str] = set()
        for o in open_orders:
            if o.side != "buy" or o.order_type != "limit" or o.symbol in broker_positions:
                continue
            if not o.created_at:
                continue
            try:
                created_dt = datetime.fromisoformat(o.created_at.replace("Z", "+00:00"))
                if created_dt.tzinfo is None:
                    created_dt = created_dt.replace(tzinfo=timezone.utc)
                age_sec = (clock.timestamp - created_dt).total_seconds()
            except ValueError:
                age_sec = 0.0
            if age_sec >= 900.0:
                try:
                    self.broker.cancel_open_orders_for_symbol(o.symbol)
                    stale_cancelled_buy_syms.add(o.symbol)
                    self.audit.log_info(
                        f"Cancelled stale unfilled BUY limit order for {o.symbol} "
                        f"(limit=${o.limit_price or 0:.2f}, age={int(age_sec // 60)}m) to free buying power."
                    )
                except Exception as exc:
                    self.audit.log_error(f"Failed to cancel stale BUY order for {o.symbol}: {exc}")

        if stale_cancelled_buy_syms:
            account = self.broker.get_account()
            open_orders = [o for o in open_orders if o.symbol not in stale_cancelled_buy_syms]

        # Pass 2: Process BUY signals & log rejected signals (skipped in Signal-Only Breakout Radar mode)
        active_open_symbols = set(broker_positions.keys())
        pending_buy_symbols = {
            o.symbol for o in open_orders if o.side == "buy"
        }
        remaining_buying_power = account.buying_power
        if self.config.max_trading_capital > 0:
            current_open_exposure = sum(abs(p.market_value) for p in broker_positions.values())
            remaining_buying_power = min(
                remaining_buying_power,
                max(0.0, self.config.max_trading_capital - current_open_exposure),
            )

        for dec in ([] if self.config.signal_only_mode else decisions):
            if dec.action == SignalAction.HOLD and dec.symbol not in active_open_symbols:
                self._log_rejection_deduped(
                    symbol=dec.symbol,
                    reason=dec.reason,
                    snapshot=dec.snapshot,
                    stage="STRATEGY",
                )
                summary.rejected_signals[dec.symbol] = dec.reason
                continue

            if dec.action != SignalAction.BUY:
                continue

            if dec.symbol in stale_cancelled_buy_syms:
                reason = f"Cooldown: just cancelled stale unfilled BUY order for {dec.symbol}"
                self._log_rejection_deduped(dec.symbol, reason, dec.snapshot, stage="RISK")
                summary.rejected_signals[dec.symbol] = reason
                continue

            if self.config.reentry_cooldown_seconds > 0:
                last_exit = self._recent_exit_mono.get(dec.symbol)
                if last_exit is not None:
                    elapsed = time.monotonic() - last_exit
                    if elapsed < self.config.reentry_cooldown_seconds:
                        rem_min = max(1, int((self.config.reentry_cooldown_seconds - elapsed) // 60) + 1)
                        reason = f"Anti-churn cooldown: {dec.symbol} closed recently ({rem_min}m remaining)"
                        self._log_rejection_deduped(dec.symbol, reason, dec.snapshot, stage="RISK")
                        summary.rejected_signals[dec.symbol] = reason
                        continue

            if session.is_extended and live_snaps and dec.symbol not in live_snaps:
                reason = f"Extended-hours guard: no fresh live {session.value} quote for {dec.symbol} (waiting for Regular Hours)"
                self._log_rejection_deduped(dec.symbol, reason, dec.snapshot, stage="RISK")
                summary.rejected_signals[dec.symbol] = reason
                continue

            if dec.entry_price is None or dec.atr is None:
                reason = "Missing entry price or ATR in strategy BUY signal"
                self._log_rejection_deduped(dec.symbol, reason, dec.snapshot, stage="RISK")
                summary.rejected_signals[dec.symbol] = reason
                continue

            # Hybrid AI Gatekeeper & Dynamic Position Sizer (only called if portfolio slots allow a new trade)
            ai_size_multiplier = 1.0
            ai_reason_suffix = ""
            active_now = active_open_symbols | pending_buy_symbols
            can_open_slot = (
                not daily_state.circuit_breaker_triggered
                and dec.symbol not in active_now
                and len(active_now) < self.config.max_concurrent_positions
            )
            if self.config.ai_enabled and can_open_slot:
                ai_dec = self.ai_gatekeeper.evaluate_buy(
                    symbol=dec.symbol,
                    df=bars_by_symbol.get(dec.symbol),
                    strategy_reason=dec.reason,
                    snapshot=dec.snapshot,
                    bars_by_symbol=bars_by_symbol,
                )
                self.audit.log_ai_decision(ai_dec)
                if not ai_dec.approved:
                    self._log_rejection_deduped(
                        symbol=dec.symbol,
                        reason=ai_dec.reason,
                        snapshot=dec.snapshot,
                        stage="AI",
                    )
                    summary.rejected_signals[dec.symbol] = ai_dec.reason
                    continue
                ai_size_multiplier = ai_dec.size_multiplier
                ai_reason_suffix = f" | {ai_dec.reason}"

            assessment = self.risk_manager.validate_new_entry(
                symbol=dec.symbol,
                entry_price=dec.entry_price,
                atr=dec.atr,
                equity=account.equity,
                buying_power=remaining_buying_power,
                open_position_symbols=active_open_symbols,
                pending_order_symbols=pending_buy_symbols,
                daily_state=daily_state,
                size_multiplier=ai_size_multiplier,
            )

            if not assessment.approved or assessment.trade_plan is None:
                self._log_rejection_deduped(
                    symbol=dec.symbol,
                    reason=assessment.reason,
                    snapshot=dec.snapshot,
                    stage="RISK",
                )
                summary.rejected_signals[dec.symbol] = assessment.reason
                continue

            plan = assessment.trade_plan
            live_snap = live_snaps.get(plan.symbol)
            try:
                if session.is_extended:
                    limit_override = (
                        live_snap.ask
                        if live_snap
                        and live_snap.ask is not None
                        and 0.98 * plan.entry_price <= live_snap.ask <= 1.02 * plan.entry_price
                        else None
                    )
                    order = self.broker.submit_extended_hours_limit_buy(
                        plan, limit_price=limit_override
                    )
                    order_class_label = "extended_limit"
                else:
                    order = self.broker.submit_bracket_buy(plan)
                    order_class_label = order.order_class or "bracket"

                self._last_rejection_key.pop(plan.symbol, None)
                self.state.record_order(
                    OrderRecord(
                        order_id=order.order_id,
                        symbol=plan.symbol,
                        side="buy",
                        qty=plan.qty,
                        order_class=order_class_label,
                        entry_price=plan.entry_price,
                        stop_loss=plan.stop_loss,
                        take_profit=plan.take_profit,
                        status=order.status,
                        filled_avg_price=order.filled_avg_price,
                        submitted_at=order.created_at,
                    )
                )
                self.state.upsert_open_position(
                    TrackedPosition(
                        symbol=plan.symbol,
                        qty=plan.qty,
                        entry_price=order.filled_avg_price or plan.entry_price,
                        entry_time=utc_now_iso(),
                        stop_loss=plan.stop_loss,
                        take_profit=plan.take_profit,
                        atr_at_entry=plan.atr,
                        entry_order_id=order.order_id,
                        status="OPEN",
                    )
                )
                self.audit.log_order_submitted(
                    order=order,
                    trade_plan=plan,
                    snapshot=dec.snapshot,
                    reason=f"[{session.value}] {dec.reason} | {assessment.reason}{ai_reason_suffix}",
                    session=session.value,
                )
                if order.status == "filled" and order.filled_avg_price is not None:
                    self.audit.log_fill_confirmation(
                        symbol=plan.symbol,
                        side="buy",
                        qty=plan.qty,
                        fill_price=order.filled_avg_price,
                        order_id=order.order_id,
                        reason=f"[{session.value}] Immediate entry fill",
                        session=session.value,
                    )

                pending_buy_symbols.add(plan.symbol)
                remaining_buying_power = max(0.0, remaining_buying_power - plan.position_value)
                summary.entries_submitted.append(plan.symbol)
            except Exception as exc:
                self.audit.log_error(
                    f"Order submission failed for {plan.symbol}: {exc}", exc_info=True
                )

        # Refresh snapshot for console dashboard & live Excel P&L sheet
        latest_account = self.broker.get_account()
        latest_positions = self.broker.get_open_positions()
        latest_orders = self.broker.get_open_orders()
        tracked_positions = self.state.get_open_positions()

        live_price_map: dict[str, float] = {}
        # Lowest priority: last historical bar close (can be stale during overnight/pre-market)
        for dec in decisions:
            if dec.snapshot and dec.snapshot.close > 0:
                live_price_map[dec.symbol] = dec.snapshot.close
        # Higher priority: Alpaca's live broker mark-to-market price for open positions
        for sym, pos in latest_positions.items():
            if pos.current_price > 0:
                live_price_map[sym] = pos.current_price
        # Highest priority: fresh real-time snapshot quote when available
        for sym, snap in live_snaps.items():
            if snap and snap.price > 0:
                live_price_map[sym] = snap.price

        all_pending = pending_buy_symbols | {o.symbol for o in latest_orders if o.side == "buy"}
        self.audit.refresh_csv_prices(
            latest_positions,
            live_price_map,
            pending_symbols=all_pending,
            tracked_positions=tracked_positions,
        )

        _, latest_daily = self.risk_manager.evaluate_daily_circuit_breaker(
            trading_date=trading_date,
            current_equity=latest_account.equity,
            unrealized_pnl=sum(p.unrealized_pl for p in latest_positions.values()),
        )

        breakout_radar_payload, new_breakout_found = self._run_breakout_radar(
            session=session,
            clock=clock,
            bars_by_symbol=bars_by_symbol,
            live_price_map=live_price_map,
        )

        had_trade_activity = bool(summary.entries_submitted or summary.exits_submitted)
        published_payload: dict[str, Any] | None = None
        if self.publisher is not None:
            try:
                published_payload = self.publisher.publish(
                    account=latest_account,
                    daily_state=latest_daily,
                    session_label=session.value,
                    strategy_name=self.strategy.name,
                    positions=latest_positions,
                    tracked_positions=tracked_positions,
                    open_orders=latest_orders,
                    live_prices=live_price_map,
                    force_push=had_trade_activity or new_breakout_found,
                    state_store=self.state,
                    ai_status=self.ai_gatekeeper.get_status_payload(),
                    breakout_radar=breakout_radar_payload,
                )
            except Exception as exc:
                self.audit.log_error(f"Dashboard publish error: {exc}", exc_info=True)

        pnl_breakdown = published_payload.get("pnl_breakdown") if published_payload else None
        if pnl_breakdown and (self.cycle_count == 1 or self.cycle_count % 20 == 0 or had_trade_activity):
            self.audit.log_pnl_summary(
                account=latest_account,
                daily_state=latest_daily,
                pnl_summary=pnl_breakdown.get("summary", {}),
                positions=latest_positions,
                session_label=session.value,
            )

        self.audit.render_dashboard(
            account=latest_account,
            daily_state=latest_daily,
            clock=clock,
            positions=latest_positions,
            tracked_positions=tracked_positions,
            open_orders=latest_orders,
            decisions=decisions,
            cycle_number=self.cycle_count,
            session_label=session.value,
            pnl_breakdown=pnl_breakdown,
        )
        return summary

    def run_cycle_safe(self) -> None:
        try:
            self.run_cycle()
        except Exception as exc:
            self.audit.log_error(f"Unhandled error during scan cycle: {exc}", exc_info=True)

    # ------------------------------------------------------------------
    # Autonomous Scheduler Loop
    # ------------------------------------------------------------------

    def _sleep_interruptible(self, seconds: float) -> None:
        deadline = time.monotonic() + max(0.0, seconds)
        while not self._stop_requested and time.monotonic() < deadline:
            time.sleep(min(1.0, deadline - time.monotonic()))

    def run_forever(self, max_runtime_minutes: float = 0.0) -> None:
        """Run autonomously on a fast second-level schedule across Regular or 24/5 sessions."""
        signal.signal(signal.SIGINT, self.request_stop)
        signal.signal(signal.SIGTERM, self.request_stop)

        deadline_mono = (
            time.monotonic() + max_runtime_minutes * 60.0
            if max_runtime_minutes > 0
            else None
        )

        mode_label = "24/5 (Overnight + Pre/After + Regular)" if self.config.allow_extended_hours else "Regular Hours Only"
        self.audit.log_info(
            f"Starting Alpaca Autonomous Paper-Trading Bot | mode={mode_label} | "
            f"strategy={self.strategy.name} | watchlist={','.join(self.config.watchlist)} | "
            f"scan_interval={self.config.poll_interval_seconds}s | "
            f"bar_refresh={self.config.bar_refresh_seconds}s | "
            f"max_runtime={f'{max_runtime_minutes:.0f}m' if max_runtime_minutes > 0 else 'unlimited'} | "
            f"endpoint={self.config.alpaca_base_url}"
        )

        # Execute an initial cycle immediately on startup
        self.run_cycle_safe()

        schedule.clear()
        schedule.every(self.config.poll_interval_seconds).seconds.do(self.run_cycle_safe)

        while not self._stop_requested:
            if deadline_mono is not None and time.monotonic() >= deadline_mono:
                self.audit.log_info(
                    f"Reached max runtime ({max_runtime_minutes:.0f}m); exiting cleanly for next scheduled handoff."
                )
                break
            try:
                clock = self.broker.get_clock()
                session = determine_market_session(clock)
                if not self._is_session_tradable(session):
                    now_utc = datetime.now(timezone.utc)
                    seconds_to_open = max(
                        60.0,
                        (clock.next_open - now_utc).total_seconds(),
                    )
                    # Sleep in bounded chunks (max 15 minutes) so weekend/overnight transitions wake promptly
                    sleep_chunk = min(seconds_to_open, 900.0)
                    if deadline_mono is not None:
                        sleep_chunk = min(sleep_chunk, max(1.0, deadline_mono - time.monotonic()))
                    self.audit.log_info(
                        f"Session {session.value} non-tradable. Sleeping {sleep_chunk / 60:.1f}m "
                        f"(next regular open: {clock.next_open.isoformat()})."
                    )
                    self._sleep_interruptible(sleep_chunk)
                    continue

                schedule.run_pending()
                self._sleep_interruptible(1.0)
            except Exception as exc:
                self.audit.log_error(f"Scheduler loop error: {exc}", exc_info=True)
                self._sleep_interruptible(15.0)

        self.audit.log_info("Bot stopped cleanly.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Autonomous Alpaca Paper-Trading Bot (1H Momentum & Volatility Reversion)"
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single scan/execution cycle and exit immediately.",
    )
    parser.add_argument(
        "--max-runtime-minutes",
        type=float,
        default=0.0,
        help="Optional clean shutdown timer in minutes (0 = run indefinitely).",
    )
    parser.add_argument(
        "--env-file",
        type=str,
        default=None,
        help="Optional path to a custom .env file.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = BotConfig.from_env(env_file=args.env_file)
        config.validate_credentials()
    except ValueError as exc:
        print(f"[CONFIG ERROR] {exc}", file=sys.stderr)
        return 1

    bot = AutonomousTradingBot(config)
    if args.once:
        bot.run_cycle()
    else:
        bot.run_forever(max_runtime_minutes=args.max_runtime_minutes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
