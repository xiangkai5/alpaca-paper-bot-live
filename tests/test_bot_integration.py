"""End-to-end integration tests with mocked Alpaca APIs, SQLite ledger, and CSV/audit logs."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from alpaca.trading.enums import OrderClass, OrderSide
from alpaca.trading.requests import MarketOrderRequest
from rich.console import Console

from broker import AlpacaPaperBroker
from config import BotConfig
from data_feed import MarketDataFeed
from logger import TradeAuditLogger
from main import AutonomousTradingBot
from state_store import OrderRecord, StateStore, TrackedPosition
from tests.conftest import (
    build_downtrend_oversold_bars,
    build_exit_above_mid_bb_bars,
    build_uptrend_pullback_bars,
    make_mock_barset,
    make_mock_trading_client,
    make_test_config,
)


class TestPaperEndpointSecurity:
    """Ensure the bot strictly refuses non-paper Alpaca endpoints."""

    def test_config_rejects_live_endpoint(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="Live trading is prohibited"):
            make_test_config(tmp_path, alpaca_base_url="https://api.alpaca.markets")

    def test_broker_rejects_live_endpoint_even_if_bypassed(self, tmp_path: Path) -> None:
        cfg = make_test_config(tmp_path)
        object.__setattr__(cfg, "alpaca_base_url", "https://api.alpaca.markets")
        with pytest.raises(ValueError, match="refuses non-paper endpoint"):
            AlpacaPaperBroker(cfg, trading_client=MagicMock())


class TestEndToEndBotCycle:
    """Verify full autonomous scan cycles with mocked Alpaca Trading & Market Data APIs."""

    def test_market_closed_skips_scan_cleanly(self, tmp_path: Path) -> None:
        cfg = make_test_config(tmp_path, allow_extended_hours=False)
        mock_tc = make_mock_trading_client(is_open=False)
        mock_dc = MagicMock()

        broker = AlpacaPaperBroker(cfg, trading_client=mock_tc)
        feed = MarketDataFeed(cfg, data_client=mock_dc)
        audit = TradeAuditLogger(cfg, console=Console(file=io.StringIO()))

        bot = AutonomousTradingBot(cfg, broker=broker, data_feed=feed, audit_logger=audit)
        summary = bot.run_cycle()

        assert summary.skipped_market_closed is True
        mock_dc.get_stock_bars.assert_not_called()
        mock_tc.submit_order.assert_not_called()

    def test_full_entry_cycle_submits_bracket_order_logs_csv_and_persists_state(
        self, tmp_path: Path
    ) -> None:
        cfg = make_test_config(tmp_path, watchlist=("NVDA", "AMD"))

        mock_tc = make_mock_trading_client(is_open=True, equity=100_000.0, buying_power=100_000.0)
        mock_tc.submit_order.return_value = SimpleNamespace(
            id="ord-bracket-001",
            symbol="NVDA",
            side="buy",
            qty="51",
            type="market",
            order_class="bracket",
            status="accepted",
            limit_price=None,
            stop_price=None,
            filled_avg_price=None,
            created_at="2026-06-15T15:00:00Z",
        )

        # NVDA meets all 4 long pullback criteria; AMD is in downtrend (rejected by 200 EMA)
        mock_dc = MagicMock()
        mock_dc.get_stock_bars.return_value = make_mock_barset(
            {
                "NVDA": build_uptrend_pullback_bars(),
                "AMD": build_downtrend_oversold_bars(),
            }
        )

        console_buf = io.StringIO()
        audit = TradeAuditLogger(cfg, console=Console(file=console_buf, width=140))
        broker = AlpacaPaperBroker(cfg, trading_client=mock_tc)
        feed = MarketDataFeed(cfg, data_client=mock_dc)

        bot = AutonomousTradingBot(cfg, broker=broker, data_feed=feed, audit_logger=audit)
        summary = bot.run_cycle()

        # Verify NVDA entered via OrderClass.BRACKET and AMD rejected
        assert summary.entries_submitted == ["NVDA"]
        assert "AMD" in summary.rejected_signals
        assert "200 EMA" in summary.rejected_signals["AMD"]

        # Verify exact Bracket order request sent to Alpaca SDK
        mock_tc.submit_order.assert_called_once()
        submitted_req = mock_tc.submit_order.call_args.kwargs["order_data"]
        assert isinstance(submitted_req, MarketOrderRequest)
        assert submitted_req.symbol == "NVDA"
        assert submitted_req.side == OrderSide.BUY
        assert submitted_req.order_class == OrderClass.BRACKET
        assert submitted_req.stop_loss is not None
        assert submitted_req.take_profit is not None
        assert submitted_req.stop_loss.stop_price < 193.0 < submitted_req.take_profit.limit_price

        # Verify SQLite state persistence
        reopened_store = StateStore(cfg.state_db_path)
        tracked = reopened_store.get_position("NVDA")
        assert tracked is not None
        assert tracked.status == "OPEN"
        assert tracked.stop_loss == pytest.approx(submitted_req.stop_loss.stop_price)
        assert tracked.take_profit == pytest.approx(submitted_req.take_profit.limit_price)
        assert tracked.entry_order_id == "ord-bracket-001"

        # Verify trade_audit.log and clean Excel-ready trades.csv (only real trades, no rejections)
        audit_text = cfg.audit_log_path.read_text(encoding="utf-8")
        assert "ORDER_SUBMITTED" in audit_text
        assert "ord-bracket-001" in audit_text
        assert "REJECTED_STRATEGY" in audit_text

        with cfg.trades_csv_path.open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == 1
        assert rows[0]["Symbol"] == "NVDA"
        assert rows[0]["Action"] == "BUY"
        assert rows[0]["Status"] == "OPEN"
        assert rows[0]["Order ID"] == "ord-bracket-"

        # Verify Rich dashboard rendered key account & watchlist sections
        dash_output = console_buf.getvalue()
        assert "Active Paper Positions" in dash_output
        assert "1H Watchlist Signal Scan" in dash_output
        assert "$100,000.00" in dash_output

    def test_mean_reversion_exit_cancels_bracket_orders_and_closes_position(
        self, tmp_path: Path
    ) -> None:
        cfg = make_test_config(tmp_path, watchlist=("MSFT",))

        open_pos = SimpleNamespace(
            symbol="MSFT",
            qty="25",
            avg_entry_price="172.00",
            current_price="188.00",
            market_value="4700.00",
            unrealized_pl="400.00",
            unrealized_plpc="0.093",
        )
        bracket_child_sl = SimpleNamespace(
            id="child-sl-99",
            symbol="MSFT",
            side="sell",
            qty="25",
            type="stop",
            order_class="bracket",
            status="held",
            limit_price=None,
            stop_price="165.00",
            filled_avg_price=None,
            created_at="2026-06-15T14:00:00Z",
        )
        mock_tc = make_mock_trading_client(
            is_open=True,
            equity=100_400.0,
            buying_power=95_700.0,
            positions=[open_pos],
            open_orders=[bracket_child_sl],
        )
        mock_tc.close_position.return_value = SimpleNamespace(
            id="ord-exit-100",
            symbol="MSFT",
            side="sell",
            qty="25",
            type="market",
            order_class="simple",
            status="filled",
            limit_price=None,
            stop_price=None,
            filled_avg_price="188.00",
            created_at="2026-06-15T15:00:00Z",
        )

        mock_dc = MagicMock()
        mock_dc.get_stock_bars.return_value = make_mock_barset(
            {"MSFT": build_exit_above_mid_bb_bars()}
        )

        audit = TradeAuditLogger(cfg, console=Console(file=io.StringIO()))
        bot = AutonomousTradingBot(
            cfg,
            broker=AlpacaPaperBroker(cfg, trading_client=mock_tc),
            data_feed=MarketDataFeed(cfg, data_client=mock_dc),
            audit_logger=audit,
        )
        summary = bot.run_cycle()

        assert summary.exits_submitted == ["MSFT"]
        mock_tc.cancel_order_by_id.assert_called_once_with("child-sl-99")
        mock_tc.close_position.assert_called_once_with("MSFT")

        closed_pos = bot.state.get_position("MSFT")
        assert closed_pos is not None
        assert closed_pos.status == "CLOSED"
        assert closed_pos.realized_pnl == pytest.approx(400.0)

    def test_restart_reconciliation_detects_server_side_stop_loss_and_triggers_breaker(
        self, tmp_path: Path
    ) -> None:
        cfg = make_test_config(tmp_path, watchlist=("NVDA",))
        store = StateStore(cfg.state_db_path)

        # Pre-populate state as if the bot opened a position earlier today and restarted
        store.init_or_get_daily_state("2026-06-15", starting_equity=100_000.0)
        store.upsert_open_position(
            TrackedPosition(
                symbol="TSLA",
                qty=100,
                entry_price=250.0,
                entry_time="2026-06-15T13:35:00Z",
                stop_loss=215.0,
                take_profit=302.5,
                atr_at_entry=17.5,
                entry_order_id="ord-tsla-entry",
                status="OPEN",
            )
        )
        store.record_order(
            OrderRecord(
                order_id="ord-tsla-entry",
                symbol="TSLA",
                side="buy",
                qty=100,
                order_class="bracket",
                entry_price=250.0,
                stop_loss=215.0,
                take_profit=302.5,
                status="filled",
                filled_avg_price=250.0,
                submitted_at="2026-06-15T13:35:00Z",
            )
        )

        # On restart, TSLA position is gone from Alpaca because bracket SL filled at $215 (-$3,500 = -3.5%)
        filled_sl = SimpleNamespace(
            id="ord-tsla-sl",
            symbol="TSLA",
            side="sell",
            qty="100",
            type="stop",
            order_class="bracket",
            status="filled",
            limit_price=None,
            stop_price="215.00",
            filled_avg_price="215.00",
            created_at="2026-06-15T14:20:00Z",
        )
        mock_tc = make_mock_trading_client(
            is_open=True,
            equity=96_500.0,
            buying_power=96_500.0,
            positions=[],
            open_orders=[],
            closed_orders=[filled_sl],
        )
        # Even though NVDA has a valid BUY signal, the 3% daily circuit breaker must block it!
        mock_dc = MagicMock()
        mock_dc.get_stock_bars.return_value = make_mock_barset(
            {"NVDA": build_uptrend_pullback_bars()}
        )

        audit = TradeAuditLogger(cfg, console=Console(file=io.StringIO()))
        bot = AutonomousTradingBot(
            cfg,
            broker=AlpacaPaperBroker(cfg, trading_client=mock_tc),
            data_feed=MarketDataFeed(cfg, data_client=mock_dc),
            audit_logger=audit,
        )
        summary = bot.run_cycle()

        assert summary.circuit_breaker_active is True
        assert summary.entries_submitted == []
        assert "NVDA" in summary.rejected_signals
        assert "circuit breaker" in summary.rejected_signals["NVDA"].lower()
        mock_tc.submit_order.assert_not_called()

        # Verify TSLA closed in SQLite with -$3,500 realized P&L
        tsla_rec = bot.state.get_position("TSLA")
        assert tsla_rec is not None
        assert tsla_rec.status == "CLOSED"
        assert tsla_rec.realized_pnl == pytest.approx(-3_500.0)
        assert "Stop-Loss" in (tsla_rec.exit_reason or "")


class TestOvernightAnd24x5Trading:
    """Verify 24/5 session detection, overnight extended-hours Limit orders, local SL/TP, and weekend sleep."""

    def test_market_session_classification(self) -> None:
        from datetime import datetime, timezone
        from broker import MarketClock, MarketSession, determine_market_session

        # Tuesday 11:00 AM ET (15:00 UTC in June EDT) -> REGULAR
        clk_reg = MarketClock(
            is_open=True,
            timestamp=datetime(2026, 6, 16, 15, 0, tzinfo=timezone.utc),
            next_open=datetime(2026, 6, 17, 13, 30, tzinfo=timezone.utc),
            next_close=datetime(2026, 6, 16, 20, 0, tzinfo=timezone.utc),
        )
        assert determine_market_session(clk_reg) == MarketSession.REGULAR

        # Tuesday 9:30 PM ET (01:30 UTC Wed in EDT) -> OVERNIGHT
        clk_ov = MarketClock(
            is_open=False,
            timestamp=datetime(2026, 6, 17, 1, 30, tzinfo=timezone.utc),
            next_open=datetime(2026, 6, 17, 13, 30, tzinfo=timezone.utc),
            next_close=datetime(2026, 6, 17, 20, 0, tzinfo=timezone.utc),
        )
        assert determine_market_session(clk_ov) == MarketSession.OVERNIGHT

        # Saturday 10:00 AM ET -> WEEKEND_CLOSED
        clk_wk = MarketClock(
            is_open=False,
            timestamp=datetime(2026, 6, 20, 14, 0, tzinfo=timezone.utc),
            next_open=datetime(2026, 6, 22, 13, 30, tzinfo=timezone.utc),
            next_close=datetime(2026, 6, 22, 20, 0, tzinfo=timezone.utc),
        )
        assert determine_market_session(clk_wk) == MarketSession.WEEKEND_CLOSED

        # Weekday 11:00 AM ET while clock.is_open is False -> HOLIDAY_CLOSED
        clk_hol = MarketClock(
            is_open=False,
            timestamp=datetime(2026, 6, 19, 15, 0, tzinfo=timezone.utc),
            next_open=datetime(2026, 6, 22, 13, 30, tzinfo=timezone.utc),
            next_close=datetime(2026, 6, 22, 20, 0, tzinfo=timezone.utc),
        )
        assert determine_market_session(clk_hol) == MarketSession.HOLIDAY_CLOSED

    def test_overnight_entry_submits_extended_hours_limit_order(self, tmp_path: Path) -> None:
        from datetime import datetime, timezone
        from alpaca.trading.enums import TimeInForce
        from alpaca.trading.requests import LimitOrderRequest

        cfg = make_test_config(
            tmp_path,
            watchlist=("NVDA",),
            allow_extended_hours=True,
            extended_hours_limit_slippage_pct=0.002,
            relax_volume_extended_hours=True,
        )
        mock_tc = make_mock_trading_client(is_open=False, equity=100_000.0, buying_power=100_000.0)
        # Tuesday 9:30 PM ET (02:30 UTC Wed in EST / Dec) => OVERNIGHT
        mock_tc.get_clock.return_value = SimpleNamespace(
            is_open=False,
            timestamp=datetime(2026, 12, 16, 2, 30, tzinfo=timezone.utc),
            next_open=datetime(2026, 12, 16, 14, 30, tzinfo=timezone.utc),
            next_close=datetime(2026, 12, 16, 21, 0, tzinfo=timezone.utc),
        )
        mock_tc.submit_order.return_value = SimpleNamespace(
            id="ord-overnight-001",
            symbol="NVDA",
            side="buy",
            qty="51",
            type="limit",
            order_class="simple",
            status="accepted",
            limit_price="193.39",
            stop_price=None,
            filled_avg_price=None,
            created_at="2026-12-16T02:30:00Z",
        )

        # Even with thin overnight IEX volume (0 on last bar), relax_volume_extended_hours allows entry
        bars = build_uptrend_pullback_bars()
        bars.iloc[-1, bars.columns.get_loc("volume")] = 0.0
        mock_dc = MagicMock()
        mock_dc.get_stock_bars.return_value = make_mock_barset({"NVDA": bars})

        audit = TradeAuditLogger(cfg, console=Console(file=io.StringIO(), width=140))
        bot = AutonomousTradingBot(
            cfg,
            broker=AlpacaPaperBroker(cfg, trading_client=mock_tc),
            data_feed=MarketDataFeed(cfg, data_client=mock_dc),
            audit_logger=audit,
        )
        summary = bot.run_cycle()

        assert summary.session == "OVERNIGHT"
        assert summary.entries_submitted == ["NVDA"]
        mock_tc.submit_order.assert_called_once()
        req = mock_tc.submit_order.call_args.kwargs["order_data"]
        assert isinstance(req, LimitOrderRequest)
        assert req.extended_hours is True
        assert req.time_in_force == TimeInForce.DAY
        assert req.side == OrderSide.BUY

        # SQLite still persists SL and TP so local monitoring protects the overnight fill
        tracked = bot.state.get_position("NVDA")
        assert tracked is not None
        assert tracked.stop_loss is not None and tracked.take_profit is not None

    def test_overnight_local_stop_loss_submits_extended_hours_limit_sell(
        self, tmp_path: Path
    ) -> None:
        from datetime import datetime, timezone
        from alpaca.trading.requests import LimitOrderRequest

        cfg = make_test_config(tmp_path, watchlist=("NVDA",), allow_extended_hours=True)
        store = StateStore(cfg.state_db_path)
        store.upsert_open_position(
            TrackedPosition(
                symbol="NVDA",
                qty=40,
                entry_price=193.0,
                entry_time="2026-12-16T01:30:00Z",
                stop_loss=186.0,
                take_profit=203.5,
                atr_at_entry=3.5,
                entry_order_id="ord-ov-1",
                status="OPEN",
            )
        )

        # Price dropped to $185.00 <= local SL $186.00 during OVERNIGHT session
        open_pos = SimpleNamespace(
            symbol="NVDA",
            qty="40",
            avg_entry_price="193.00",
            current_price="185.00",
            market_value="7400.00",
            unrealized_pl="-320.00",
            unrealized_plpc="-0.0414",
        )
        mock_tc = make_mock_trading_client(
            is_open=False,
            equity=99_680.0,
            buying_power=92_000.0,
            positions=[open_pos],
        )
        mock_tc.get_clock.return_value = SimpleNamespace(
            is_open=False,
            timestamp=datetime(2026, 12, 16, 2, 30, tzinfo=timezone.utc),
            next_open=datetime(2026, 12, 16, 14, 30, tzinfo=timezone.utc),
            next_close=datetime(2026, 12, 16, 21, 0, tzinfo=timezone.utc),
        )
        mock_tc.submit_order.return_value = SimpleNamespace(
            id="ord-ov-sl-sell",
            symbol="NVDA",
            side="sell",
            qty="40",
            type="limit",
            order_class="simple",
            status="accepted",
            limit_price="184.63",
            stop_price=None,
            filled_avg_price=None,
            created_at="2026-12-16T02:30:00Z",
        )

        mock_dc = MagicMock()
        mock_dc.get_stock_bars.return_value = make_mock_barset(
            {"NVDA": build_uptrend_pullback_bars()}
        )

        audit = TradeAuditLogger(cfg, console=Console(file=io.StringIO()))
        bot = AutonomousTradingBot(
            cfg,
            broker=AlpacaPaperBroker(cfg, trading_client=mock_tc),
            data_feed=MarketDataFeed(cfg, data_client=mock_dc),
            state_store=store,
            audit_logger=audit,
        )
        summary = bot.run_cycle()

        assert summary.exits_submitted == ["NVDA"]
        mock_tc.submit_order.assert_called_once()
        req = mock_tc.submit_order.call_args.kwargs["order_data"]
        assert isinstance(req, LimitOrderRequest)
        assert req.side == OrderSide.SELL
        assert req.extended_hours is True

    def test_weekend_blackout_sleeps_even_when_extended_hours_enabled(
        self, tmp_path: Path
    ) -> None:
        from datetime import datetime, timezone

        cfg = make_test_config(tmp_path, allow_extended_hours=True)
        mock_tc = make_mock_trading_client(is_open=False)
        mock_tc.get_clock.return_value = SimpleNamespace(
            is_open=False,
            timestamp=datetime(2026, 12, 19, 15, 0, tzinfo=timezone.utc),  # Saturday
            next_open=datetime(2026, 12, 21, 14, 30, tzinfo=timezone.utc),
            next_close=datetime(2026, 12, 21, 21, 0, tzinfo=timezone.utc),
        )
        mock_dc = MagicMock()
        audit = TradeAuditLogger(cfg, console=Console(file=io.StringIO()))

        bot = AutonomousTradingBot(
            cfg,
            broker=AlpacaPaperBroker(cfg, trading_client=mock_tc),
            data_feed=MarketDataFeed(cfg, data_client=mock_dc),
            audit_logger=audit,
        )
        summary = bot.run_cycle()

        assert summary.session == "WEEKEND_CLOSED"
        assert summary.skipped_market_closed is True
        mock_dc.get_stock_bars.assert_not_called()

    def test_live_snapshot_merges_into_1h_bars_and_uses_overnight_feed(
        self, tmp_path: Path
    ) -> None:
        from datetime import datetime, timedelta, timezone
        from alpaca.data.enums import DataFeed
        from data_feed import LiveQuoteSnapshot

        bars = build_uptrend_pullback_bars()
        last_ts = bars.index[-1].to_pydatetime()

        # 1. Same-hour live trade updates close/low in-place
        snap_same = LiveQuoteSnapshot(
            symbol="NVDA",
            price=189.50,
            bid=189.45,
            ask=189.55,
            timestamp=last_ts + timedelta(minutes=15),
            feed="overnight",
        )
        merged_same = MarketDataFeed.merge_live_snapshot_into_bars(bars, snap_same)
        assert len(merged_same) == len(bars)
        assert merged_same["close"].iloc[-1] == pytest.approx(189.50)
        assert merged_same["low"].iloc[-1] <= 189.50

        # 2. Next-hour live trade appends a fresh in-progress 1H bar
        snap_next = LiveQuoteSnapshot(
            symbol="NVDA",
            price=190.25,
            bid=190.20,
            ask=190.30,
            timestamp=last_ts + timedelta(hours=2),
            feed="overnight",
        )
        merged_next = MarketDataFeed.merge_live_snapshot_into_bars(bars, snap_next)
        assert len(merged_next) == len(bars) + 1
        assert merged_next["close"].iloc[-1] == pytest.approx(190.25)

        # 3. Verify fetch_live_snapshots requests DataFeed.OVERNIGHT and drops stale >4h quotes
        cfg = make_test_config(tmp_path, watchlist=("NVDA", "SOXS"))
        ref_now = datetime(2026, 12, 16, 2, 15, tzinfo=timezone.utc)
        mock_dc = MagicMock()
        mock_dc.get_stock_snapshot.return_value = {
            "NVDA": SimpleNamespace(
                latest_trade=SimpleNamespace(
                    price=118.25, timestamp=datetime(2026, 12, 16, 2, 10, tzinfo=timezone.utc)
                ),
                latest_quote=SimpleNamespace(
                    bid_price=118.20, ask_price=118.30, timestamp=datetime(2026, 12, 16, 2, 10, tzinfo=timezone.utc)
                ),
            ),
            "SOXS": SimpleNamespace(
                latest_trade=SimpleNamespace(
                    price=44.78, timestamp=datetime(2026, 12, 4, 8, 59, tzinfo=timezone.utc)
                ),
                latest_quote=SimpleNamespace(
                    bid_price=43.54, ask_price=44.80, timestamp=datetime(2026, 12, 4, 8, 59, tzinfo=timezone.utc)
                ),
            ),
        }
        feed = MarketDataFeed(cfg, data_client=mock_dc)
        snaps = feed.fetch_live_snapshots(
            ["NVDA", "SOXS"], use_overnight_feed=True, reference_time=ref_now
        )
        assert "NVDA" in snaps
        assert "SOXS" not in snaps  # 12-day-old stale overnight quote dropped cleanly!
        assert snaps["NVDA"].price == pytest.approx(118.25)
        assert snaps["NVDA"].ask == pytest.approx(118.30)
        req_arg = mock_dc.get_stock_snapshot.call_args.args[0]
        assert req_arg.feed == DataFeed.OVERNIGHT

    def test_stale_overnight_snapshot_is_ignored(self) -> None:
        from datetime import timedelta
        from data_feed import LiveQuoteSnapshot

        bars = build_uptrend_pullback_bars()
        last_ts = bars.index[-1].to_pydatetime()
        orig_close = float(bars["close"].iloc[-1])

        # 12-day-old stale print (e.g., stale SOXL/SOXS overnight quote) must be ignored
        stale_snap = LiveQuoteSnapshot(
            symbol="SOXL",
            price=orig_close * 1.35,
            timestamp=last_ts - timedelta(days=12),
            feed="overnight",
        )
        merged = MarketDataFeed.merge_live_snapshot_into_bars(bars, stale_snap, freq="5min")
        assert len(merged) == len(bars)
        assert merged["close"].iloc[-1] == pytest.approx(orig_close)

    def test_inverse_etf_conflict_guard_blocks_opposite_exposure(self, tmp_path: Path) -> None:
        from risk_manager import RiskManager

        cfg = make_test_config(tmp_path)
        store = StateStore(cfg.state_db_path)
        rm = RiskManager(cfg, store)
        daily = store.init_or_get_daily_state("2026-12-15", 100_000.0)

        # Holding NVDA blocks NVD (inverse NVDA)
        res_nvd = rm.validate_new_entry(
            symbol="NVD",
            entry_price=7.05,
            atr=0.10,
            equity=100_000.0,
            buying_power=100_000.0,
            open_position_symbols={"NVDA"},
            pending_order_symbols=set(),
            daily_state=daily,
        )
        assert res_nvd.approved is False
        assert "conflict" in res_nvd.reason.lower()

        # Holding NVDA does NOT block SQQQ (Nasdaq inverse)
        res_sqqq = rm.validate_new_entry(
            symbol="SQQQ",
            entry_price=50.25,
            atr=0.35,
            equity=100_000.0,
            buying_power=100_000.0,
            open_position_symbols={"NVDA"},
            pending_order_symbols=set(),
            daily_state=daily,
        )
        assert res_sqqq.approved is True

    def test_active_dual_strategy_momentum_and_pullback_signals(self) -> None:
        import numpy as np
        from strategy import ActiveIntradayDualStrategy, SignalAction
        from tests.conftest import build_ohlcv_df

        strat = ActiveIntradayDualStrategy()

        # Steady uptrend + brief consolidation (brings RSI into healthy ~58) + fresh up-bar
        base = np.linspace(40.0, 50.0, 134)
        consolidation = np.array([49.8, 49.4, 49.6, 49.3, 49.5, 49.95])
        closes = np.concatenate([base, consolidation])
        df_mom = build_ohlcv_df(closes, spread=0.25)

        dec = strat.evaluate("SQQQ", df_mom, has_open_position=False, relax_volume_filter=True)
        assert dec.action == SignalAction.BUY
        assert "[MOMENTUM]" in dec.reason

        # Surging overbought rally (RSI >= 78) while holding triggers profit-take EXIT
        surge = np.concatenate([base, np.array([50.5, 51.2, 52.0, 53.0, 54.2, 55.5])])
        dec_exit = strat.evaluate("SQQQ", build_ohlcv_df(surge, spread=0.25), has_open_position=True)
        assert dec_exit.action == SignalAction.EXIT
        assert "Overbought" in dec_exit.reason

    def test_github_pages_publisher_exports_sanitized_json_without_secrets(
        self, tmp_path: Path
    ) -> None:
        import json
        from broker import AccountSnapshot, BrokerPosition
        from publisher import GitHubPagesPublisher

        cfg = make_test_config(
            tmp_path,
            alpaca_api_key="PK_SUPER_SECRET_KEY_123",
            alpaca_secret_key="SK_ULTRA_SECRET_TOKEN_999",
        )
        store = StateStore(cfg.state_db_path)
        daily = store.init_or_get_daily_state("2026-12-15", 100_000.0)
        pub = GitHubPagesPublisher(cfg, docs_dir=cfg.github_pages_docs_dir, auto_push=False)

        acct = AccountSnapshot(
            equity=101_250.0, cash=81_000.0, buying_power=170_000.0, last_equity=100_000.0, status="ACTIVE"
        )
        pos = {
            "AMD": BrokerPosition("AMD", 23.0, 425.0, 429.5, 9878.5, 103.5, 0.0106),
        }
        payload = pub.publish(
            account=acct,
            daily_state=daily,
            session_label="OVERNIGHT",
            strategy_name="ActiveIntradayDual_5M",
            positions=pos,
            tracked_positions={},
            open_orders=[],
            live_prices={"AMD": 429.5},
        )

        raw_text = (cfg.github_pages_docs_dir / "status.json").read_text(encoding="utf-8")
        assert "PK_SUPER_SECRET_KEY_123" not in raw_text
        assert "SK_ULTRA_SECRET_TOKEN_999" not in raw_text
        parsed = json.loads(raw_text)
        assert parsed["account"]["equity"] == pytest.approx(101_250.0)
        assert parsed["open_positions"][0]["symbol"] == "AMD"
        assert parsed["open_positions"][0]["current_price"] == pytest.approx(429.5)
        assert payload["session"] == "OVERNIGHT"


class TestPnlBreakdownAndAuditExport:
    """Verify Day/Month/Year/Symbol P&L rollups, profit-after-tx tracking, CSV migration, and audit log export."""

    def test_multi_year_month_day_pnl_breakdown_and_profit_curve(self, tmp_path: Path) -> None:
        from broker import AccountSnapshot, BrokerPosition
        from publisher import GitHubPagesPublisher

        cfg = make_test_config(
            tmp_path,
            alpaca_api_key="PK_SECRET_TEST_XYZ",
            alpaca_secret_key="SK_SECRET_TEST_XYZ",
        )
        store = StateStore(cfg.state_db_path)
        daily = store.init_or_get_daily_state("2026-12-16", 100_000.0)

        # Write realistic multi-year / multi-month / multi-day closed trades
        with cfg.trades_csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    "Time (UTC)", "Symbol", "Action", "Qty", "Entry Price", "Current Price",
                    "Exit Price", "Stop Loss", "Take Profit", "Profit/Loss ($)", "Profit/Loss (%)",
                    "Cumulative P&L ($)", "Status", "Order ID", "Reason",
                ]
            )
            writer.writerow(
                ["2025-11-10 15:00:00", "NVDA", "SELL", "10", "120.00", "130.00", "130.00", "", "", "+100.00", "+8.33%", "+100.00", "CLOSED", "ord-1", "TP hit"]
            )
            writer.writerow(
                ["2026-11-20 15:00:00", "AAPL", "SELL", "10", "200.00", "195.00", "195.00", "", "", "-50.00", "-2.50%", "+50.00", "CLOSED", "ord-2", "SL hit"]
            )
            writer.writerow(
                ["2026-12-15 16:00:00", "AMD", "SELL", "20", "100.00", "110.00", "110.00", "", "", "+200.00", "+10.00%", "+250.00", "CLOSED", "ord-3", "Mean reversion"]
            )
            writer.writerow(
                ["2026-12-16 05:30:00", "TSLA", "SELL", "5", "300.00", "316.00", "316.00", "", "", "+80.00", "+5.33%", "+330.00", "CLOSED", "ord-4", "TP hit"]
            )

        cfg.audit_log_path.write_text(
            "2026-12-16T05:30:00Z | INFO     | FILL_CONFIRMED | order_id=ord-4 | symbol=TSLA | side=sell | "
            "entry_price=300.00 | exit_price=316.00 | realized_pnl=+80.00 | profit_after_tx=+330.00 | "
            "reason=TP hit PK_SECRET_TEST_XYZ\n",
            encoding="utf-8",
        )

        pub = GitHubPagesPublisher(cfg, docs_dir=cfg.github_pages_docs_dir, auto_push=False)
        acct = AccountSnapshot(100_530.0, 90_000.0, 180_000.0, 100_000.0, "ACTIVE")
        open_pos = {"AMD": BrokerPosition("AMD", 10.0, 110.0, 130.0, 1300.0, 200.0, 0.1818)}
        payload = pub.publish(
            account=acct,
            daily_state=daily,
            session_label="OVERNIGHT",
            strategy_name="ActiveIntradayDual_5M",
            positions=open_pos,
            tracked_positions={},
            open_orders=[],
            live_prices={"AMD": 130.0},
            state_store=store,
        )

        bd = payload["pnl_breakdown"]
        s = bd["summary"]
        assert s["today_realized_pnl"] == pytest.approx(80.0)
        assert s["today_unrealized_pnl"] == pytest.approx(200.0)
        assert s["today_total_pnl"] == pytest.approx(280.0)
        assert s["mtd_realized_pnl"] == pytest.approx(280.0)
        assert s["mtd_total_pnl"] == pytest.approx(480.0)
        assert s["ytd_realized_pnl"] == pytest.approx(230.0)
        assert s["all_time_realized_pnl"] == pytest.approx(330.0)
        assert s["wins"] == 3 and s["losses"] == 1
        assert s["win_rate_pct"] == pytest.approx(75.0)
        assert s["profit_factor"] == pytest.approx(7.6)

        assert [r["period"] for r in bd["yearly"]] == ["2025", "2026"]
        assert bd["yearly"][0]["realized_pnl"] == pytest.approx(100.0)
        assert bd["yearly"][1]["realized_pnl"] == pytest.approx(230.0)
        assert bd["yearly"][1]["cumulative_realized_pnl"] == pytest.approx(330.0)
        assert [r["period"] for r in bd["monthly"]] == ["2025-11", "2026-11", "2026-12"]

        curve = bd["profit_curve"]
        assert len(curve) == 5
        assert [pt["cumulative_pnl"] for pt in curve] == [0.0, 100.0, 50.0, 250.0, 330.0]

        amd_sym = next(r for r in bd["by_symbol"] if r["symbol"] == "AMD")
        assert amd_sym["realized_pnl"] == pytest.approx(200.0)
        assert amd_sym["unrealized_pnl"] == pytest.approx(200.0)
        assert amd_sym["net_pnl"] == pytest.approx(400.0)

        assert len(payload["audit_events"]) == 1
        ev = payload["audit_events"][0]
        assert ev["category"] == "FILL"
        assert ev["symbol"] == "TSLA"
        assert "PK_SECRET_TEST_XYZ" not in ev["summary"]
        assert "[REDACTED]" in ev["summary"]

    def test_csv_schema_migration_and_period_pnl_in_state_store(self, tmp_path: Path) -> None:
        from broker import BrokerPosition
        from logger import TRADES_CSV_HEADERS

        cfg = make_test_config(tmp_path)
        with cfg.trades_csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(TRADES_CSV_HEADERS[:15])
            w.writerow(
                ["2026-12-16 05:29:37", "AMD", "BUY", "23", "425.00", "425.00", "", "420.00", "435.00", "+0.00", "+0.00%", "+0.00", "OPEN", "ord-amd", "Entry"]
            )

        audit = TradeAuditLogger(cfg, console=Console(file=io.StringIO()))
        audit.refresh_csv_prices(
            positions={"AMD": BrokerPosition("AMD", 46.0, 426.0, 430.0, 19780.0, 184.0, 0.0094)},
            live_prices={"AMD": 430.0},
        )

        with cfg.trades_csv_path.open("r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            assert reader.fieldnames == TRADES_CSV_HEADERS
            rows = list(reader)
        assert len(rows) == 1
        assert rows[0]["Qty"] == "46"
        assert rows[0]["Notional ($)"] == "19596.00"
        assert rows[0]["Price Move ($)"] == "+4.00"
        assert rows[0]["Profit/Loss ($)"] == "+184.00"

        store = StateStore(cfg.state_db_path)
        for d, sym, entry, exit_p in [
            ("2025-12-20", "NVDA", 100.0, 110.0),
            ("2026-11-15", "MSFT", 200.0, 215.0),
            ("2026-12-16", "TSLA", 300.0, 310.0),
        ]:
            store.upsert_open_position(
                TrackedPosition(sym, 10.0, entry, f"{d}T14:00:00Z", None, None, None, None, "OPEN")
            )
            store.close_position(sym, exit_p, "TP", trading_date=d, exit_time=f"{d}T15:00:00Z")

        summary = store.get_pnl_summary_by_period("2026-12-16")
        assert summary["day"] == pytest.approx(100.0)
        assert summary["month"] == pytest.approx(100.0)
        assert summary["year"] == pytest.approx(250.0)
        assert summary["all_time"] == pytest.approx(350.0)


class TestOvernightPricingAndRepricingRegressions:
    def test_overnight_broker_position_price_overrides_stale_bar_close(
        self, tmp_path: Path
    ) -> None:
        import json
        from datetime import datetime, timezone
        from broker import AccountSnapshot, BrokerPosition, MarketClock
        from publisher import GitHubPagesPublisher

        cfg = make_test_config(
            tmp_path,
            watchlist=("SOXS",),
            allow_extended_hours=True,
            github_pages_enabled=True,
            github_pages_auto_push=False,
        )
        # Historical bar has stale regular close $53.90, while live broker position mark is $50.29
        bars = build_uptrend_pullback_bars()
        bars.loc[bars.index[-1], "close"] = 53.90

        mock_broker = MagicMock()
        mock_broker.get_clock.return_value = MarketClock(
            is_open=False,
            timestamp=datetime(2026, 12, 16, 8, 45, tzinfo=timezone.utc),  # 03:45 AM ET (OVERNIGHT)
            next_open=datetime(2026, 12, 16, 14, 30, tzinfo=timezone.utc),
            next_close=datetime(2026, 12, 16, 21, 0, tzinfo=timezone.utc),
        )
        mock_broker.get_account.return_value = AccountSnapshot(
            equity=100_900.0, cash=90_000.0, buying_power=90_000.0, last_equity=100_000.0, status="ACTIVE"
        )
        mock_broker.get_open_positions.return_value = {
            "SOXS": BrokerPosition(
                symbol="SOXS",
                qty=185.0,
                avg_entry_price=44.83,
                current_price=50.29,
                market_value=9303.65,
                unrealized_pl=1010.10,
                unrealized_plpc=0.1218,
            )
        }
        mock_broker.get_open_orders.return_value = []

        mock_feed = MagicMock()
        mock_feed.pandas_freq = "5min"
        mock_feed.fetch_hourly_bars.return_value = {"SOXS": bars}
        mock_feed.fetch_live_snapshots.return_value = {}  # No overnight quote available

        docs_dir = tmp_path / "docs"
        publisher = GitHubPagesPublisher(cfg, docs_dir=docs_dir, auto_push=False)
        audit = TradeAuditLogger(cfg, console=Console(file=io.StringIO()))
        bot = AutonomousTradingBot(
            config=cfg,
            broker=mock_broker,
            data_feed=mock_feed,
            audit_logger=audit,
            publisher=publisher,
        )

        bot.run_cycle()

        status_payload = json.loads((docs_dir / "status.json").read_text(encoding="utf-8"))
        soxs_pos = status_payload["open_positions"][0]
        assert soxs_pos["symbol"] == "SOXS"
        assert soxs_pos["current_price"] == pytest.approx(50.29)
        assert soxs_pos["unrealized_pnl"] == pytest.approx(1010.10)

    def test_stale_extended_hours_sell_limit_is_repriced_after_5_minutes(
        self, tmp_path: Path
    ) -> None:
        from datetime import datetime, timezone
        from broker import AccountSnapshot, BrokerOrder, BrokerPosition, MarketClock

        cfg = make_test_config(
            tmp_path,
            watchlist=("SOXS",),
            allow_extended_hours=True,
            github_pages_enabled=False,
        )
        bars = build_uptrend_pullback_bars()

        stale_sell = BrokerOrder(
            order_id="stale-soxs-1",
            symbol="SOXS",
            side="sell",
            qty=185.0,
            order_type="limit",
            order_class="simple",
            status="new",
            limit_price=51.53,
            stop_price=None,
            filled_avg_price=None,
            created_at="2026-12-16T03:31:46+00:00",  # >5 hours old
        )
        repriced_sell = BrokerOrder(
            order_id="repriced-soxs-2",
            symbol="SOXS",
            side="sell",
            qty=185.0,
            order_type="limit",
            order_class="simple",
            status="new",
            limit_price=50.45,
            stop_price=None,
            filled_avg_price=None,
            created_at="2026-12-16T08:40:20+00:00",
        )

        mock_broker = MagicMock()
        mock_broker.get_clock.return_value = MarketClock(
            is_open=False,
            timestamp=datetime(2026, 12, 16, 8, 40, tzinfo=timezone.utc),
            next_open=datetime(2026, 12, 16, 14, 30, tzinfo=timezone.utc),
            next_close=datetime(2026, 12, 16, 21, 0, tzinfo=timezone.utc),
        )
        mock_broker.get_account.return_value = AccountSnapshot(
            equity=100_900.0, cash=90_000.0, buying_power=90_000.0, last_equity=100_000.0, status="ACTIVE"
        )
        mock_broker.get_open_positions.return_value = {
            "SOXS": BrokerPosition("SOXS", 185.0, 44.83, 50.55, 9351.75, 1058.20, 0.1276)
        }
        mock_broker.get_open_orders.return_value = [stale_sell]
        mock_broker.submit_extended_hours_limit_sell.return_value = repriced_sell

        mock_feed = MagicMock()
        mock_feed.pandas_freq = "5min"
        mock_feed.fetch_hourly_bars.return_value = {"SOXS": bars}
        mock_feed.fetch_live_snapshots.return_value = {}

        audit = TradeAuditLogger(cfg, console=Console(file=io.StringIO()))
        bot = AutonomousTradingBot(
            config=cfg,
            broker=mock_broker,
            data_feed=mock_feed,
            audit_logger=audit,
            publisher=None,
        )

        summary = bot.run_cycle()
        assert "SOXS" in summary.exits_submitted
        mock_broker.submit_extended_hours_limit_sell.assert_called_once()
        call_kwargs = mock_broker.submit_extended_hours_limit_sell.call_args.kwargs
        assert call_kwargs["symbol"] == "SOXS"
        assert call_kwargs["reference_price"] == pytest.approx(50.55)






