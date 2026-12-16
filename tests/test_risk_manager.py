"""Unit tests for RiskManager: position sizing caps, concurrency limits, and 3% daily circuit breaker."""

from __future__ import annotations

from pathlib import Path

import pytest

from risk_manager import RiskManager
from state_store import StateStore
from tests.conftest import make_test_config


class TestPositionSizing:
    """Verify position sizing strictly respects both the 1% risk limit and 10% allocation cap."""

    def test_sizing_constrained_by_1pct_risk_wide_atr(self, tmp_path: Path) -> None:
        config = make_test_config(tmp_path)
        store = StateStore(config.state_db_path)
        rm = RiskManager(config, store)

        # Equity $100,000 -> 1% max risk = $1,000; 10% max position = $10,000
        # Entry $100, ATR $10 -> 2x ATR stop distance = $20 -> SL = $80, TP = $130 (1.5:1 R:R)
        # By risk: floor(1000 / 20) = 50 shares ($5,000 position, 5% alloc, 1.0% risk)
        # By alloc: floor(10000 / 100) = 100 shares -> Risk cap (50) wins!
        res = rm.calculate_position_size(
            symbol="NVDA",
            entry_price=100.0,
            atr=10.0,
            equity=100_000.0,
            buying_power=100_000.0,
        )

        assert res.approved is True
        assert res.trade_plan is not None
        plan = res.trade_plan
        assert plan.qty == 50
        assert plan.stop_loss == pytest.approx(80.0)
        assert plan.take_profit == pytest.approx(130.0)
        assert plan.reward_risk_ratio == pytest.approx(1.5)
        assert plan.risk_dollars <= 100_000.0 * 0.01 + 1e-9
        assert plan.position_value <= 100_000.0 * 0.10 + 1e-9

    def test_sizing_constrained_by_10pct_allocation_tight_atr(self, tmp_path: Path) -> None:
        config = make_test_config(tmp_path)
        store = StateStore(config.state_db_path)
        rm = RiskManager(config, store)

        # Equity $100,000 -> 1% max risk = $1,000; 10% max position = $10,000
        # Entry $200, ATR $1.00 -> 2x ATR stop = $2.00
        # By risk: floor(1000 / 2) = 500 shares ($100,000 -> way over 10% cap!)
        # By alloc: floor(10000 / 200) = 50 shares ($10,000 -> 10% cap wins!)
        res = rm.calculate_position_size(
            symbol="AAPL",
            entry_price=200.0,
            atr=1.0,
            equity=100_000.0,
            buying_power=100_000.0,
        )

        assert res.approved is True
        assert res.trade_plan is not None
        plan = res.trade_plan
        assert plan.qty == 50
        assert plan.position_value == pytest.approx(10_000.0)
        assert plan.risk_dollars == pytest.approx(100.0)  # 0.1% risk
        assert plan.stop_loss == pytest.approx(198.0)
        assert plan.take_profit == pytest.approx(203.0)
        assert plan.allocation_pct <= 0.10 + 1e-9
        assert plan.risk_pct <= 0.01 + 1e-9

    @pytest.mark.parametrize(
        ("equity", "entry_price", "atr", "buying_power"),
        [
            (25_000.0, 145.37, 3.12, 25_000.0),
            (50_000.0, 480.25, 6.75, 50_000.0),
            (100_000.0, 18.42, 0.41, 100_000.0),
            (100_000.0, 512.89, 14.33, 15_000.0),
            (250_000.0, 892.10, 22.50, 250_000.0),
            (10_000.0, 99.99, 0.25, 4_000.0),
        ],
    )
    def test_sizing_never_exceeds_1pct_risk_or_10pct_allocation_caps(
        self,
        tmp_path: Path,
        equity: float,
        entry_price: float,
        atr: float,
        buying_power: float,
    ) -> None:
        config = make_test_config(tmp_path)
        store = StateStore(config.state_db_path)
        rm = RiskManager(config, store)

        res = rm.calculate_position_size(
            symbol="META",
            entry_price=entry_price,
            atr=atr,
            equity=equity,
            buying_power=buying_power,
        )

        assert res.approved is True
        assert res.trade_plan is not None
        plan = res.trade_plan
        actual_risk = plan.qty * (entry_price - plan.stop_loss)
        actual_alloc = plan.qty * entry_price

        assert actual_risk <= equity * 0.01 + 1e-6
        assert actual_alloc <= equity * 0.10 + 1e-6
        assert actual_alloc <= buying_power + 1e-6
        assert plan.stop_loss < entry_price < plan.take_profit


class TestGuardrailsAndCircuitBreaker:
    """Verify duplicate protection, max-5 concurrent cap, and persistent 3% daily loss breaker."""

    def test_duplicate_position_and_pending_order_blocked(self, tmp_path: Path) -> None:
        config = make_test_config(tmp_path)
        store = StateStore(config.state_db_path)
        rm = RiskManager(config, store)
        daily = store.init_or_get_daily_state("2026-06-15", 100_000.0)

        res_open = rm.validate_new_entry(
            symbol="NVDA",
            entry_price=120.0,
            atr=3.0,
            equity=100_000.0,
            buying_power=100_000.0,
            open_position_symbols={"NVDA"},
            pending_order_symbols=set(),
            daily_state=daily,
        )
        assert res_open.approved is False
        assert "Duplicate" in res_open.reason

        res_pending = rm.validate_new_entry(
            symbol="AAPL",
            entry_price=200.0,
            atr=3.0,
            equity=100_000.0,
            buying_power=100_000.0,
            open_position_symbols=set(),
            pending_order_symbols={"AAPL"},
            daily_state=daily,
        )
        assert res_pending.approved is False
        assert "Duplicate" in res_pending.reason

    def test_max_5_concurrent_positions_enforced(self, tmp_path: Path) -> None:
        config = make_test_config(tmp_path)
        store = StateStore(config.state_db_path)
        rm = RiskManager(config, store)
        daily = store.init_or_get_daily_state("2026-06-15", 100_000.0)

        # 4 active -> 5th is allowed
        res_ok = rm.validate_new_entry(
            symbol="META",
            entry_price=500.0,
            atr=8.0,
            equity=100_000.0,
            buying_power=100_000.0,
            open_position_symbols={"NVDA", "AAPL", "MSFT"},
            pending_order_symbols={"AMD"},
            daily_state=daily,
        )
        assert res_ok.approved is True

        # 5 active -> 6th is blocked
        res_blocked = rm.validate_new_entry(
            symbol="TSLA",
            entry_price=250.0,
            atr=6.0,
            equity=100_000.0,
            buying_power=100_000.0,
            open_position_symbols={"NVDA", "AAPL", "MSFT", "META"},
            pending_order_symbols={"AMD"},
            daily_state=daily,
        )
        assert res_blocked.approved is False
        assert "Max concurrent positions" in res_blocked.reason

    def test_daily_3pct_loss_circuit_breaker_blocks_entries_and_persists_across_restarts(
        self, tmp_path: Path
    ) -> None:
        config = make_test_config(tmp_path)
        store = StateStore(config.state_db_path)
        rm = RiskManager(config, store)

        # Initialize start of day at $100,000
        tripped, daily = rm.evaluate_daily_circuit_breaker(
            trading_date="2026-06-15",
            current_equity=100_000.0,
            unrealized_pnl=0.0,
            realized_pnl=0.0,
        )
        assert tripped is False

        # -2.9% loss (-$1,900 realized + -$1,000 unrealized = -$2,900) -> still allowed
        tripped, daily = rm.evaluate_daily_circuit_breaker(
            trading_date="2026-06-15",
            current_equity=97_100.0,
            unrealized_pnl=-1_000.0,
            realized_pnl=-1_900.0,
        )
        assert tripped is False

        # -3.1% loss (-$1,900 realized + -$1,200 unrealized = -$3,100) -> trips breaker!
        tripped, daily = rm.evaluate_daily_circuit_breaker(
            trading_date="2026-06-15",
            current_equity=96_900.0,
            unrealized_pnl=-1_200.0,
            realized_pnl=-1_900.0,
        )
        assert tripped is True
        assert daily.circuit_breaker_triggered is True
        assert "circuit breaker" in (daily.halted_reason or "").lower()

        # New entry must be rejected
        res = rm.validate_new_entry(
            symbol="NVDA",
            entry_price=120.0,
            atr=3.0,
            equity=96_900.0,
            buying_power=96_900.0,
            open_position_symbols=set(),
            pending_order_symbols=set(),
            daily_state=daily,
        )
        assert res.approved is False
        assert "circuit breaker" in res.reason.lower()

        # Simulate bot process restart with brand-new StateStore & RiskManager on same SQLite DB
        restarted_store = StateStore(config.state_db_path)
        restarted_rm = RiskManager(config, restarted_store)

        # Even if unrealized P&L later bounces slightly, breaker stays locked for the trading day
        still_tripped, restarted_daily = restarted_rm.evaluate_daily_circuit_breaker(
            trading_date="2026-06-15",
            current_equity=98_500.0,
            unrealized_pnl=0.0,
            realized_pnl=-1_500.0,
        )
        assert still_tripped is True
        assert restarted_daily.starting_equity == pytest.approx(100_000.0)
        assert restarted_daily.circuit_breaker_triggered is True

        res_after_restart = restarted_rm.validate_new_entry(
            symbol="AAPL",
            entry_price=200.0,
            atr=3.0,
            equity=98_500.0,
            buying_power=98_500.0,
            open_position_symbols=set(),
            pending_order_symbols=set(),
            daily_state=restarted_daily,
        )
        assert res_after_restart.approved is False
