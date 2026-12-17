"""Autonomous risk guardrails, position sizing, and daily drawdown circuit breaker."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Collection

from config import BotConfig
from state_store import DailyState, StateStore

CONFLICTING_EXPOSURE_MAP: dict[str, set[str]] = {
    "QQQ": {"SQQQ", "PSQ"},
    "TQQQ": {"SQQQ", "PSQ"},
    "SQQQ": {"QQQ", "TQQQ"},
    "PSQ": {"QQQ", "TQQQ"},
    "SPY": {"SH", "SPXS", "SPXU"},
    "SH": {"SPY"},
    "SPXS": {"SPY"},
    "SPXU": {"SPY"},
    "NVDA": {"NVD", "NVDS"},
    "NVD": {"NVDA"},
    "NVDS": {"NVDA"},
    "TSLA": {"TSLQ", "TSLZ"},
    "TSLQ": {"TSLA"},
    "TSLZ": {"TSLA"},
    "SOXL": {"SOXS"},
    "SOXS": {"SOXL"},
}


@dataclass(frozen=True)
class TradePlan:
    """Risk-approved bracket order sizing and target parameters."""

    symbol: str
    qty: int
    entry_price: float
    stop_loss: float
    take_profit: float
    atr: float
    risk_dollars: float
    position_value: float
    risk_pct: float
    allocation_pct: float
    reward_risk_ratio: float


@dataclass(frozen=True)
class RiskAssessment:
    """Result of evaluating a candidate entry against all risk guardrails."""

    approved: bool
    reason: str
    trade_plan: TradePlan | None = None


class RiskManager:
    """Enforces 1% risk sizing, 10% allocation cap, max-5 concurrency, and 3% daily breaker."""

    def __init__(self, config: BotConfig, state_store: StateStore) -> None:
        self.config = config
        self.state_store = state_store

    def evaluate_daily_circuit_breaker(
        self,
        trading_date: str,
        current_equity: float,
        unrealized_pnl: float,
        realized_pnl: float | None = None,
    ) -> tuple[bool, DailyState]:
        """Update daily drawdown metrics and trigger halt if loss exceeds 3% of starting equity."""
        daily_state = self.state_store.init_or_get_daily_state(
            trading_date=trading_date,
            starting_equity=current_equity,
        )

        effective_realized = (
            realized_pnl
            if realized_pnl is not None
            else self.state_store.get_realized_pnl_for_date(trading_date)
        )

        # Conservative P&L check: worst of (realized + unrealized) and (current_equity - starting_equity)
        tracked_pnl = effective_realized + unrealized_pnl
        equity_delta = current_equity - daily_state.starting_equity
        effective_pnl = min(tracked_pnl, equity_delta)

        capital_base = (
            min(daily_state.starting_equity, self.config.max_trading_capital)
            if self.config.max_trading_capital > 0
            else daily_state.starting_equity
        )
        loss_limit_dollars = capital_base * self.config.daily_max_loss_pct
        breached = (
            capital_base > 0
            and effective_pnl <= -loss_limit_dollars
        )

        if self.config.disable_daily_circuit_breaker:
            tripped = False
            halted_reason = ""
        else:
            tripped = daily_state.circuit_breaker_triggered or breached
            halted_reason = daily_state.halted_reason

            if breached and not daily_state.circuit_breaker_triggered:
                loss_pct = abs(effective_pnl) / capital_base * 100.0
                halted_reason = (
                    f"Daily loss circuit breaker triggered: loss ${abs(effective_pnl):,.2f} "
                    f"({loss_pct:.2f}%) >= {self.config.daily_max_loss_pct * 100:.2f}% "
                    f"of capital base ${capital_base:,.2f}"
                )

        updated_state = self.state_store.update_daily_metrics(
            trading_date=trading_date,
            current_equity=current_equity,
            realized_pnl=effective_realized,
            unrealized_pnl=unrealized_pnl,
            circuit_breaker_triggered=tripped,
            halted_reason=halted_reason,
        )
        return updated_state.circuit_breaker_triggered, updated_state

    def calculate_position_size(
        self,
        symbol: str,
        entry_price: float,
        atr: float,
        equity: float,
        buying_power: float,
        size_multiplier: float = 1.0,
    ) -> RiskAssessment:
        """Compute share quantity respecting 1% risk (2x ATR stop), position cap, and capital cap."""
        sym = symbol.upper()
        if equity <= 0:
            return RiskAssessment(False, f"Non-positive account equity ({equity:.2f})")
        if entry_price <= 0:
            return RiskAssessment(False, f"Non-positive entry price ({entry_price:.2f})")
        if self.config.min_entry_price > 0 and entry_price < self.config.min_entry_price:
            return RiskAssessment(
                False,
                f"Penny-stock filter: {sym} price ${entry_price:.2f} < min ${self.config.min_entry_price:.2f}",
            )
        if atr <= 0:
            return RiskAssessment(False, f"Non-positive ATR ({atr:.4f})")
        if buying_power <= 0:
            return RiskAssessment(False, f"Non-positive buying power ({buying_power:.2f})")
        if size_multiplier <= 0:
            return RiskAssessment(False, f"Non-positive AI size multiplier ({size_multiplier:.2f})")

        raw_stop_distance = self.config.atr_stop_multiplier * atr
        raw_tp_distance = self.config.atr_tp_multiplier * atr

        stop_loss = round(entry_price - raw_stop_distance, 2)
        take_profit = round(entry_price + raw_tp_distance, 2)

        # Ensure Alpaca bracket minimum tick spacing ($0.01 away from entry)
        if stop_loss >= round(entry_price - 0.01, 2):
            stop_loss = round(entry_price - 0.01, 2)
        if take_profit <= round(entry_price + 0.01, 2):
            take_profit = round(entry_price + 0.01, 2)

        if stop_loss <= 0:
            return RiskAssessment(
                False,
                f"Computed stop-loss ({stop_loss:.2f}) is non-positive for {sym}",
            )

        # Use actual rounded stop distance so realized stop risk never exceeds target risk
        effective_stop_distance = entry_price - stop_loss
        if effective_stop_distance <= 0:
            return RiskAssessment(False, f"Invalid stop distance for {sym}")

        effective_equity = (
            min(equity, self.config.max_trading_capital)
            if self.config.max_trading_capital > 0
            else equity
        )
        eff_mult = max(0.25, min(2.0, float(size_multiplier)))
        max_risk_dollars = effective_equity * self.config.risk_per_trade_pct * eff_mult
        max_position_dollars = effective_equity * self.config.max_position_pct

        qty_by_risk = math.floor(max_risk_dollars / effective_stop_distance)
        qty_by_allocation = math.floor(max_position_dollars / entry_price)
        qty_by_buying_power = math.floor(buying_power / entry_price)

        qty = min(qty_by_risk, qty_by_allocation, qty_by_buying_power)
        if qty < 1:
            return RiskAssessment(
                False,
                (
                    f"Position sizing yielded 0 shares for {sym} "
                    f"(by_risk={qty_by_risk}, by_alloc_10pct={qty_by_allocation}, "
                    f"by_bp={qty_by_buying_power}, entry=${entry_price:.2f}, stop_dist=${effective_stop_distance:.2f})"
                ),
            )

        position_value = round(qty * entry_price, 2)
        risk_dollars = round(qty * effective_stop_distance, 2)
        risk_pct = risk_dollars / equity
        allocation_pct = position_value / equity
        reward_risk_ratio = round((take_profit - entry_price) / effective_stop_distance, 2)

        plan = TradePlan(
            symbol=sym,
            qty=qty,
            entry_price=round(entry_price, 2),
            stop_loss=stop_loss,
            take_profit=take_profit,
            atr=round(atr, 4),
            risk_dollars=risk_dollars,
            position_value=position_value,
            risk_pct=risk_pct,
            allocation_pct=allocation_pct,
            reward_risk_ratio=reward_risk_ratio,
        )
        mult_note = f", AI={eff_mult:.2f}x" if abs(eff_mult - 1.0) >= 0.01 else ""
        return RiskAssessment(
            approved=True,
            reason=(
                f"Approved {qty} sh @ ${plan.entry_price:.2f} | "
                f"SL=${plan.stop_loss:.2f}, TP=${plan.take_profit:.2f} | "
                f"Risk=${plan.risk_dollars:.2f} ({plan.risk_pct * 100:.2f}%{mult_note}), "
                f"Alloc=${plan.position_value:,.2f} ({plan.allocation_pct * 100:.2f}%)"
            ),
            trade_plan=plan,
        )

    def validate_new_entry(
        self,
        symbol: str,
        entry_price: float,
        atr: float,
        equity: float,
        buying_power: float,
        open_position_symbols: Collection[str],
        pending_order_symbols: Collection[str],
        daily_state: DailyState,
        size_multiplier: float = 1.0,
    ) -> RiskAssessment:
        """Run all portfolio guardrails and compute position sizing for a candidate entry."""
        sym = symbol.upper()

        # 1. Daily 3% loss circuit breaker
        if daily_state.circuit_breaker_triggered:
            return RiskAssessment(
                approved=False,
                reason=daily_state.halted_reason
                or "Daily loss circuit breaker active: new entries halted for today",
            )

        normalized_open = {s.upper() for s in open_position_symbols}
        normalized_pending = {s.upper() for s in pending_order_symbols}
        active_symbols = normalized_open | normalized_pending

        # 2. Duplicate position / pending order guard
        if sym in normalized_open:
            return RiskAssessment(
                approved=False,
                reason=f"Duplicate protection: already holding an open position in {sym}",
            )
        if sym in normalized_pending:
            return RiskAssessment(
                approved=False,
                reason=f"Duplicate protection: pending order already exists for {sym}",
            )

        # 2b. Opposite-direction (Long vs Inverse ETF) conflict guard
        conflicting = CONFLICTING_EXPOSURE_MAP.get(sym, set()) & active_symbols
        if conflicting:
            return RiskAssessment(
                approved=False,
                reason=(
                    f"Inverse-ETF conflict guard: cannot open {sym} while holding/pending "
                    f"opposite exposure {sorted(conflicting)}"
                ),
            )

        # 3. Maximum concurrent positions cap (default 5)
        if len(active_symbols) >= self.config.max_concurrent_positions:
            return RiskAssessment(
                approved=False,
                reason=(
                    f"Max concurrent positions cap reached "
                    f"({len(active_symbols)}/{self.config.max_concurrent_positions})"
                ),
            )

        # 4. Dynamic position sizing (1% risk * AI multiplier & 10% allocation cap)
        return self.calculate_position_size(
            symbol=sym,
            entry_price=entry_price,
            atr=atr,
            equity=equity,
            buying_power=buying_power,
            size_multiplier=size_multiplier,
        )
