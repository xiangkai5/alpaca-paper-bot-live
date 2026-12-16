"""Alpaca Paper Trading broker wrapper built on the official `alpaca-py` SDK.

Strictly enforces the Paper Trading endpoint (`https://paper-api.alpaca.markets`)
and submits automated bracket orders (`OrderClass.BRACKET`) with attached
server-side stop-loss and take-profit legs.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from zoneinfo import ZoneInfo

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderClass, OrderSide, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import (
    GetOrdersRequest,
    LimitOrderRequest,
    MarketOrderRequest,
    StopLossRequest,
    TakeProfitRequest,
)

from config import PAPER_TRADING_BASE_URL, BotConfig
from risk_manager import TradePlan

US_EASTERN = ZoneInfo("America/New_York")


class MarketSession(str, Enum):
    REGULAR = "REGULAR"
    PRE_MARKET = "PRE_MARKET"
    AFTER_HOURS = "AFTER_HOURS"
    OVERNIGHT = "OVERNIGHT"
    WEEKEND_CLOSED = "WEEKEND_CLOSED"
    HOLIDAY_CLOSED = "HOLIDAY_CLOSED"

    @property
    def is_extended(self) -> bool:
        return self in {
            MarketSession.PRE_MARKET,
            MarketSession.AFTER_HOURS,
            MarketSession.OVERNIGHT,
        }

    @property
    def is_tradable_24_5(self) -> bool:
        return self == MarketSession.REGULAR or self.is_extended


@dataclass(frozen=True)
class AccountSnapshot:
    equity: float
    cash: float
    buying_power: float
    last_equity: float
    status: str


@dataclass(frozen=True)
class BrokerPosition:
    symbol: str
    qty: float
    avg_entry_price: float
    current_price: float
    market_value: float
    unrealized_pl: float
    unrealized_plpc: float


@dataclass(frozen=True)
class BrokerOrder:
    order_id: str
    symbol: str
    side: str
    qty: float
    order_type: str
    order_class: str
    status: str
    limit_price: float | None = None
    stop_price: float | None = None
    filled_avg_price: float | None = None
    created_at: str = ""


@dataclass(frozen=True)
class MarketClock:
    is_open: bool
    timestamp: datetime
    next_open: datetime
    next_close: datetime


def determine_market_session(clock: MarketClock) -> MarketSession:
    """Classify the current Alpaca 24/5 US equity market session in US/Eastern time.

    Alpaca 24/5 schedule (Sunday 8:00 PM ET – Friday 8:00 PM ET):
      - Regular:      09:30 – 16:00 ET (Mon–Fri, clock.is_open == True)
      - Pre-Market:   04:00 – 09:30 ET (Mon–Fri)
      - After-Hours:  16:00 – 20:00 ET (Mon–Fri)
      - Overnight:    20:00 – 04:00 ET (Sun–Thu evenings into Mon–Fri mornings)
      - Weekend:      Fri 20:00 ET – Sun 20:00 ET
    """
    if clock.is_open:
        return MarketSession.REGULAR

    now_et = clock.timestamp.astimezone(US_EASTERN)
    next_open_et = clock.next_open.astimezone(US_EASTERN)
    wd = now_et.weekday()  # Mon=0 .. Fri=4, Sat=5, Sun=6
    hm = (now_et.hour, now_et.minute)

    # Weekend blackout (Fri 8 PM ET through Sun 8 PM ET)
    if (wd == 4 and hm >= (20, 0)) or wd == 5 or (wd == 6 and hm < (20, 0)):
        return MarketSession.WEEKEND_CLOSED

    # Daytime regular-hours window while clock.is_open is False => US market holiday
    if wd < 5 and (9, 30) <= hm < (16, 0):
        return MarketSession.HOLIDAY_CLOSED

    # Pre-market on a weekday where next regular open is NOT today => US market holiday
    if wd < 5 and (4, 0) <= hm < (9, 30):
        if next_open_et.date() > now_et.date():
            return MarketSession.HOLIDAY_CLOSED
        return MarketSession.PRE_MARKET

    if wd < 5 and (16, 0) <= hm < (20, 0):
        return MarketSession.AFTER_HOURS

    # Overnight window (20:00–23:59 Sun–Thu, or 00:00–03:59 Mon–Fri)
    return MarketSession.OVERNIGHT


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _enum_str(value: Any) -> str:
    if value is None:
        return ""
    if hasattr(value, "value"):
        return str(value.value)
    return str(value)


def _ensure_utc(dt: Any) -> datetime:
    if isinstance(dt, datetime):
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    return datetime.now(timezone.utc)


class AlpacaPaperBroker:
    """Strictly paper-only Alpaca execution client."""

    def __init__(
        self,
        config: BotConfig,
        trading_client: TradingClient | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        if config.alpaca_base_url != PAPER_TRADING_BASE_URL:
            raise ValueError(
                f"AlpacaPaperBroker refuses non-paper endpoint: {config.alpaca_base_url}"
            )
        self.config = config
        self.logger = logger or logging.getLogger("trading_bot.broker")

        if trading_client is not None:
            self._client = trading_client
        else:
            config.validate_credentials()
            self._client = TradingClient(
                api_key=config.alpaca_api_key,
                secret_key=config.alpaca_secret_key,
                paper=True,
                url_override=PAPER_TRADING_BASE_URL,
            )

    def get_clock(self) -> MarketClock:
        clock = self._client.get_clock()
        return MarketClock(
            is_open=bool(clock.is_open),
            timestamp=_ensure_utc(getattr(clock, "timestamp", None)),
            next_open=_ensure_utc(getattr(clock, "next_open", None)),
            next_close=_ensure_utc(getattr(clock, "next_close", None)),
        )

    def get_account(self) -> AccountSnapshot:
        acct = self._client.get_account()
        return AccountSnapshot(
            equity=_safe_float(getattr(acct, "equity", 0.0)),
            cash=_safe_float(getattr(acct, "cash", 0.0)),
            buying_power=_safe_float(getattr(acct, "buying_power", 0.0)),
            last_equity=_safe_float(getattr(acct, "last_equity", 0.0)),
            status=_enum_str(getattr(acct, "status", "UNKNOWN")),
        )

    def get_open_positions(self) -> dict[str, BrokerPosition]:
        raw_positions = self._client.get_all_positions() or []
        positions: dict[str, BrokerPosition] = {}
        for pos in raw_positions:
            sym = str(pos.symbol).upper()
            positions[sym] = BrokerPosition(
                symbol=sym,
                qty=_safe_float(getattr(pos, "qty", 0.0)),
                avg_entry_price=_safe_float(getattr(pos, "avg_entry_price", 0.0)),
                current_price=_safe_float(getattr(pos, "current_price", 0.0)),
                market_value=_safe_float(getattr(pos, "market_value", 0.0)),
                unrealized_pl=_safe_float(getattr(pos, "unrealized_pl", 0.0)),
                unrealized_plpc=_safe_float(getattr(pos, "unrealized_plpc", 0.0)),
            )
        return positions

    def get_open_orders(self) -> list[BrokerOrder]:
        req = GetOrdersRequest(status=QueryOrderStatus.OPEN, nested=True)
        raw_orders = self._client.get_orders(filter=req) or []
        return [self._map_order(o) for o in raw_orders]

    def get_recent_closed_orders(
        self, symbols: list[str] | None = None, limit: int = 50
    ) -> list[BrokerOrder]:
        req_kwargs: dict[str, Any] = {
            "status": QueryOrderStatus.CLOSED,
            "limit": limit,
            "nested": True,
        }
        if symbols:
            req_kwargs["symbols"] = [s.upper() for s in symbols]
        req = GetOrdersRequest(**req_kwargs)
        raw_orders = self._client.get_orders(filter=req) or []
        return [self._map_order(o) for o in raw_orders]

    def submit_bracket_buy(self, trade_plan: TradePlan) -> BrokerOrder:
        """Submit an automated Bracket Market Buy order with server-side SL & TP legs (Regular Hours)."""
        order_request = MarketOrderRequest(
            symbol=trade_plan.symbol.upper(),
            qty=trade_plan.qty,
            side=OrderSide.BUY,
            time_in_force=TimeInForce.GTC,
            order_class=OrderClass.BRACKET,
            take_profit=TakeProfitRequest(limit_price=trade_plan.take_profit),
            stop_loss=StopLossRequest(stop_price=trade_plan.stop_loss),
        )
        self.logger.info(
            "Submitting BRACKET BUY: %s qty=%d SL=$%.2f TP=$%.2f",
            trade_plan.symbol,
            trade_plan.qty,
            trade_plan.stop_loss,
            trade_plan.take_profit,
        )
        submitted = self._client.submit_order(order_data=order_request)
        return self._map_order(submitted)

    def submit_extended_hours_limit_buy(
        self,
        trade_plan: TradePlan,
        limit_price: float | None = None,
    ) -> BrokerOrder:
        """Submit an Alpaca 24/5 Extended-Hours Limit Buy order (DAY, extended_hours=True).

        Alpaca only permits LIMIT orders (DAY or GTC) with extended_hours=True outside
        regular market hours; stop-loss and take-profit targets are tracked in SQLite and
        enforced locally by the bot until exited.
        """
        slippage = self.config.extended_hours_limit_slippage_pct
        effective_limit = (
            round(limit_price, 2)
            if limit_price is not None
            else round(trade_plan.entry_price * (1.0 + slippage), 2)
        )
        order_request = LimitOrderRequest(
            symbol=trade_plan.symbol.upper(),
            qty=trade_plan.qty,
            side=OrderSide.BUY,
            time_in_force=TimeInForce.DAY,
            limit_price=effective_limit,
            extended_hours=True,
        )
        self.logger.info(
            "Submitting EXTENDED-HOURS LIMIT BUY: %s qty=%d limit=$%.2f (local SL=$%.2f TP=$%.2f)",
            trade_plan.symbol,
            trade_plan.qty,
            effective_limit,
            trade_plan.stop_loss,
            trade_plan.take_profit,
        )
        submitted = self._client.submit_order(order_data=order_request)
        return self._map_order(submitted)

    def submit_extended_hours_limit_sell(
        self,
        symbol: str,
        qty: float,
        reference_price: float,
        limit_price: float | None = None,
    ) -> BrokerOrder:
        """Cancel open orders for symbol and submit an extended-hours Limit Sell exit."""
        sym = symbol.upper()
        self.cancel_open_orders_for_symbol(sym)
        slippage = self.config.extended_hours_limit_slippage_pct
        effective_limit = (
            round(limit_price, 2)
            if limit_price is not None
            else max(0.01, round(reference_price * (1.0 - slippage), 2))
        )
        order_request = LimitOrderRequest(
            symbol=sym,
            qty=qty,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.DAY,
            limit_price=effective_limit,
            extended_hours=True,
        )
        self.logger.info(
            "Submitting EXTENDED-HOURS LIMIT SELL: %s qty=%g limit=$%.2f",
            sym,
            qty,
            effective_limit,
        )
        submitted = self._client.submit_order(order_data=order_request)
        return self._map_order(submitted)

    def cancel_open_orders_for_symbol(self, symbol: str) -> list[str]:
        """Cancel all open orders (including bracket legs) for a symbol before manual exit."""
        sym = symbol.upper()
        cancelled_ids: list[str] = []
        for order in self.get_open_orders():
            if order.symbol == sym:
                self._client.cancel_order_by_id(order.order_id)
                cancelled_ids.append(order.order_id)
                self.logger.info("Cancelled open order %s for %s", order.order_id, sym)
        return cancelled_ids

    def close_position_safely(self, symbol: str) -> BrokerOrder | None:
        """Release any bracket child orders and liquidate the open position at market (Regular Hours)."""
        sym = symbol.upper()
        self.cancel_open_orders_for_symbol(sym)
        self.logger.info("Closing open position for %s at market", sym)
        closed_order = self._client.close_position(sym)
        if closed_order is None:
            return None
        return self._map_order(closed_order)

    @staticmethod
    def _map_order(order: Any) -> BrokerOrder:
        created = getattr(order, "created_at", None)
        created_str = created.isoformat() if hasattr(created, "isoformat") else str(created or "")
        return BrokerOrder(
            order_id=str(getattr(order, "id", "")),
            symbol=str(getattr(order, "symbol", "")).upper(),
            side=_enum_str(getattr(order, "side", "")).lower(),
            qty=_safe_float(getattr(order, "qty", 0.0)),
            order_type=_enum_str(getattr(order, "type", getattr(order, "order_type", ""))).lower(),
            order_class=_enum_str(getattr(order, "order_class", "simple")).lower(),
            status=_enum_str(getattr(order, "status", "")).lower(),
            limit_price=_optional_float(getattr(order, "limit_price", None)),
            stop_price=_optional_float(getattr(order, "stop_price", None)),
            filled_avg_price=_optional_float(getattr(order, "filled_avg_price", None)),
            created_at=created_str,
        )
