"""Shared fixtures, synthetic OHLCV datasets, and Alpaca SDK mocks for pytest."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from config import PAPER_TRADING_BASE_URL, BotConfig


def make_test_config(tmp_path: Path, **overrides: Any) -> BotConfig:
    defaults: dict[str, Any] = {
        "alpaca_api_key": "PKTEST123456",
        "alpaca_secret_key": "SKTEST123456",
        "alpaca_base_url": PAPER_TRADING_BASE_URL,
        "alpaca_data_feed": "iex",
        "watchlist": ("NVDA", "AAPL", "MSFT"),
        "poll_interval_minutes": 15,
        "allow_extended_hours": False,
        "state_db_path": tmp_path / "test_state.db",
        "audit_log_path": tmp_path / "test_audit.log",
        "trades_csv_path": tmp_path / "test_trades.csv",
        "github_pages_docs_dir": tmp_path / "docs",
    }
    defaults.update(overrides)
    return BotConfig(**defaults)


def build_ohlcv_df(
    closes: list[float] | np.ndarray,
    volumes: list[float] | np.ndarray | None = None,
    spread: float = 1.0,
    start: datetime | None = None,
) -> pd.DataFrame:
    """Create a deterministic UTC-indexed 1H OHLCV DataFrame from close prices."""
    close_arr = np.asarray(closes, dtype=float)
    n = len(close_arr)
    start_dt = start or datetime(2026, 1, 2, 14, 30, tzinfo=timezone.utc)
    index = pd.date_range(start=start_dt, periods=n, freq="1h", tz="UTC")

    opens = np.roll(close_arr, 1)
    opens[0] = close_arr[0]
    highs = np.maximum(opens, close_arr) + spread
    lows = np.minimum(opens, close_arr) - spread

    if volumes is None:
        vol_arr = np.full(n, 100_000.0)
    else:
        vol_arr = np.asarray(volumes, dtype=float)

    return pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": close_arr,
            "volume": vol_arr,
        },
        index=index,
    )


def build_uptrend_pullback_bars(n_uptrend: int = 240) -> pd.DataFrame:
    """Generate 1H bars in a strong uptrend (close > 200 EMA) followed by an oversold
    pullback touching/closing below the lower Bollinger Band with RSI < 32 and rising rel volume.
    """
    # Steady uptrend from 100 -> 220 over 240 bars
    base = np.linspace(100.0, 220.0, n_uptrend)
    # Small oscillation during uptrend so volatility / ATR are realistic
    wave = np.sin(np.arange(n_uptrend) * 0.4) * 0.6
    uptrend = base + wave

    # Sharp 8-bar pullback while remaining comfortably above the ~165-175 200 EMA
    pullback = np.array([218.5, 216.0, 213.0, 209.5, 206.0, 202.0, 198.0, 193.0])
    closes = np.concatenate([uptrend, pullback])

    volumes = np.full(len(closes), 100_000.0)
    # Increasing relative volume on the final 2 bars (> 1.0x and rising)
    volumes[-2] = 140_000.0
    volumes[-1] = 220_000.0

    return build_ohlcv_df(closes, volumes=volumes, spread=1.2)


def build_exit_above_mid_bb_bars(n_bars: int = 245) -> pd.DataFrame:
    """Generate 1H bars where the latest bar bounces cleanly above the 20-period SMA."""
    base = np.linspace(100.0, 180.0, n_bars - 10)
    dip_and_bounce = np.array([178, 175, 172, 170, 169, 171, 174, 178, 182, 188], dtype=float)
    closes = np.concatenate([base, dip_and_bounce])
    return build_ohlcv_df(closes, spread=1.0)


def build_downtrend_oversold_bars(n_bars: int = 245) -> pd.DataFrame:
    """Generate 1H bars in a sustained downtrend (close < 200 EMA) that are also oversold."""
    downtrend = np.linspace(220.0, 130.0, n_bars - 6)
    drop = np.array([127.0, 123.0, 118.0, 113.0, 108.0, 102.0])
    closes = np.concatenate([downtrend, drop])
    volumes = np.full(len(closes), 100_000.0)
    volumes[-2] = 130_000.0
    volumes[-1] = 210_000.0
    return build_ohlcv_df(closes, volumes=volumes, spread=1.2)


def make_mock_barset(symbol_dfs: dict[str, pd.DataFrame]) -> SimpleNamespace:
    """Simulate an alpaca-py BarSet exposing a MultiIndex (symbol, timestamp) `.df`."""
    frames = []
    for sym, df in symbol_dfs.items():
        copy_df = df.copy()
        copy_df["symbol"] = sym
        copy_df["timestamp"] = copy_df.index
        frames.append(copy_df)
    combined = pd.concat(frames, ignore_index=True).set_index(["symbol", "timestamp"])
    return SimpleNamespace(df=combined)


def make_mock_trading_client(
    is_open: bool = True,
    equity: float = 100_000.0,
    buying_power: float = 100_000.0,
    cash: float = 100_000.0,
    positions: list[Any] | None = None,
    open_orders: list[Any] | None = None,
    closed_orders: list[Any] | None = None,
) -> MagicMock:
    client = MagicMock()
    now = datetime(2026, 6, 15, 15, 0, tzinfo=timezone.utc)
    client.get_clock.return_value = SimpleNamespace(
        is_open=is_open,
        timestamp=now,
        next_open=now + timedelta(hours=16),
        next_close=now + timedelta(hours=5),
    )
    client.get_account.return_value = SimpleNamespace(
        equity=str(equity),
        cash=str(cash),
        buying_power=str(buying_power),
        last_equity=str(equity),
        status="ACTIVE",
    )
    client.get_all_positions.return_value = positions or []

    def _get_orders(filter=None):
        status_str = str(getattr(filter, "status", "open")).lower()
        if "closed" in status_str:
            return closed_orders or []
        return open_orders or []

    client.get_orders.side_effect = _get_orders
    return client


@pytest.fixture
def test_config(tmp_path: Path) -> BotConfig:
    return make_test_config(tmp_path)
