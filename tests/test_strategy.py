"""Unit tests for technical indicator accuracy and MomentumVolatilityReversionStrategy signals."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from strategy import (
    BaseStrategy,
    MomentumVolatilityReversionStrategy,
    SignalAction,
    StrategyDecision,
)
from tests.conftest import (
    build_downtrend_oversold_bars,
    build_exit_above_mid_bb_bars,
    build_ohlcv_df,
    build_uptrend_pullback_bars,
)


def _reference_wilder_rsi(closes: pd.Series, window: int = 14) -> pd.Series:
    """Independent Wilder RSI calculation (alpha = 1/window) for cross-checking."""
    diff = closes.diff()
    gains = diff.clip(lower=0.0)
    losses = (-diff).clip(lower=0.0)
    avg_gain = gains.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def _reference_wilder_atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """Independent True Range + Wilder ATR calculation matching `ta.volatility.AverageTrueRange`."""
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = np.zeros(len(df), dtype=float)
    # ta initializes ATR[window - 1] with simple mean of TR[1:window] (since tr[0] = high[0]-low[0] is skipped in ta's loop)
    # Validate against standard Wilder recursive smoothing: atr[i] = (atr[i-1] * (n-1) + tr[i]) / n
    atr[window - 1] = tr.iloc[:window].mean()
    for i in range(window, len(df)):
        atr[i] = (atr[i - 1] * (window - 1) + tr.iloc[i]) / window
    return pd.Series(atr, index=df.index)


class TestIndicatorAccuracy:
    """Verify Bollinger Bands (20, 2.0), RSI (14), EMA (200), and ATR (14) math."""

    def test_bollinger_bands_match_formula(self) -> None:
        rng = np.random.default_rng(42)
        closes = 150.0 + np.cumsum(rng.normal(0.05, 1.2, size=240))
        df = build_ohlcv_df(closes, spread=0.8)

        strategy = MomentumVolatilityReversionStrategy()
        enriched = strategy.compute_indicators(df)

        expected_mid = df["close"].rolling(window=20).mean()
        expected_std = df["close"].rolling(window=20).std(ddof=0)
        expected_upper = expected_mid + 2.0 * expected_std
        expected_lower = expected_mid - 2.0 * expected_std

        assert enriched["bb_mid"].iloc[-1] == pytest.approx(expected_mid.iloc[-1], rel=1e-9)
        assert enriched["bb_upper"].iloc[-1] == pytest.approx(expected_upper.iloc[-1], rel=1e-9)
        assert enriched["bb_lower"].iloc[-1] == pytest.approx(expected_lower.iloc[-1], rel=1e-9)

    def test_rsi_matches_wilder_reference(self) -> None:
        rng = np.random.default_rng(7)
        closes = 120.0 + np.cumsum(rng.normal(0.1, 1.5, size=250))
        df = build_ohlcv_df(closes, spread=0.7)

        strategy = MomentumVolatilityReversionStrategy()
        enriched = strategy.compute_indicators(df)
        ref_rsi = _reference_wilder_rsi(df["close"], window=14)

        assert enriched["rsi"].iloc[-1] == pytest.approx(ref_rsi.iloc[-1], abs=1e-6)
        assert 0.0 <= enriched["rsi"].iloc[-1] <= 100.0

    def test_atr_matches_true_range_wilder_smoothing(self) -> None:
        # Constant bar range of 4.0 and flat closes => exact ATR must converge to 4.0
        closes = np.full(220, 100.0)
        df = build_ohlcv_df(closes, spread=2.0)  # high=102, low=98 => TR=4.0 every bar

        strategy = MomentumVolatilityReversionStrategy()
        enriched = strategy.compute_indicators(df)
        assert enriched["atr"].iloc[-1] == pytest.approx(4.0, abs=1e-6)

        # Also test non-trivial random series against Wilder recursion
        rng = np.random.default_rng(99)
        random_closes = 100.0 + np.cumsum(rng.normal(0.0, 1.4, size=240))
        df_rand = build_ohlcv_df(random_closes, spread=1.1)
        enriched_rand = strategy.compute_indicators(df_rand)
        ref_atr = _reference_wilder_atr(df_rand, window=14)

        # After 240 bars, initialization differences decay exponentially (~(13/14)^226 < 1e-7)
        assert enriched_rand["atr"].iloc[-1] == pytest.approx(ref_atr.iloc[-1], rel=1e-4)

    def test_ema_200_matches_pandas_ewm(self) -> None:
        closes = np.linspace(100.0, 200.0, 250)
        df = build_ohlcv_df(closes)
        strategy = MomentumVolatilityReversionStrategy()
        enriched = strategy.compute_indicators(df)

        expected_ema = df["close"].ewm(span=200, min_periods=200, adjust=False).mean()
        assert enriched["ema_200"].iloc[-1] == pytest.approx(expected_ema.iloc[-1], rel=1e-9)


class TestStrategySignals:
    """Verify entry, exit, and rejection behavior of MomentumVolatilityReversionStrategy."""

    def test_valid_uptrend_pullback_generates_buy_signal(self) -> None:
        df = build_uptrend_pullback_bars()
        strategy = MomentumVolatilityReversionStrategy()
        decision = strategy.evaluate("NVDA", df, has_open_position=False)

        assert decision.action == SignalAction.BUY
        assert decision.snapshot is not None
        assert decision.snapshot.close <= decision.snapshot.bb_lower or decision.snapshot.low <= decision.snapshot.bb_lower
        assert decision.snapshot.rsi < 32.0
        assert decision.snapshot.close > decision.snapshot.ema_200
        assert decision.snapshot.rel_volume >= 1.0
        assert decision.snapshot.rel_volume > decision.snapshot.prev_rel_volume
        assert decision.entry_price == pytest.approx(decision.snapshot.close)
        assert decision.atr is not None and decision.atr > 0

    def test_downtrend_rejected_by_200_ema_filter(self) -> None:
        df = build_downtrend_oversold_bars()
        strategy = MomentumVolatilityReversionStrategy()
        decision = strategy.evaluate("AMD", df, has_open_position=False)

        assert decision.action == SignalAction.HOLD
        assert "200 EMA" in decision.reason

    def test_falling_relative_volume_rejects_entry(self) -> None:
        df = build_uptrend_pullback_bars()
        # Override last bar volume so relative volume drops below prior bar & below 1.0x
        df.iloc[-2, df.columns.get_loc("volume")] = 150_000.0
        df.iloc[-1, df.columns.get_loc("volume")] = 60_000.0

        strategy = MomentumVolatilityReversionStrategy()
        decision = strategy.evaluate("AAPL", df, has_open_position=False)

        assert decision.action == SignalAction.HOLD
        assert "relative volume" in decision.reason.lower()

    def test_exit_signal_when_price_crosses_above_middle_bb(self) -> None:
        df = build_exit_above_mid_bb_bars()
        strategy = MomentumVolatilityReversionStrategy()
        decision = strategy.evaluate("MSFT", df, has_open_position=True)

        assert decision.action == SignalAction.EXIT
        assert decision.snapshot is not None
        assert decision.snapshot.close > decision.snapshot.bb_mid

    def test_hold_when_open_position_still_below_middle_bb(self) -> None:
        df = build_uptrend_pullback_bars()
        strategy = MomentumVolatilityReversionStrategy()
        decision = strategy.evaluate("NVDA", df, has_open_position=True)

        assert decision.action == SignalAction.HOLD
        assert "Holding position" in decision.reason

    def test_insufficient_bars_handled_gracefully(self) -> None:
        df = build_ohlcv_df(np.linspace(100.0, 110.0, 50))
        strategy = MomentumVolatilityReversionStrategy()
        decision = strategy.evaluate("QQQ", df, has_open_position=False)

        assert decision.action == SignalAction.HOLD
        assert "Insufficient bars" in decision.reason

    def test_base_strategy_is_modular_and_subclassable(self) -> None:
        class DummyStrategy(BaseStrategy):
            @property
            def name(self) -> str:
                return "Dummy"

            @property
            def min_bars_required(self) -> int:
                return 1

            def compute_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
                return df.copy()

            def evaluate(self, symbol: str, df: pd.DataFrame, has_open_position: bool = False) -> StrategyDecision:
                return StrategyDecision(symbol=symbol, action=SignalAction.HOLD, reason="Dummy hold")

        custom = DummyStrategy()
        assert isinstance(custom, BaseStrategy)
        assert custom.evaluate("TSLA", build_ohlcv_df([100.0, 101.0])).action == SignalAction.HOLD
