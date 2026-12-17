"""Modular quantitative strategy engine.

Provides `BaseStrategy` for pluggable strategy development and implements
`MomentumVolatilityReversionStrategy` combining Bollinger Bands (20, 2.0),
RSI (14), 200-period EMA trend filter, ATR (14), and relative volume on 1H bars.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator
from ta.volatility import AverageTrueRange, BollingerBands

from config import BotConfig


class SignalAction(str, Enum):
    BUY = "BUY"
    EXIT = "EXIT"
    HOLD = "HOLD"


@dataclass(frozen=True)
class IndicatorSnapshot:
    """Latest technical indicator readings for audit logging and dashboard display."""

    timestamp: str
    close: float
    high: float
    low: float
    volume: float
    bb_upper: float
    bb_mid: float
    bb_lower: float
    rsi: float
    ema_200: float
    atr: float
    rel_volume: float
    prev_rel_volume: float


@dataclass(frozen=True)
class StrategyDecision:
    """Structured strategy output for a single symbol."""

    symbol: str
    action: SignalAction
    reason: str
    snapshot: IndicatorSnapshot | None = None
    entry_price: float | None = None
    atr: float | None = None


class BaseStrategy(ABC):
    """Abstract base class for pluggable trading strategies."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable strategy identifier."""

    @property
    @abstractmethod
    def min_bars_required(self) -> int:
        """Minimum number of OHLCV bars required before generating signals."""

    @abstractmethod
    def compute_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of `df` enriched with technical indicator columns."""

    @abstractmethod
    def evaluate(
        self,
        symbol: str,
        df: pd.DataFrame,
        has_open_position: bool = False,
        relax_volume_filter: bool = False,
    ) -> StrategyDecision:
        """Evaluate the latest bar and produce a BUY, EXIT, or HOLD decision."""


class MomentumVolatilityReversionStrategy(BaseStrategy):
    """1H uptrend pullback / volatility mean-reversion strategy.

    Long Entry (no open position):
      1. Price touches or closes below the lower Bollinger Band (20, 2.0)
      2. RSI (14) < 32 (oversold)
      3. Close > 200-period EMA (uptrend filter)
      4. Increasing relative volume (rel_vol >= min_relative_volume and rel_vol > prev_rel_vol)

    Exit (holding an open long position):
      - Price crosses back above the middle Bollinger Band (20 SMA)
      (Server-side Alpaca bracket orders independently enforce 2x ATR SL and 3x ATR TP.)
    """

    def __init__(
        self,
        bb_window: int = 20,
        bb_std_dev: float = 2.0,
        rsi_window: int = 14,
        rsi_oversold_threshold: float = 32.0,
        ema_trend_window: int = 200,
        atr_window: int = 14,
        rel_volume_window: int = 20,
        min_relative_volume: float = 1.0,
    ) -> None:
        self.bb_window = bb_window
        self.bb_std_dev = bb_std_dev
        self.rsi_window = rsi_window
        self.rsi_oversold_threshold = rsi_oversold_threshold
        self.ema_trend_window = ema_trend_window
        self.atr_window = atr_window
        self.rel_volume_window = rel_volume_window
        self.min_relative_volume = min_relative_volume

    @classmethod
    def from_config(cls, config: BotConfig) -> "MomentumVolatilityReversionStrategy":
        return cls(
            bb_window=config.bb_window,
            bb_std_dev=config.bb_std_dev,
            rsi_window=config.rsi_window,
            rsi_oversold_threshold=config.rsi_oversold_threshold,
            ema_trend_window=config.ema_trend_window,
            atr_window=config.atr_window,
            rel_volume_window=config.rel_volume_window,
            min_relative_volume=config.min_relative_volume,
        )

    @property
    def name(self) -> str:
        return "MomentumVolatilityReversion_1H"

    @property
    def min_bars_required(self) -> int:
        return (
            max(
                self.bb_window,
                self.rsi_window,
                self.ema_trend_window,
                self.atr_window,
                self.rel_volume_window,
            )
            + 2
        )

    def compute_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        required = {"open", "high", "low", "close", "volume"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Input DataFrame missing required columns: {sorted(missing)}")

        out = df.copy()

        bb = BollingerBands(
            close=out["close"],
            window=self.bb_window,
            window_dev=self.bb_std_dev,
        )
        out["bb_upper"] = bb.bollinger_hband()
        out["bb_mid"] = bb.bollinger_mavg()
        out["bb_lower"] = bb.bollinger_lband()

        rsi = RSIIndicator(close=out["close"], window=self.rsi_window)
        out["rsi"] = rsi.rsi()

        ema = EMAIndicator(close=out["close"], window=self.ema_trend_window)
        out["ema_200"] = ema.ema_indicator()

        atr = AverageTrueRange(
            high=out["high"],
            low=out["low"],
            close=out["close"],
            window=self.atr_window,
        )
        out["atr"] = atr.average_true_range()

        vol_sma = out["volume"].rolling(
            window=self.rel_volume_window,
            min_periods=self.rel_volume_window,
        ).mean()
        out["vol_sma"] = vol_sma
        out["rel_volume"] = out["volume"] / vol_sma.replace(0.0, np.nan)

        return out

    def evaluate(
        self,
        symbol: str,
        df: pd.DataFrame,
        has_open_position: bool = False,
        relax_volume_filter: bool = False,
    ) -> StrategyDecision:
        sym = symbol.upper()
        if df is None or df.empty:
            return StrategyDecision(
                symbol=sym,
                action=SignalAction.HOLD,
                reason="No market data bars available",
            )

        if len(df) < self.min_bars_required:
            return StrategyDecision(
                symbol=sym,
                action=SignalAction.HOLD,
                reason=(
                    f"Insufficient bars for warmup "
                    f"({len(df)} < {self.min_bars_required})"
                ),
            )

        enriched = self.compute_indicators(df)
        latest = enriched.iloc[-1]
        prev = enriched.iloc[-2]

        check_values = [
            latest["bb_upper"],
            latest["bb_mid"],
            latest["bb_lower"],
            latest["rsi"],
            latest["ema_200"],
            latest["atr"],
            latest["rel_volume"],
            prev["rel_volume"],
        ]
        if any(pd.isna(v) for v in check_values):
            return StrategyDecision(
                symbol=sym,
                action=SignalAction.HOLD,
                reason="Indicators still warming up (NaN encountered)",
            )

        ts_str = (
            latest.name.isoformat()
            if hasattr(latest.name, "isoformat")
            else str(latest.name)
        )
        snapshot = IndicatorSnapshot(
            timestamp=ts_str,
            close=float(latest["close"]),
            high=float(latest["high"]),
            low=float(latest["low"]),
            volume=float(latest["volume"]),
            bb_upper=float(latest["bb_upper"]),
            bb_mid=float(latest["bb_mid"]),
            bb_lower=float(latest["bb_lower"]),
            rsi=float(latest["rsi"]),
            ema_200=float(latest["ema_200"]),
            atr=float(latest["atr"]),
            rel_volume=float(latest["rel_volume"]),
            prev_rel_volume=float(prev["rel_volume"]),
        )

        # Exit logic when currently holding a long position
        if has_open_position:
            if snapshot.close > snapshot.bb_mid:
                return StrategyDecision(
                    symbol=sym,
                    action=SignalAction.EXIT,
                    reason=(
                        f"Mean-reversion exit: close {snapshot.close:.2f} crossed above "
                        f"middle BB (20 SMA) {snapshot.bb_mid:.2f}"
                    ),
                    snapshot=snapshot,
                    entry_price=snapshot.close,
                    atr=snapshot.atr,
                )
            return StrategyDecision(
                symbol=sym,
                action=SignalAction.HOLD,
                reason=(
                    f"Holding position: close {snapshot.close:.2f} <= middle BB "
                    f"{snapshot.bb_mid:.2f} (SL/TP active)"
                ),
                snapshot=snapshot,
            )

        # Long entry criteria checks
        failed_reasons: list[str] = []

        touched_lower_bb = (
            snapshot.low <= snapshot.bb_lower or snapshot.close <= snapshot.bb_lower
        )
        if not touched_lower_bb:
            failed_reasons.append(
                f"price above lower BB (low={snapshot.low:.2f}, close={snapshot.close:.2f} > {snapshot.bb_lower:.2f})"
            )

        if not (snapshot.rsi < self.rsi_oversold_threshold):
            failed_reasons.append(
                f"RSI {snapshot.rsi:.2f} >= {self.rsi_oversold_threshold:.1f}"
            )

        if not (snapshot.close > snapshot.ema_200):
            failed_reasons.append(
                f"below 200 EMA trend filter ({snapshot.close:.2f} <= {snapshot.ema_200:.2f})"
            )

        if not relax_volume_filter:
            increasing_rel_vol = (
                snapshot.rel_volume >= self.min_relative_volume
                and snapshot.rel_volume > snapshot.prev_rel_volume
            )
            if not increasing_rel_vol:
                failed_reasons.append(
                    f"relative volume not increasing/elevated "
                    f"(curr={snapshot.rel_volume:.2f}x, prev={snapshot.prev_rel_volume:.2f}x, "
                    f"min={self.min_relative_volume:.2f}x)"
                )

        if snapshot.atr <= 0:
            failed_reasons.append("ATR is non-positive")

        if failed_reasons:
            return StrategyDecision(
                symbol=sym,
                action=SignalAction.HOLD,
                reason="Entry rejected: " + "; ".join(failed_reasons),
                snapshot=snapshot,
            )

        return StrategyDecision(
            symbol=sym,
            action=SignalAction.BUY,
            reason=(
                f"Long pullback confirmed: low={snapshot.low:.2f} <= BB_low={snapshot.bb_lower:.2f}, "
                f"RSI={snapshot.rsi:.2f} < {self.rsi_oversold_threshold:.1f}, "
                f"close={snapshot.close:.2f} > EMA200={snapshot.ema_200:.2f}, "
                f"relVol={snapshot.rel_volume:.2f}x (prev {snapshot.prev_rel_volume:.2f}x)"
            ),
            snapshot=snapshot,
            entry_price=snapshot.close,
            atr=snapshot.atr,
        )


class ActiveIntradayDualStrategy(BaseStrategy):
    """High-frequency short-term strategy for 5Min bars across long equities & inverse/short ETFs.

    Entry Triggers (either fires a BUY when no open position is held):
      A) Uptrend Pullback Dip:
         - Close > trend EMA (default 100 EMA on 5Min bars)
         - Low or Close <= Lower Bollinger Band (20, 1.8)
         - RSI (14) < oversold threshold (default 38.0)
      B) Fast Momentum Continuation (rides active breakouts & surging inverse ETFs):
         - Close > trend EMA
         - EMA(9) > EMA(21) (short-term bullish stack)
         - Close > Middle BB (20 SMA) and Close > Previous Close
         - 50.0 <= RSI(14) <= 68.0 (strong momentum without chasing overbought extremes)

    Active Exits (in addition to 2x ATR Stop-Loss & 3x ATR Take-Profit):
      - Close drops below EMA(21) (fast trend breakdown), OR
      - RSI(14) > 78.0 (short-term exhaustion profit-take)
    """

    def __init__(
        self,
        bb_window: int = 20,
        bb_std_dev: float = 1.8,
        rsi_window: int = 14,
        rsi_oversold_threshold: float = 38.0,
        ema_fast_window: int = 9,
        ema_slow_window: int = 21,
        ema_trend_window: int = 100,
        atr_window: int = 14,
        rel_volume_window: int = 20,
        min_relative_volume: float = 0.8,
        momentum_rsi_min: float = 50.0,
        momentum_rsi_max: float = 68.0,
        exit_rsi_overbought: float = 78.0,
    ) -> None:
        self.bb_window = bb_window
        self.bb_std_dev = bb_std_dev
        self.rsi_window = rsi_window
        self.rsi_oversold_threshold = rsi_oversold_threshold
        self.ema_fast_window = ema_fast_window
        self.ema_slow_window = ema_slow_window
        self.ema_trend_window = ema_trend_window
        self.atr_window = atr_window
        self.rel_volume_window = rel_volume_window
        self.min_relative_volume = min_relative_volume
        self.momentum_rsi_min = momentum_rsi_min
        self.momentum_rsi_max = momentum_rsi_max
        self.exit_rsi_overbought = exit_rsi_overbought

    @classmethod
    def from_config(cls, config: BotConfig) -> "ActiveIntradayDualStrategy":
        return cls(
            bb_window=config.bb_window,
            bb_std_dev=config.bb_std_dev,
            rsi_window=config.rsi_window,
            rsi_oversold_threshold=config.rsi_oversold_threshold,
            ema_trend_window=config.ema_trend_window,
            atr_window=config.atr_window,
            rel_volume_window=config.rel_volume_window,
            min_relative_volume=min(config.min_relative_volume, 0.8),
        )

    @property
    def name(self) -> str:
        return "ActiveIntradayDual_5M"

    @property
    def min_bars_required(self) -> int:
        return (
            max(
                self.bb_window,
                self.rsi_window,
                self.ema_trend_window,
                self.atr_window,
                self.rel_volume_window,
            )
            + 2
        )

    def compute_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        required = {"open", "high", "low", "close", "volume"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Input DataFrame missing required columns: {sorted(missing)}")

        out = df.copy()
        bb = BollingerBands(
            close=out["close"],
            window=self.bb_window,
            window_dev=self.bb_std_dev,
        )
        out["bb_upper"] = bb.bollinger_hband()
        out["bb_mid"] = bb.bollinger_mavg()
        out["bb_lower"] = bb.bollinger_lband()

        out["rsi"] = RSIIndicator(close=out["close"], window=self.rsi_window).rsi()
        out["ema_9"] = EMAIndicator(close=out["close"], window=self.ema_fast_window).ema_indicator()
        out["ema_21"] = EMAIndicator(close=out["close"], window=self.ema_slow_window).ema_indicator()
        out["ema_200"] = EMAIndicator(close=out["close"], window=self.ema_trend_window).ema_indicator()
        out["atr"] = AverageTrueRange(
            high=out["high"],
            low=out["low"],
            close=out["close"],
            window=self.atr_window,
        ).average_true_range()

        vol_sma = out["volume"].rolling(
            window=self.rel_volume_window,
            min_periods=self.rel_volume_window,
        ).mean()
        out["vol_sma"] = vol_sma
        out["rel_volume"] = out["volume"] / vol_sma.replace(0.0, np.nan)
        return out

    def evaluate(
        self,
        symbol: str,
        df: pd.DataFrame,
        has_open_position: bool = False,
        relax_volume_filter: bool = False,
    ) -> StrategyDecision:
        sym = symbol.upper()
        if df is None or df.empty:
            return StrategyDecision(sym, SignalAction.HOLD, "No market data bars available")
        if len(df) < self.min_bars_required:
            return StrategyDecision(
                sym,
                SignalAction.HOLD,
                f"Insufficient bars for warmup ({len(df)} < {self.min_bars_required})",
            )

        enriched = self.compute_indicators(df)
        latest = enriched.iloc[-1]
        prev = enriched.iloc[-2]

        check_vals = [
            latest["bb_upper"],
            latest["bb_mid"],
            latest["bb_lower"],
            latest["rsi"],
            latest["ema_9"],
            latest["ema_21"],
            latest["ema_200"],
            latest["atr"],
        ]
        if any(pd.isna(v) for v in check_vals):
            return StrategyDecision(sym, SignalAction.HOLD, "Indicators still warming up (NaN)")

        rel_vol = 0.0 if pd.isna(latest["rel_volume"]) else float(latest["rel_volume"])
        prev_rel_vol = 0.0 if pd.isna(prev["rel_volume"]) else float(prev["rel_volume"])

        ts_str = latest.name.isoformat() if hasattr(latest.name, "isoformat") else str(latest.name)
        snapshot = IndicatorSnapshot(
            timestamp=ts_str,
            close=float(latest["close"]),
            high=float(latest["high"]),
            low=float(latest["low"]),
            volume=float(latest["volume"]),
            bb_upper=float(latest["bb_upper"]),
            bb_mid=float(latest["bb_mid"]),
            bb_lower=float(latest["bb_lower"]),
            rsi=float(latest["rsi"]),
            ema_200=float(latest["ema_200"]),
            atr=float(latest["atr"]),
            rel_volume=rel_vol,
            prev_rel_volume=prev_rel_vol,
        )
        ema9 = float(latest["ema_9"])
        ema21 = float(latest["ema_21"])
        prev_close = float(prev["close"])

        # Active Exit Logic when holding a position
        if has_open_position:
            if snapshot.rsi >= self.exit_rsi_overbought:
                return StrategyDecision(
                    symbol=sym,
                    action=SignalAction.EXIT,
                    reason=(
                        f"Overbought profit-take exit: RSI {snapshot.rsi:.1f} >= "
                        f"{self.exit_rsi_overbought:.1f}"
                    ),
                    snapshot=snapshot,
                    entry_price=snapshot.close,
                    atr=snapshot.atr,
                )
            if snapshot.close < ema21 and ema9 < ema21:
                return StrategyDecision(
                    symbol=sym,
                    action=SignalAction.EXIT,
                    reason=(
                        f"Short-term trend breakdown exit: close {snapshot.close:.2f} < "
                        f"EMA21 {ema21:.2f} (EMA9={ema9:.2f})"
                    ),
                    snapshot=snapshot,
                    entry_price=snapshot.close,
                    atr=snapshot.atr,
                )
            return StrategyDecision(
                symbol=sym,
                action=SignalAction.HOLD,
                reason=(
                    f"Holding active position: close={snapshot.close:.2f}, EMA9={ema9:.2f}, "
                    f"EMA21={ema21:.2f}, RSI={snapshot.rsi:.1f} (SL/TP active)"
                ),
                snapshot=snapshot,
            )

        if snapshot.atr <= 0:
            return StrategyDecision(sym, SignalAction.HOLD, "Entry rejected: ATR is non-positive", snapshot)

        is_uptrend = snapshot.close > snapshot.ema_200
        if not is_uptrend:
            return StrategyDecision(
                symbol=sym,
                action=SignalAction.HOLD,
                reason=(
                    f"Entry rejected: below EMA({self.ema_trend_window}) trend filter "
                    f"({snapshot.close:.2f} <= {snapshot.ema_200:.2f})"
                ),
                snapshot=snapshot,
            )

        # Trigger A: Uptrend Pullback Dip
        touched_lower_bb = snapshot.low <= snapshot.bb_lower or snapshot.close <= snapshot.bb_lower
        if touched_lower_bb and snapshot.rsi < self.rsi_oversold_threshold:
            return StrategyDecision(
                symbol=sym,
                action=SignalAction.BUY,
                reason=(
                    f"[PULLBACK] Uptrend dip: close={snapshot.close:.2f} <= BB_low={snapshot.bb_lower:.2f}, "
                    f"RSI={snapshot.rsi:.1f} < {self.rsi_oversold_threshold:.1f}, "
                    f"EMA{self.ema_trend_window}={snapshot.ema_200:.2f}"
                ),
                snapshot=snapshot,
                entry_price=snapshot.close,
                atr=snapshot.atr,
            )

        # Trigger B: Fast Momentum Continuation (EMA9 > EMA21, above BB mid, healthy RSI 50–68, rising bar)
        vol_ok = relax_volume_filter or (rel_vol >= self.min_relative_volume)
        momentum_ok = (
            ema9 > ema21
            and snapshot.close > snapshot.bb_mid
            and self.momentum_rsi_min <= snapshot.rsi <= self.momentum_rsi_max
            and snapshot.close > prev_close
            and vol_ok
        )
        if momentum_ok:
            return StrategyDecision(
                symbol=sym,
                action=SignalAction.BUY,
                reason=(
                    f"[MOMENTUM] Uptrend continuation: close={snapshot.close:.2f} > prev={prev_close:.2f}, "
                    f"EMA9={ema9:.2f} > EMA21={ema21:.2f} > EMA{self.ema_trend_window}={snapshot.ema_200:.2f}, "
                    f"RSI={snapshot.rsi:.1f} in [{self.momentum_rsi_min:.0f},{self.momentum_rsi_max:.0f}]"
                ),
                snapshot=snapshot,
                entry_price=snapshot.close,
                atr=snapshot.atr,
            )

        return StrategyDecision(
            symbol=sym,
            action=SignalAction.HOLD,
            reason=(
                f"In uptrend (>EMA{self.ema_trend_window} {snapshot.ema_200:.2f}) — waiting for "
                f"dip (<=BB_low {snapshot.bb_lower:.2f} & RSI<{self.rsi_oversold_threshold:.0f}) or "
                f"momentum impulse (EMA9={ema9:.2f}/EMA21={ema21:.2f}, RSI={snapshot.rsi:.1f}, prev={prev_close:.2f})"
            ),
            snapshot=snapshot,
        )


class MomentumTrendFollowStrategy(ActiveIntradayDualStrategy):
    """Pure Trend-Following Momentum Strategy (NO dip-guessing / NO catching falling knives).

    Entry (BUY):
      1. Macro uptrend: Close > EMA(100)
      2. Fast trend alignment & slope: EMA(9) > EMA(21) and EMA(9) rising
      3. Confirmed upward impulse: Close > EMA(9), Close > prev Close, bullish bar (Close >= Open)
      4. Healthy momentum strength: 52 <= RSI(14) <= 72
      5. Volume confirmation (relaxed during extended hours)

    Exit (EXIT):
      - Let winners run while trend holds; exit early ONLY on confirmed trend breakdown
        (Close < EMA(21) AND EMA(9) < EMA(21)), or via tight SL / big TP targets.
    """

    @property
    def name(self) -> str:
        return "PureMomentumTrend_5M"

    def evaluate(
        self,
        symbol: str,
        df: pd.DataFrame | None,
        has_open_position: bool = False,
        relax_volume_filter: bool = False,
    ) -> StrategyDecision:
        sym = symbol.upper()
        if df is None or df.empty or len(df) < self.min_bars_required:
            bar_count = 0 if df is None else len(df)
            return StrategyDecision(
                symbol=sym,
                action=SignalAction.HOLD,
                reason=(
                    f"Insufficient bars for {self.name}: {bar_count} < "
                    f"{self.min_bars_required} required"
                ),
            )

        enriched = self.compute_indicators(df)
        latest = enriched.iloc[-1]
        prev = enriched.iloc[-2]

        required_fields = ("bb_upper", "bb_mid", "bb_lower", "rsi", "ema_200", "atr", "ema_9", "ema_21")
        if any(pd.isna(latest[col]) for col in required_fields):
            return StrategyDecision(
                symbol=sym,
                action=SignalAction.HOLD,
                reason="Indicators warming up (NaN values on latest bar)",
            )

        rel_vol = 1.0 if pd.isna(latest["rel_volume"]) else float(latest["rel_volume"])
        prev_rel_vol = 1.0 if pd.isna(prev["rel_volume"]) else float(prev["rel_volume"])
        ema9 = float(latest["ema_9"])
        prev_ema9 = float(prev["ema_9"]) if not pd.isna(prev["ema_9"]) else ema9
        ema21 = float(latest["ema_21"])
        prev_close = float(prev["close"])
        open_px = float(latest["open"])

        snapshot = IndicatorSnapshot(
            timestamp=str(enriched.index[-1]),
            close=float(latest["close"]),
            high=float(latest["high"]),
            low=float(latest["low"]),
            volume=float(latest["volume"]),
            bb_upper=float(latest["bb_upper"]),
            bb_mid=float(latest["bb_mid"]),
            bb_lower=float(latest["bb_lower"]),
            rsi=float(latest["rsi"]),
            ema_200=float(latest["ema_200"]),
            atr=float(latest["atr"]),
            rel_volume=rel_vol,
            prev_rel_volume=prev_rel_vol,
        )

        # Exit logic: let momentum winners run; only exit early when trend breaks down
        if has_open_position:
            if snapshot.close < ema21 and ema9 < ema21:
                return StrategyDecision(
                    symbol=sym,
                    action=SignalAction.EXIT,
                    reason=(
                        f"Momentum breakdown exit: close={snapshot.close:.2f} < EMA21={ema21:.2f} "
                        f"and EMA9={ema9:.2f} < EMA21={ema21:.2f}"
                    ),
                    snapshot=snapshot,
                )
            return StrategyDecision(
                symbol=sym,
                action=SignalAction.HOLD,
                reason=(
                    f"Riding momentum trend: close={snapshot.close:.2f}, EMA9={ema9:.2f}, "
                    f"EMA21={ema21:.2f}, RSI={snapshot.rsi:.1f} (SL/TP active)"
                ),
                snapshot=snapshot,
            )

        if snapshot.atr <= 0:
            return StrategyDecision(sym, SignalAction.HOLD, "Entry rejected: ATR is non-positive", snapshot)

        if snapshot.close <= snapshot.ema_200:
            return StrategyDecision(
                symbol=sym,
                action=SignalAction.HOLD,
                reason=(
                    f"No uptrend: close={snapshot.close:.2f} <= EMA({self.ema_trend_window})={snapshot.ema_200:.2f}"
                ),
                snapshot=snapshot,
            )

        vol_ok = relax_volume_filter or (rel_vol >= self.min_relative_volume)
        rsi_ok = 52.0 <= snapshot.rsi <= 72.0
        trend_aligned = ema9 > ema21 and ema9 >= prev_ema9
        price_following = snapshot.close > ema9 and snapshot.close > prev_close and snapshot.close >= open_px

        if trend_aligned and price_following and rsi_ok and vol_ok:
            return StrategyDecision(
                symbol=sym,
                action=SignalAction.BUY,
                reason=(
                    f"[PURE MOMENTUM] Confirmed trend breakout: close={snapshot.close:.2f} > prev={prev_close:.2f} "
                    f"& EMA9={ema9:.2f} > EMA21={ema21:.2f} > EMA{self.ema_trend_window}={snapshot.ema_200:.2f}, "
                    f"RSI={snapshot.rsi:.1f}"
                ),
                snapshot=snapshot,
                entry_price=snapshot.close,
                atr=snapshot.atr,
            )

        return StrategyDecision(
            symbol=sym,
            action=SignalAction.HOLD,
            reason=(
                f"Waiting for confirmed momentum (close={snapshot.close:.2f}, EMA9={ema9:.2f}, "
                f"EMA21={ema21:.2f}, RSI={snapshot.rsi:.1f}, prev={prev_close:.2f})"
            ),
            snapshot=snapshot,
        )


def build_strategy(config: BotConfig) -> BaseStrategy:
    """Instantiate the configured strategy engine."""
    if config.strategy_mode == "momentum_only":
        return MomentumTrendFollowStrategy.from_config(config)
    if config.strategy_mode == "active_dual":
        return ActiveIntradayDualStrategy.from_config(config)
    return MomentumVolatilityReversionStrategy.from_config(config)

