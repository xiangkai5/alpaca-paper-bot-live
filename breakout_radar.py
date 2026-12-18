"""Market-Wide Breaking News & Early High-Volume Breakout Radar.

Discovers candidates across the ENTIRE US stock market via:
  1. Alpaca Market-Wide News API (`GET /v1beta1/news?limit=50&sort=desc`, no symbol filter)
  2. Alpaca Stock Screener (`most-actives` & `movers` gainers)

Evaluates 5-minute OHLCV bars for EARLY high-volume breakouts:
  - Price >= $5.00 (no penny stock junk)
  - Sudden volume surge (>= 2.2x 20-bar average, or >= 1.8x when backed by breaking news)
  - Fresh price breakout above recent 15-bar resistance high (or upper Bollinger Band)
  - Bullish green candle (`close > open`) + fast trend (`EMA9 > EMA21`)
  - Early stage (not already exhausted: `52 <= RSI <= 78` and breakout <= 5% above resistance)

Outputs structured `BreakoutSuggestion` objects with exact Suggested Buy Price,
Stop/Target levels, Volume Surge ratio, and News/AI Catalyst summary so the bot
can track live simulated profit ("if I really bought it") against current market price.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping

import numpy as np
import pandas as pd
import requests
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator
from ta.volatility import AverageTrueRange, BollingerBands

from config import BotConfig

ALPACA_NEWS_URL = "https://data.alpaca.markets/v1beta1/news"
ALPACA_MOST_ACTIVES_URL = "https://data.alpaca.markets/v1beta1/screener/stocks/most-actives"
ALPACA_MOVERS_URL = "https://data.alpaca.markets/v1beta1/screener/stocks/movers"


@dataclass(frozen=True)
class MarketNewsCandidate:
    """Breaking news item attached to a US stock ticker."""

    symbol: str
    headline: str
    summary: str
    created_at: str
    source: str = "alpaca_news"


@dataclass(frozen=True)
class BreakoutSuggestion:
    """Early high-volume breakout suggestion with Suggested Buy Price & catalyst."""

    symbol: str
    detected_at: str
    suggested_buy_price: float
    stop_loss: float
    take_profit: float
    atr: float
    volume_ratio: float
    rsi: float
    breakout_pct: float
    resistance_level: float
    signal_score: float  # 0 to 100
    catalyst_headline: str
    ai_summary: str
    sentiment_score: float | None
    source_tag: str  # "NEWS+VOLUME" or "VOLUME_BREAKOUT"


def _is_clean_us_ticker(sym: str) -> bool:
    s = sym.strip().upper()
    if not s or not s.isalpha() or len(s) > 4:
        return False
    return True


def fetch_market_wide_news_candidates(
    config: BotConfig,
    limit: int = 50,
    logger: logging.Logger | None = None,
    http_session: requests.Session | None = None,
) -> dict[str, list[MarketNewsCandidate]]:
    """Fetch breaking news across the ENTIRE US stock market (no symbol filter)."""
    log = logger or logging.getLogger("alpaca_bot.radar")
    if not config.alpaca_api_key or not config.alpaca_secret_key:
        return {}
    sess = http_session or requests.Session()
    headers = {
        "APCA-API-KEY-ID": config.alpaca_api_key,
        "APCA-API-SECRET-KEY": config.alpaca_secret_key,
    }
    by_symbol: dict[str, list[MarketNewsCandidate]] = {}
    try:
        resp = sess.get(
            ALPACA_NEWS_URL,
            params={"limit": min(50, max(10, limit)), "sort": "desc"},
            headers=headers,
            timeout=8,
        )
        if resp.status_code != 200:
            log.debug("Market-wide Alpaca News returned HTTP %s", resp.status_code)
            return {}
        items = resp.json().get("news") or []
        for item in items:
            headline = str(item.get("headline") or "").strip()
            if not headline:
                continue
            summary = str(item.get("summary") or "").strip()[:200]
            created_at = str(item.get("created_at") or "").strip()
            symbols = item.get("symbols") or []
            for raw_sym in symbols:
                sym = str(raw_sym).strip().upper()
                if not _is_clean_us_ticker(sym):
                    continue
                by_symbol.setdefault(sym, []).append(
                    MarketNewsCandidate(
                        symbol=sym,
                        headline=headline,
                        summary=summary,
                        created_at=created_at,
                    )
                )
    except Exception as exc:
        log.debug("Market-wide news scan error: %s", exc)
    return by_symbol


def fetch_market_wide_movers(
    config: BotConfig,
    top: int = 20,
    min_price: float = 5.0,
    logger: logging.Logger | None = None,
    http_session: requests.Session | None = None,
) -> list[str]:
    """Discover top active & top gaining US stocks across the entire market."""
    log = logger or logging.getLogger("alpaca_bot.radar")
    if not config.alpaca_api_key or not config.alpaca_secret_key:
        return []
    sess = http_session or requests.Session()
    headers = {
        "APCA-API-KEY-ID": config.alpaca_api_key,
        "APCA-API-SECRET-KEY": config.alpaca_secret_key,
    }
    discovered: list[str] = []
    seen: set[str] = set()
    for url, key in ((ALPACA_MOVERS_URL, "gainers"), (ALPACA_MOST_ACTIVES_URL, "most_actives")):
        try:
            resp = sess.get(url, params={"top": top}, headers=headers, timeout=8)
            if resp.status_code != 200:
                continue
            for item in resp.json().get(key) or []:
                sym = str(item.get("symbol") or "").strip().upper()
                price = float(item.get("price") or 0.0)
                if not _is_clean_us_ticker(sym) or sym in seen:
                    continue
                if price > 0 and price < min_price:
                    continue
                seen.add(sym)
                discovered.append(sym)
        except Exception as exc:
            log.debug("Market mover scan error (%s): %s", key, exc)
    return discovered[:top]


def detect_early_volume_breakout(
    symbol: str,
    df: pd.DataFrame | None,
    news_items: list[MarketNewsCandidate] | None = None,
    min_price: float = 5.0,
    min_vol_spike: float = 2.2,
    news_vol_spike: float = 1.8,
    atr_stop_mult: float = 1.5,
    atr_tp_mult: float = 3.5,
    relax_volume: bool = False,
) -> BreakoutSuggestion | None:
    """Detect an early high-volume breakout on 5-minute bars.

    Returns a `BreakoutSuggestion` if the latest bar shows:
      1. Price >= min_price ($5+)
      2. Sudden volume surge (>= min_vol_spike, or >= news_vol_spike with breaking news)
      3. Breakout above recent 15-bar resistance high (or upper Bollinger Band)
      4. Bullish green bar (close > open) & fast uptrend (EMA9 > EMA21)
      5. Early stage (52 <= RSI <= 78 and within 5% of breakout level)
    """
    sym = symbol.upper()
    if df is None or len(df) < 30:
        return None

    close = df["close"].astype(float)
    open_ = df["open"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    volume = df["volume"].astype(float).clip(lower=0.0)

    latest_close = float(close.iloc[-1])
    latest_open = float(open_.iloc[-1])
    prev_close = float(close.iloc[-2])

    if latest_close < min_price or latest_close <= latest_open or latest_close <= prev_close:
        return None

    # Volume surge vs prior 20 bars (excluding the current spike bar so baseline is clean)
    vol_window = volume.iloc[-21:-1]
    avg_vol = float(vol_window.mean()) if len(vol_window) >= 5 else 0.0
    latest_vol = float(volume.iloc[-1])
    if avg_vol <= 0:
        vol_ratio = 1.0
    else:
        vol_ratio = latest_vol / avg_vol

    has_news = bool(news_items)
    req_vol = news_vol_spike if has_news else min_vol_spike
    if relax_volume:
        req_vol = max(1.2, req_vol * 0.65)
    if vol_ratio < req_vol:
        return None

    # Resistance breakout: prior 15-bar high (excluding latest bar)
    resistance = float(high.iloc[-16:-1].max())
    if resistance <= 0:
        return None

    bb = BollingerBands(close=close, window=20, window_dev=2.0, fillna=False)
    bb_upper = float(bb.bollinger_hband().iloc[-1])
    if np.isnan(bb_upper):
        return None

    broke_resistance = latest_close >= resistance * 0.999
    broke_bb = latest_close > bb_upper
    if not (broke_resistance or broke_bb):
        return None

    # Early breakout check: don't chase if already >5% above 15-bar resistance
    breakout_pct = ((latest_close - resistance) / resistance) * 100.0
    if breakout_pct > 5.0:
        return None

    ema9 = float(EMAIndicator(close=close, window=9, fillna=False).ema_indicator().iloc[-1])
    ema21 = float(EMAIndicator(close=close, window=21, fillna=False).ema_indicator().iloc[-1])
    rsi = float(RSIIndicator(close=close, window=14, fillna=False).rsi().iloc[-1])
    atr = float(AverageTrueRange(high=high, low=low, close=close, window=14, fillna=False).average_true_range().iloc[-1])

    if any(np.isnan(v) for v in (ema9, ema21, rsi, atr)) or atr <= 0:
        return None

    if ema9 <= ema21 or latest_close <= ema9:
        return None
    if not (52.0 <= rsi <= 78.0):
        return None

    stop_loss = max(0.01, round(latest_close - atr_stop_mult * atr, 2))
    take_profit = round(latest_close + atr_tp_mult * atr, 2)

    # Composite Breakout Score (0..100)
    vol_pts = min(45.0, (vol_ratio / 5.0) * 45.0)
    news_pts = 25.0 if has_news else 5.0
    trend_pts = 15.0 if (broke_resistance and broke_bb) else 10.0
    rsi_pts = 15.0 if (56.0 <= rsi <= 68.0) else 8.0
    score = round(min(100.0, vol_pts + news_pts + trend_pts + rsi_pts), 1)

    headline = news_items[0].headline[:140] if has_news else ""
    source_tag = "NEWS+VOLUME" if has_news else "VOLUME_BREAKOUT"
    summary = (
        f"Early breakout +{max(0.0, breakout_pct):.2f}% above ${resistance:.2f} "
        f"on {vol_ratio:.1f}x volume surge (RSI {rsi:.0f})"
    )

    return BreakoutSuggestion(
        symbol=sym,
        detected_at=datetime.now(timezone.utc).isoformat(),
        suggested_buy_price=round(latest_close, 2),
        stop_loss=stop_loss,
        take_profit=take_profit,
        atr=round(atr, 4),
        volume_ratio=round(vol_ratio, 2),
        rsi=round(rsi, 1),
        breakout_pct=round(breakout_pct, 2),
        resistance_level=round(resistance, 2),
        signal_score=score,
        catalyst_headline=headline,
        ai_summary=summary,
        sentiment_score=None,
        source_tag=source_tag,
    )
