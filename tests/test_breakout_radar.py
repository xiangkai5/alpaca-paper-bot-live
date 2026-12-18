"""Tests for the Market-Wide News & Early High-Volume Breakout Radar and live profit tracker."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from breakout_radar import MarketNewsCandidate, detect_early_volume_breakout
from state_store import StateStore


def _make_breakout_bars(
    base_price: float = 50.0,
    spike_vol_mult: float = 4.0,
    breakout_jump_pct: float = 0.015,
) -> pd.DataFrame:
    n = 45
    idx = pd.date_range("2026-12-17 14:30", periods=n, freq="5min", tz="UTC")
    # Realistic sideways consolidation (oscillating around base_price) then sudden breakout on last bar
    osc = np.array([(-1) ** i * 0.002 for i in range(n - 1)])
    drift = np.linspace(-0.004, 0.001, n - 1)
    closes = base_price * (1.0 + drift + osc)
    closes = np.append(closes, base_price * (1.0 + breakout_jump_pct))
    opens = np.roll(closes, 1)
    opens[0] = closes[0]
    opens[-1] = base_price * 1.001
    highs = np.maximum(opens, closes) + base_price * 0.0015
    lows = np.minimum(opens, closes) - base_price * 0.0015
    vols = np.full(n, 100_000.0)
    vols[-1] = 100_000.0 * spike_vol_mult
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols},
        index=idx,
    )


def test_detect_early_volume_breakout_triggers_with_news_catalyst() -> None:
    df = _make_breakout_bars(base_price=80.0, spike_vol_mult=3.8, breakout_jump_pct=0.018)
    news = [
        MarketNewsCandidate(
            symbol="NVDA",
            headline="NVDA wins major cloud AI cluster deal",
            summary="Hyperscaler expands order book.",
            created_at="2026-12-18T01:00:00Z",
        )
    ]
    sig = detect_early_volume_breakout("NVDA", df, news_items=news, min_price=5.0)
    assert sig is not None
    assert sig.symbol == "NVDA"
    assert sig.source_tag == "NEWS+VOLUME"
    assert sig.volume_ratio >= 3.5
    assert sig.suggested_buy_price == pytest.approx(float(df["close"].iloc[-1]), abs=0.02)
    assert sig.stop_loss < sig.suggested_buy_price < sig.take_profit
    assert "NVDA wins" in sig.catalyst_headline


def test_detect_early_volume_breakout_rejects_penny_and_low_volume() -> None:
    penny_df = _make_breakout_bars(base_price=1.20, spike_vol_mult=4.0)
    assert detect_early_volume_breakout("JUNK", penny_df, min_price=5.0) is None

    low_vol_df = _make_breakout_bars(base_price=50.0, spike_vol_mult=1.1)
    assert detect_early_volume_breakout("SLOW", low_vol_df, min_price=5.0) is None


def test_state_store_breakout_signal_tracks_live_profit_and_hit_target(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "radar.db")
    sig_id = store.record_breakout_signal(
        symbol="PLTR",
        suggested_buy_price=100.00,
        stop_loss=97.00,
        take_profit=106.00,
        volume_ratio=3.6,
        rsi=63.0,
        breakout_pct=1.4,
        signal_score=84.0,
        source_tag="NEWS+VOLUME",
        catalyst_headline="PLTR signs defense AI contract",
        ai_summary="Strong government AI catalyst on 3.6x volume.",
        sim_invested=1000.0,
    )
    assert sig_id > 0
    assert store.has_recent_breakout_signal("PLTR") is True

    # Price rises +4% -> TRACKING with +$40.00 simulated profit
    store.update_breakout_signal_prices({"PLTR": 104.00})
    sigs = store.get_breakout_signals()
    assert len(sigs) == 1
    assert sigs[0]["current_price"] == pytest.approx(104.0)
    assert sigs[0]["peak_price"] == pytest.approx(104.0)
    assert sigs[0]["sim_pnl_usd"] == pytest.approx(40.0)
    assert sigs[0]["sim_pnl_pct"] == pytest.approx(4.0)
    assert sigs[0]["status"] == "TRACKING"

    # Price hits take-profit $107.00 -> HIT_TARGET with +$70.00 profit
    store.update_breakout_signal_prices({"PLTR": 107.00})
    summary = store.get_breakout_signal_summary()
    assert summary["hit_target_count"] == 1
    assert summary["green_rate_pct"] == pytest.approx(100.0)
    assert summary["total_sim_pnl_usd"] == pytest.approx(70.0)
