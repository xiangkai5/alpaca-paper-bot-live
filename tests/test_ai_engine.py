"""Unit and integration tests for the Hybrid AI Gatekeeper (Local ML + LLM News + Dynamic Sizing)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from ai_engine import (
    HybridAIGatekeeper,
    LLMNewsAnalyzer,
    LocalMLModel,
    NewsSentimentResult,
    build_triple_barrier_labels,
    extract_ml_features,
)
from config import BotConfig
from risk_manager import RiskManager
from state_store import DailyState, StateStore


def _make_synthetic_ohlcv(n: int = 240, seed: int = 42, drift: float = 0.0005) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-11-01 09:30", periods=n, freq="5min", tz="UTC")
    rets = rng.normal(drift, 0.004, size=n)
    closes = 100.0 * np.exp(np.cumsum(rets))
    opens = np.roll(closes, 1)
    opens[0] = closes[0]
    spread = np.abs(rng.normal(0.003, 0.0015, size=n)) * closes
    highs = np.maximum(opens, closes) + spread
    lows = np.minimum(opens, closes) - spread
    vols = rng.integers(50_000, 300_000, size=n).astype(float)
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols},
        index=idx,
    )


def test_local_ml_train_persist_and_predict(tmp_path: Path) -> None:
    model_path = tmp_path / "ai_model.joblib"
    bars = {
        "NVDA": _make_synthetic_ohlcv(260, seed=1, drift=0.0004),
        "AAPL": _make_synthetic_ohlcv(260, seed=2, drift=-0.0002),
    }

    ml = LocalMLModel(model_path=model_path, ema_window=50, retrain_hours=6.0)
    assert ml.needs_retraining() is True

    meta = ml.train(bars)
    assert meta.ready is True
    assert meta.samples_total >= 200
    assert meta.symbols_used == 2
    assert 0.0 <= meta.val_accuracy <= 1.0
    assert 0.0 <= meta.val_auc <= 1.0
    assert model_path.exists()

    prob = ml.predict_probability(bars["NVDA"])
    assert prob is not None
    assert 0.0 <= prob <= 1.0

    # Reload from disk without retraining
    ml2 = LocalMLModel(model_path=model_path, ema_window=50, retrain_hours=6.0)
    assert ml2.metadata.ready is True
    assert ml2.needs_retraining() is False
    prob2 = ml2.predict_probability(bars["NVDA"])
    assert prob2 is not None
    assert abs(prob - prob2) < 1e-6


def test_extract_features_and_triple_barrier_labels() -> None:
    df = _make_synthetic_ohlcv(150, seed=7)
    feats = extract_ml_features(df, ema_window=50)
    labels = build_triple_barrier_labels(df, feats["__atr"], horizon=12)
    assert len(feats) == len(df)
    assert labels.notna().sum() > 80
    assert set(labels.dropna().unique()).issubset({0.0, 1.0})


def test_llm_news_analyzer_gemini_and_caching(tmp_path: Path) -> None:
    cfg = BotConfig(
        alpaca_api_key="test_key",
        alpaca_secret_key="test_secret",
        ai_enabled=True,
        gemini_api_key="fake_gemini_key",
        ai_model_path=tmp_path / "ai_model.joblib",
        ai_news_cache_seconds=900,
    )
    mock_http = MagicMock()

    news_resp = MagicMock()
    news_resp.status_code = 200
    news_resp.json.return_value = {
        "news": [
            {
                "headline": "NVDA announces SEC probe and slashes guidance",
                "summary": "Shares plunge after guidance cut.",
                "created_at": "2026-12-16T06:00:00Z",
            }
        ]
    }

    gemini_resp = MagicMock()
    gemini_resp.status_code = 200
    gemini_resp.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": '{"sentiment_score": -0.82, "confidence": 0.91, "veto": true, "summary": "Major SEC probe and guidance cut."}'
                }
            }
        ]
    }
    mock_http.get.return_value = news_resp
    mock_http.post.return_value = gemini_resp

    analyzer = LLMNewsAnalyzer(cfg, http_session=mock_http)
    assert analyzer.active_provider == ("gemini", "gemini-2.5-flash")

    res1 = analyzer.analyze("NVDA", strategy_reason="Pullback BUY")
    assert res1.provider == "gemini"
    assert res1.veto is True
    assert res1.sentiment_score == -0.82
    assert res1.cached is False
    assert mock_http.post.call_count == 1

    # Second call within TTL must hit cache (0 extra LLM calls)
    res2 = analyzer.analyze("NVDA", strategy_reason="Pullback BUY")
    assert res2.cached is True
    assert res2.veto is True
    assert mock_http.post.call_count == 1


def test_llm_news_analyzer_lexicon_fallback_without_api_key(tmp_path: Path) -> None:
    cfg = BotConfig(
        alpaca_api_key="test_key",
        alpaca_secret_key="test_secret",
        ai_enabled=True,
        ai_model_path=tmp_path / "ai_model.joblib",
    )
    mock_http = MagicMock()
    news_resp = MagicMock()
    news_resp.status_code = 200
    news_resp.json.return_value = {
        "news": [
            {
                "headline": "AAPL beats earnings and raises guidance on strong growth",
                "summary": "Analysts upgrade shares after record quarter.",
                "created_at": "2026-12-16T06:00:00Z",
            }
        ]
    }
    mock_http.get.return_value = news_resp

    analyzer = LLMNewsAnalyzer(cfg, http_session=mock_http)
    assert analyzer.active_provider[0] == "lexicon_fallback"
    res = analyzer.analyze("AAPL")
    assert res.provider == "lexicon_fallback"
    assert res.sentiment_score > 0.2
    assert res.veto is False


def test_hybrid_gatekeeper_approve_veto_and_dynamic_sizing(tmp_path: Path) -> None:
    cfg = BotConfig(
        ai_enabled=True,
        ai_ml_min_confidence=0.48,
        ai_min_combined_score=0.50,
        ai_min_size_multiplier=0.50,
        ai_max_size_multiplier=1.35,
        ai_model_path=tmp_path / "ai_model.joblib",
    )
    mock_ml = MagicMock()
    mock_ml.metadata = LocalMLModel(tmp_path / "unused.joblib").metadata
    mock_news = MagicMock()
    mock_news.active_provider = ("gemini", "gemini-2.5-flash")

    gate = HybridAIGatekeeper(cfg, ml_model=mock_ml, news_analyzer=mock_news)

    # Case 1: Strong ML + Bullish News -> Approved with size boost > 1.0x
    mock_ml.predict_probability.return_value = 0.78
    mock_news.analyze.return_value = NewsSentimentResult(
        symbol="NVDA",
        provider="gemini",
        model="gemini-2.5-flash",
        sentiment_score=0.65,
        confidence=0.85,
        veto=False,
        summary="Strong earnings beat and AI demand.",
        headlines=("NVDA beats earnings",),
    )
    dec_ok = gate.evaluate_buy("NVDA", df=None)
    assert dec_ok.approved is True
    assert dec_ok.size_multiplier > 1.10
    assert dec_ok.size_multiplier <= 1.35

    # Case 2: Strong ML + Vetoed Bad News -> VETOED
    mock_news.analyze.return_value = NewsSentimentResult(
        symbol="TSLA",
        provider="gemini",
        model="gemini-2.5-flash",
        sentiment_score=-0.70,
        confidence=0.90,
        veto=True,
        summary="Recall and guidance cut.",
        headlines=("TSLA cuts guidance",),
    )
    dec_veto = gate.evaluate_buy("TSLA", df=None)
    assert dec_veto.approved is False
    assert dec_veto.size_multiplier == 0.0

    # Case 3: Weak ML + Neutral News -> VETOED
    mock_ml.predict_probability.return_value = 0.32
    mock_news.analyze.return_value = NewsSentimentResult(
        symbol="AMD",
        provider="no_news",
        model="none",
        sentiment_score=0.0,
        confidence=0.3,
        veto=False,
        summary="No news.",
    )
    dec_low_ml = gate.evaluate_buy("AMD", df=None)
    assert dec_low_ml.approved is False

    status = gate.get_status_payload()
    assert status["stats"]["approvals"] == 1
    assert status["stats"]["vetoes"] == 2
    assert len(status["recent_decisions"]) == 3


def test_risk_manager_respects_ai_size_multiplier_and_hard_cap(tmp_path: Path) -> None:
    cfg = BotConfig(
        risk_per_trade_pct=0.01,
        max_position_pct=0.10,
        state_db_path=tmp_path / "state.db",
    )
    store = StateStore(cfg.state_db_path)
    rm = RiskManager(cfg, store)
    daily = DailyState(
        trading_date="2026-12-16",
        starting_equity=100_000.0,
        current_equity=100_000.0,
        realized_pnl=0.0,
        unrealized_pnl=0.0,
        circuit_breaker_triggered=False,
        halted_reason="",
        updated_at="2026-12-16T06:00:00Z",
    )

    base = rm.validate_new_entry("NVDA", 100.0, 10.0, 100_000.0, 100_000.0, [], [], daily, size_multiplier=1.0)
    boosted = rm.validate_new_entry("NVDA", 100.0, 10.0, 100_000.0, 100_000.0, [], [], daily, size_multiplier=1.35)
    reduced = rm.validate_new_entry("NVDA", 100.0, 10.0, 100_000.0, 100_000.0, [], [], daily, size_multiplier=0.50)

    assert base.approved and base.trade_plan is not None
    assert boosted.approved and boosted.trade_plan is not None
    assert reduced.approved and reduced.trade_plan is not None
    assert reduced.trade_plan.qty < base.trade_plan.qty < boosted.trade_plan.qty
    # Hard 10% allocation cap still holds even when AI boosts sizing
    assert boosted.trade_plan.allocation_pct <= 0.10


def test_inverse_etf_maps_to_underlying_news_and_inverts_sentiment(tmp_path: Path) -> None:
    cfg = BotConfig(
        alpaca_api_key="test_key",
        alpaca_secret_key="test_secret",
        ai_enabled=True,
        ai_model_path=tmp_path / "ai_model.joblib",
    )
    mock_http = MagicMock()
    news_resp = MagicMock()
    news_resp.status_code = 200
    news_resp.json.return_value = {
        "news": [
            {
                "headline": "NVDA plunges after SEC probe and guidance cut",
                "summary": "Shares crash on investigation.",
                "created_at": "2026-12-16T06:00:00Z",
            }
        ]
    }
    mock_http.get.return_value = news_resp

    analyzer = LLMNewsAnalyzer(cfg, http_session=mock_http)
    res = analyzer.analyze("NVD")
    # Must query underlying NVDA news
    assert mock_http.get.call_args.kwargs["params"]["symbols"] == "NVDA"
    # Bad news for NVDA must be BULLISH (+) for inverse ETF NVD
    assert res.sentiment_score > 0.3
    assert res.veto is False

