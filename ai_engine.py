"""Hybrid AI Gatekeeper: Calibrated LightGBM+HGB+LogReg Ensemble + Inverse-Aware Gemini News Gate.

Architecture:
1. LocalMLModel (0 API tokens):
   - Extracts 22 strictly causal features per bar: multi-horizon returns (1/3/6/12/24),
     RSI(14) & delta, Bollinger position & width, EMA distance, ATR%, volatility regime,
     relative volume, candle microstructure, cyclical time-of-day (sin/cos), inverse-ETF
     flag, and live SPY/QQQ market-regime & relative-strength features.
   - Uses strategy-aligned triple-barrier meta-labeling (3.0x ATR take-profit vs
     2.0x ATR stop-loss over a 24-bar horizon) with 3x sample weights on near-active
     strategy setups so tree splits focus on real entry candidates.
   - Trains a diverse blended ensemble (LightGBM + HistGradientBoosting + scaled
     LogisticRegression) evaluated on a chronological 80/20 walk-forward split with
     Platt probability calibration on out-of-sample logits.
   - Persists to `ai_model.joblib` and auto-retrains periodically.

2. LLMNewsAnalyzer (triggered ONLY when a BUY signal fires):
   - Maps inverse ETFs to their underlying tickers (`NVD->NVDA`, `SQQQ->QQQ`,
     `TSLQ->TSLA`, `SPXS->SPY`, etc.) so Alpaca News returns real headlines and
     explicitly instructs Gemini/OpenAI that bearish underlying news is BULLISH for
     an inverse ETF (and bullish underlying news is BEARISH / veto risk).
   - Passes live SPY/QQQ macro regime context into `gemini-2.5-flash` (or OpenAI
     `gpt-4o-mini`) via Bearer auth with 15-minute per-ticker TTL caching.
   - Falls back cleanly to an inverse-aware financial headline lexicon when no LLM
     API key is configured.

3. HybridAIGatekeeper:
   - Combines calibrated ML probability + inverse-aware LLM news sentiment into a
     unified confidence score.
   - Approves or vetoes BUY entries and outputs a dynamic position-size multiplier
     (0.50x to 1.35x) that strictly respects RiskManager's hard 10% allocation cap.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
import warnings
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator
from ta.volatility import AverageTrueRange, BollingerBands

try:
    from lightgbm import LGBMClassifier

    HAS_LIGHTGBM = True
except Exception:  # pragma: no cover - optional fallback if lightgbm unavailable
    LGBMClassifier = None
    HAS_LIGHTGBM = False

from config import BotConfig
from strategy import IndicatorSnapshot

ALPACA_NEWS_URL = "https://data.alpaca.markets/v1beta1/news"
GEMINI_OPENAI_COMPAT_URL = (
    "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
)
OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"

# Inverse ETF -> Underlying ticker for news fetching & sentiment inversion
INVERSE_ETF_UNDERLYING: dict[str, str] = {
    "SQQQ": "QQQ",
    "PSQ": "QQQ",
    "SH": "SPY",
    "SPXS": "SPY",
    "SPXU": "SPY",
    "SOXS": "SOXL",
    "SDOW": "SPY",
    "TSLQ": "TSLA",
    "TSLZ": "TSLA",
    "NVD": "NVDA",
    "NVDS": "NVDA",
}

ML_FEATURE_COLUMNS: tuple[str, ...] = (
    "ret_1",
    "ret_3",
    "ret_6",
    "ret_12",
    "ret_24",
    "rsi_14",
    "rsi_delta",
    "bb_pos",
    "bb_width",
    "ema_dist",
    "atr_pct",
    "vol_regime",
    "rel_vol",
    "candle_body",
    "upper_wick",
    "lower_wick",
    "spy_ret_6",
    "qqq_ret_6",
    "rel_strength_qqq",
    "tod_sin",
    "tod_cos",
    "is_inverse_etf",
)

# Financial headline lexicon for zero-token fallback when no LLM key is configured
_BULLISH_TERMS: dict[str, float] = {
    "beat": 0.45,
    "beats": 0.45,
    "surge": 0.45,
    "surges": 0.45,
    "rally": 0.40,
    "rallies": 0.40,
    "upgrade": 0.45,
    "upgraded": 0.45,
    "outperform": 0.40,
    "record": 0.30,
    "strong": 0.30,
    "growth": 0.25,
    "bullish": 0.40,
    "raises guidance": 0.55,
    "raised guidance": 0.55,
    "partnership": 0.25,
    "buyback": 0.30,
    "breakout": 0.30,
    "soars": 0.45,
    "jumps": 0.35,
    "profit": 0.20,
}

_BEARISH_TERMS: dict[str, float] = {
    "miss": -0.45,
    "misses": -0.45,
    "missed": -0.45,
    "plunge": -0.55,
    "plunges": -0.55,
    "crash": -0.60,
    "downgrade": -0.45,
    "downgraded": -0.45,
    "lawsuit": -0.40,
    "sec probe": -0.65,
    "investigation": -0.45,
    "subpoena": -0.55,
    "cuts guidance": -0.60,
    "cut guidance": -0.60,
    "lowered guidance": -0.60,
    "warning": -0.40,
    "recall": -0.45,
    "bankruptcy": -0.85,
    "fraud": -0.80,
    "offering": -0.35,
    "dilution": -0.45,
    "slump": -0.40,
    "tumbles": -0.45,
    "drops": -0.30,
    "falls": -0.25,
    "bearish": -0.40,
    "layoffs": -0.25,
    "tariff": -0.30,
    "ban": -0.40,
    "sanction": -0.45,
}


@dataclass(frozen=True)
class MLModelMetadata:
    """Training summary & out-of-sample validation stats for the local ML ensemble."""

    trained_at: str = ""
    samples_total: int = 0
    symbols_used: int = 0
    positive_rate: float = 0.0
    val_accuracy: float = 0.0
    val_auc: float = 0.5
    feature_count: int = len(ML_FEATURE_COLUMNS)
    model_type: str = (
        "LGBM+HGB+LogReg Calibrated Ensemble"
        if HAS_LIGHTGBM
        else "HGB+LogReg Calibrated Ensemble"
    )
    ready: bool = False


@dataclass(frozen=True)
class NewsSentimentResult:
    """Structured output from the LLM (or lexicon fallback) news gate."""

    symbol: str
    provider: str  # "gemini", "openai", "lexicon_fallback", "no_news", "disabled"
    model: str
    sentiment_score: float  # -1.0 (very bearish) to +1.0 (very bullish) FOR THE TRADED TICKER
    confidence: float  # 0.0 to 1.0
    veto: bool
    summary: str
    headlines: tuple[str, ...] = ()
    cached: bool = False
    timestamp: str = ""


@dataclass(frozen=True)
class AIDecision:
    """Final Hybrid AI gatekeeper verdict for a candidate BUY entry."""

    symbol: str
    approved: bool
    size_multiplier: float
    ml_probability: float | None
    sentiment_score: float | None
    combined_score: float
    llm_provider: str
    llm_model: str
    headlines_count: int
    reason: str
    news_summary: str = ""
    timestamp: str = ""

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "symbol": self.symbol,
            "approved": self.approved,
            "verdict": "APPROVED" if self.approved else "VETOED",
            "size_multiplier": round(self.size_multiplier, 2),
            "ml_probability": round(self.ml_probability, 4) if self.ml_probability is not None else None,
            "sentiment_score": round(self.sentiment_score, 3) if self.sentiment_score is not None else None,
            "combined_score": round(self.combined_score, 4),
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model,
            "headlines_count": self.headlines_count,
            "reason": self.reason,
            "news_summary": self.news_summary,
        }


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _align_benchmark_return(
    target_index: pd.Index,
    bench_df: pd.DataFrame | None,
    periods: int = 6,
) -> pd.Series:
    """Align a benchmark's rolling return onto `target_index` without lookahead (ffill only)."""
    if bench_df is None or bench_df.empty or "close" not in bench_df.columns:
        return pd.Series(0.0, index=target_index, dtype=float)
    try:
        bench_ret = bench_df["close"].astype(float).pct_change(periods)
        aligned = bench_ret.reindex(target_index, method="ffill").fillna(0.0)
        return aligned.clip(-0.15, 0.15)
    except Exception:
        return pd.Series(0.0, index=target_index, dtype=float)


def compute_macro_regime_summary(
    bars_by_symbol: Mapping[str, pd.DataFrame | None] | None,
) -> str:
    """Build a concise live SPY/QQQ macro regime string for the LLM prompt."""
    if not bars_by_symbol:
        return "Macro regime unavailable."
    parts: list[str] = []
    for idx_sym in ("SPY", "QQQ"):
        df = bars_by_symbol.get(idx_sym)
        if df is None or len(df) < 13:
            continue
        closes = df["close"].astype(float)
        r30m = (closes.iloc[-1] / closes.iloc[-7] - 1.0) * 100.0 if len(closes) >= 7 else 0.0
        r1h = (closes.iloc[-1] / closes.iloc[-13] - 1.0) * 100.0
        parts.append(f"{idx_sym} 30m={r30m:+.2f}% 1h={r1h:+.2f}%")
    return ", ".join(parts) if parts else "Macro regime unavailable."


def extract_ml_features(
    df: pd.DataFrame,
    ema_window: int = 100,
    symbol: str = "",
    spy_df: pd.DataFrame | None = None,
    qqq_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute 22 strictly causal technical, regime, session & microstructure features."""
    if df is None or df.empty:
        return pd.DataFrame(columns=list(ML_FEATURE_COLUMNS))

    data = df.copy()
    close = data["close"].astype(float)
    open_ = data["open"].astype(float)
    high = data["high"].astype(float)
    low = data["low"].astype(float)
    volume = data["volume"].astype(float).clip(lower=0.0)

    # Multi-horizon returns
    ret_1 = close.pct_change(1)
    ret_3 = close.pct_change(3)
    ret_6 = close.pct_change(6)
    ret_12 = close.pct_change(12)
    ret_24 = close.pct_change(24)

    # Momentum & volatility indicators
    rsi = RSIIndicator(close=close, window=14, fillna=False).rsi()
    rsi_delta = rsi.diff(3)

    bb = BollingerBands(close=close, window=20, window_dev=2.0, fillna=False)
    bb_upper = bb.bollinger_hband()
    bb_lower = bb.bollinger_lband()
    bb_mid = bb.bollinger_mavg()
    bb_span = (bb_upper - bb_lower).replace(0.0, np.nan)
    bb_pos = (close - bb_lower) / bb_span
    bb_width = bb_span / bb_mid.replace(0.0, np.nan)

    eff_ema_win = min(max(20, ema_window), max(20, len(data) // 2))
    ema = EMAIndicator(close=close, window=eff_ema_win, fillna=False).ema_indicator()
    ema_dist = (close - ema) / ema.replace(0.0, np.nan)

    atr = AverageTrueRange(high=high, low=low, close=close, window=14, fillna=False).average_true_range()
    atr_pct = atr / close.replace(0.0, np.nan)
    atr_baseline = atr_pct.rolling(window=48, min_periods=10).mean().replace(0.0, np.nan)
    vol_regime = (atr_pct / atr_baseline).fillna(1.0).clip(0.2, 5.0)

    avg_vol = volume.rolling(window=20, min_periods=5).mean().replace(0.0, np.nan)
    rel_vol = (volume / avg_vol).clip(upper=10.0)

    # Candle microstructure
    bar_range = (high - low).replace(0.0, np.nan)
    candle_body = (close - open_) / bar_range
    upper_wick = (high - np.maximum(open_, close)) / bar_range
    lower_wick = (np.minimum(open_, close) - low) / bar_range

    # Market regime & relative strength (SPY & QQQ)
    sym_u = symbol.upper()
    is_inv = 1.0 if sym_u in INVERSE_ETF_UNDERLYING else 0.0
    spy_ret_6 = _align_benchmark_return(data.index, spy_df, periods=6)
    qqq_ret_6 = _align_benchmark_return(data.index, qqq_df, periods=6)
    rel_strength_qqq = (
        (ret_6.fillna(0.0) + qqq_ret_6) if is_inv > 0.5 else (ret_6.fillna(0.0) - qqq_ret_6)
    ).clip(-0.15, 0.15)

    # Cyclical time-of-day encoding (UTC)
    dt_idx = pd.to_datetime(data.index, utc=True, errors="coerce")
    if dt_idx.notna().any():
        minutes_of_day = (dt_idx.hour.fillna(0) * 60 + dt_idx.minute.fillna(0)).to_numpy(dtype=float)
        angles = 2.0 * math.pi * minutes_of_day / 1440.0
        tod_sin = pd.Series(np.sin(angles), index=data.index)
        tod_cos = pd.Series(np.cos(angles), index=data.index)
    else:
        tod_sin = pd.Series(0.0, index=data.index)
        tod_cos = pd.Series(1.0, index=data.index)

    feats = pd.DataFrame(
        {
            "ret_1": ret_1.clip(-0.15, 0.15),
            "ret_3": ret_3.clip(-0.20, 0.20),
            "ret_6": ret_6.clip(-0.25, 0.25),
            "ret_12": ret_12.clip(-0.30, 0.30),
            "ret_24": ret_24.fillna(0.0).clip(-0.35, 0.35),
            "rsi_14": rsi / 100.0,
            "rsi_delta": rsi_delta / 100.0,
            "bb_pos": bb_pos.clip(-2.0, 3.0),
            "bb_width": bb_width.clip(0.0, 0.5),
            "ema_dist": ema_dist.clip(-0.3, 0.3),
            "atr_pct": atr_pct.clip(0.0, 0.2),
            "vol_regime": vol_regime,
            "rel_vol": rel_vol.fillna(1.0),
            "candle_body": candle_body.fillna(0.0).clip(-1.0, 1.0),
            "upper_wick": upper_wick.fillna(0.0).clip(0.0, 1.0),
            "lower_wick": lower_wick.fillna(0.0).clip(0.0, 1.0),
            "spy_ret_6": spy_ret_6,
            "qqq_ret_6": qqq_ret_6,
            "rel_strength_qqq": rel_strength_qqq,
            "tod_sin": tod_sin,
            "tod_cos": tod_cos,
            "is_inverse_etf": pd.Series(is_inv, index=data.index, dtype=float),
        },
        index=data.index,
    )
    feats["__atr"] = atr
    feats["__close"] = close
    return feats


def build_triple_barrier_labels(
    df: pd.DataFrame,
    atr_series: pd.Series,
    horizon: int = 24,
    tp_mult: float = 3.0,
    sl_mult: float = 2.0,
) -> pd.Series:
    """Strategy-aligned triple-barrier label: 1 if +tp_mult*ATR hits before -sl_mult*ATR."""
    closes = df["close"].astype(float).to_numpy()
    highs = df["high"].astype(float).to_numpy()
    lows = df["low"].astype(float).to_numpy()
    atrs = atr_series.to_numpy()

    n = len(closes)
    labels = np.full(n, np.nan, dtype=float)
    for i in range(0, max(0, n - horizon)):
        entry = closes[i]
        atr = atrs[i]
        if not np.isfinite(entry) or not np.isfinite(atr) or entry <= 0 or atr <= 0:
            continue
        tp_price = entry + tp_mult * atr
        sl_price = entry - sl_mult * atr
        outcome = np.nan
        for j in range(i + 1, min(n, i + 1 + horizon)):
            hit_tp = highs[j] >= tp_price
            hit_sl = lows[j] <= sl_price
            if hit_tp and not hit_sl:
                outcome = 1.0
                break
            if hit_sl:
                outcome = 0.0
                break
        if np.isnan(outcome):
            end_close = closes[min(n - 1, i + horizon)]
            outcome = 1.0 if end_close > entry * 1.0015 else 0.0
        labels[i] = outcome

    return pd.Series(labels, index=df.index, name="target")


def _compute_meta_sample_weights(feats_df: pd.DataFrame) -> np.ndarray:
    """Soft meta-labeling: upweight bars near active pullback/momentum setups (3x weight)."""
    rsi = feats_df["rsi_14"].to_numpy(dtype=float)
    bb_pos = feats_df["bb_pos"].to_numpy(dtype=float)
    rel_vol = feats_df["rel_vol"].to_numpy(dtype=float)
    ret_1 = feats_df["ret_1"].to_numpy(dtype=float)

    near_pullback = (rsi <= 0.45) | (bb_pos <= 0.35)
    near_momentum = (ret_1 > 0.0015) & (rel_vol >= 0.85) & (rsi >= 0.48) & (rsi <= 0.72)
    weights = np.where(near_pullback | near_momentum, 3.0, 1.0)
    return weights.astype(float)


class _CalibratedEnsemble:
    """Blended LightGBM + HistGradientBoosting + LogisticRegression with Platt calibration."""

    def __init__(self) -> None:
        self.models: list[tuple[str, float, Any]] = []
        self.calibrator: LogisticRegression | None = None

    @staticmethod
    def _build_base_learners() -> list[tuple[str, float, Any]]:
        learners: list[tuple[str, float, Any]] = []
        if HAS_LIGHTGBM and LGBMClassifier is not None:
            learners.append(
                (
                    "lgbm",
                    0.45,
                    LGBMClassifier(
                        n_estimators=120,
                        max_depth=4,
                        num_leaves=15,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        min_child_samples=25,
                        reg_alpha=0.5,
                        reg_lambda=1.5,
                        random_state=42,
                        verbosity=-1,
                        n_jobs=2,
                    ),
                )
            )
            hgb_w = 0.35
        else:
            hgb_w = 0.75

        learners.append(
            (
                "hgb",
                hgb_w,
                HistGradientBoostingClassifier(
                    max_iter=100,
                    max_depth=4,
                    learning_rate=0.06,
                    min_samples_leaf=25,
                    l2_regularization=1.5,
                    random_state=42,
                ),
            )
        )
        learners.append(
            (
                "logreg",
                0.20,
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("clf", LogisticRegression(C=0.5, max_iter=300, random_state=42)),
                    ]
                ),
            )
        )
        return learners

    def fit_and_validate(
        self,
        x_mat: np.ndarray,
        y_vec: np.ndarray,
        sample_weight: np.ndarray,
    ) -> tuple[float, float]:
        """Walk-forward 80/20 validation + Platt calibration + full refit."""
        split_idx = int(len(y_vec) * 0.80)
        x_tr, x_va = x_mat[:split_idx], x_mat[split_idx:]
        y_tr, y_va = y_vec[:split_idx], y_vec[split_idx:]
        w_tr = sample_weight[:split_idx]

        # 1. Fit validation learners on first 80%
        val_learners = self._build_base_learners()
        val_blend = np.zeros(len(y_va), dtype=float)
        total_w = 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name, weight, clf in val_learners:
                if name == "logreg":
                    clf.fit(x_tr, y_tr, clf__sample_weight=w_tr)
                else:
                    clf.fit(x_tr, y_tr, sample_weight=w_tr)
                probs = clf.predict_proba(x_va)[:, 1]
                val_blend += weight * probs
                total_w += weight
        val_blend = np.clip(val_blend / max(total_w, 1e-6), 1e-5, 1.0 - 1e-5)

        val_preds = (val_blend >= 0.5).astype(int)
        val_acc = float(accuracy_score(y_va, val_preds))
        val_auc = (
            float(roc_auc_score(y_va, val_blend)) if len(np.unique(y_va)) > 1 else 0.5
        )

        # 2. Fit Platt calibrator on out-of-sample validation logits
        calibrator: LogisticRegression | None = None
        if len(y_va) >= 40 and len(np.unique(y_va)) > 1:
            logits = np.log(val_blend / (1.0 - val_blend)).reshape(-1, 1)
            cal = LogisticRegression(C=1.0, max_iter=200)
            cal.fit(logits, y_va)
            # Only keep calibrator if slope is positive (preserves ranking)
            if float(cal.coef_[0, 0]) > 0.05:
                calibrator = cal

        # 3. Refit final production ensemble on 100% of labeled data
        final_learners = self._build_base_learners()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name, _weight, clf in final_learners:
                if name == "logreg":
                    clf.fit(x_mat, y_vec, clf__sample_weight=sample_weight)
                else:
                    clf.fit(x_mat, y_vec, sample_weight=sample_weight)

        self.models = final_learners
        self.calibrator = calibrator
        return val_acc, val_auc

    def predict_proba_positive(self, x_row: np.ndarray) -> float:
        blend = 0.0
        total_w = 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _name, weight, clf in self.models:
                p = float(clf.predict_proba(x_row)[0, 1])
                blend += weight * p
                total_w += weight
        raw_p = float(np.clip(blend / max(total_w, 1e-6), 1e-5, 1.0 - 1e-5))
        if self.calibrator is not None:
            logit = np.array([[math.log(raw_p / (1.0 - raw_p))]], dtype=float)
            cal_p = float(self.calibrator.predict_proba(logit)[0, 1])
            return max(0.0, min(1.0, cal_p))
        return max(0.0, min(1.0, raw_p))


class LocalMLModel:
    """Zero-token local calibrated ML ensemble predicting probability of profitable BUY setups."""

    def __init__(
        self,
        model_path: Path,
        ema_window: int = 100,
        retrain_hours: float = 6.0,
        logger: logging.Logger | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.ema_window = ema_window
        self.retrain_hours = max(0.5, float(retrain_hours))
        self.logger = logger or logging.getLogger("alpaca_bot.ai_ml")
        self.ensemble: _CalibratedEnsemble | None = None
        self.metadata = MLModelMetadata()
        self._last_train_mono: float = 0.0
        self._load_if_exists()

    def _load_if_exists(self) -> None:
        if not self.model_path.exists():
            return
        try:
            bundle = joblib.load(self.model_path)
            if (
                isinstance(bundle, dict)
                and "ensemble" in bundle
                and "metadata" in bundle
                and bundle["metadata"].get("feature_count") == len(ML_FEATURE_COLUMNS)
            ):
                self.ensemble = bundle["ensemble"]
                self.metadata = MLModelMetadata(**bundle["metadata"])
                self._last_train_mono = time.monotonic()
                self.logger.info(
                    "Loaded cached Local ML ensemble (%d samples, val_acc=%.1f%%, val_auc=%.3f).",
                    self.metadata.samples_total,
                    self.metadata.val_accuracy * 100.0,
                    self.metadata.val_auc,
                )
        except Exception as exc:
            self.logger.warning("Could not load cached ML model %s (will retrain): %s", self.model_path, exc)
            self.ensemble = None
            self.metadata = MLModelMetadata()

    def needs_retraining(self) -> bool:
        if self.ensemble is None or not self.metadata.ready:
            return True
        if self.metadata.feature_count != len(ML_FEATURE_COLUMNS):
            return True
        if self.metadata.trained_at:
            try:
                trained_dt = datetime.fromisoformat(self.metadata.trained_at.replace("Z", "+00:00"))
                age_hours = (datetime.now(timezone.utc) - trained_dt).total_seconds() / 3600.0
                if age_hours >= self.retrain_hours:
                    return True
            except ValueError:
                return True
        return (time.monotonic() - self._last_train_mono) >= self.retrain_hours * 3600.0

    def train(self, bars_by_symbol: Mapping[str, pd.DataFrame | None]) -> MLModelMetadata:
        """Train calibrated LightGBM+HGB+LogReg ensemble on historical OHLCV bars."""
        spy_df = bars_by_symbol.get("SPY")
        qqq_df = bars_by_symbol.get("QQQ")

        frames_x: list[pd.DataFrame] = []
        frames_y: list[pd.Series] = []
        frames_w: list[np.ndarray] = []
        symbols_used = 0

        for sym, df in bars_by_symbol.items():
            if df is None or len(df) < 80:
                continue
            feats = extract_ml_features(
                df,
                ema_window=self.ema_window,
                symbol=sym,
                spy_df=spy_df,
                qqq_df=qqq_df,
            )
            labels = build_triple_barrier_labels(df, feats["__atr"])
            valid_mask = labels.notna() & feats[list(ML_FEATURE_COLUMNS)].notna().all(axis=1)
            if int(valid_mask.sum()) < 25:
                continue
            x_sym = feats.loc[valid_mask, list(ML_FEATURE_COLUMNS)].copy()
            x_sym["__ts"] = pd.to_datetime(x_sym.index, utc=True, errors="coerce")
            y_sym = labels.loc[valid_mask].astype(int)
            w_sym = _compute_meta_sample_weights(x_sym)
            frames_x.append(x_sym)
            frames_y.append(y_sym)
            frames_w.append(w_sym)
            symbols_used += 1

        if not frames_x:
            self.logger.warning("Local ML training skipped: insufficient labeled historical bars.")
            return self.metadata

        all_x = pd.concat(frames_x, ignore_index=True)
        all_y = pd.concat(frames_y, ignore_index=True)
        all_w = np.concatenate(frames_w)

        # Chronological ordering for honest walk-forward split
        if "__ts" in all_x.columns and all_x["__ts"].notna().any():
            order = all_x["__ts"].argsort(kind="mergesort").to_numpy()
            all_x = all_x.iloc[order].reset_index(drop=True)
            all_y = all_y.iloc[order].reset_index(drop=True)
            all_w = all_w[order]

        x_mat = all_x[list(ML_FEATURE_COLUMNS)].to_numpy(dtype=float)
        y_vec = all_y.to_numpy(dtype=int)

        if len(y_vec) < 60 or len(np.unique(y_vec)) < 2:
            self.logger.warning(
                "Local ML training skipped: need >=60 samples with both classes (got %d).",
                len(y_vec),
            )
            return self.metadata

        ensemble = _CalibratedEnsemble()
        val_acc, val_auc = ensemble.fit_and_validate(x_mat, y_vec, all_w)

        self.ensemble = ensemble
        self.metadata = MLModelMetadata(
            trained_at=_utc_now_iso(),
            samples_total=int(len(y_vec)),
            symbols_used=symbols_used,
            positive_rate=round(float(np.mean(y_vec)), 4),
            val_accuracy=round(val_acc, 4),
            val_auc=round(val_auc, 4),
            feature_count=len(ML_FEATURE_COLUMNS),
            model_type=(
                "LGBM+HGB+LogReg Calibrated Ensemble"
                if HAS_LIGHTGBM
                else "HGB+LogReg Calibrated Ensemble"
            ),
            ready=True,
        )
        self._last_train_mono = time.monotonic()

        try:
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.model_path.with_suffix(".joblib.tmp")
            joblib.dump(
                {"ensemble": self.ensemble, "metadata": asdict(self.metadata)},
                tmp_path,
            )
            tmp_path.replace(self.model_path)
        except Exception as exc:
            self.logger.warning("Failed to persist Local ML model to %s: %s", self.model_path, exc)

        self.logger.info(
            "Local ML ensemble trained (%s) | samples=%d across %d symbols | val_acc=%.1f%% | val_auc=%.3f",
            self.metadata.model_type,
            self.metadata.samples_total,
            self.metadata.symbols_used,
            self.metadata.val_accuracy * 100.0,
            self.metadata.val_auc,
        )
        return self.metadata

    def predict_probability(
        self,
        df: pd.DataFrame | None,
        symbol: str = "",
        spy_df: pd.DataFrame | None = None,
        qqq_df: pd.DataFrame | None = None,
    ) -> float | None:
        """Predict calibrated probability [0.0, 1.0] that the latest bar leads to a win."""
        if self.ensemble is None or not self.metadata.ready or df is None or len(df) < 25:
            return None
        try:
            feats = extract_ml_features(
                df,
                ema_window=self.ema_window,
                symbol=symbol,
                spy_df=spy_df,
                qqq_df=qqq_df,
            )
            latest = feats[list(ML_FEATURE_COLUMNS)].iloc[[-1]].fillna(0.0)
            return self.ensemble.predict_proba_positive(latest.to_numpy(dtype=float))
        except Exception as exc:
            self.logger.warning("Local ML prediction error: %s", exc)
            return None


class LLMNewsAnalyzer:
    """Fetches live Alpaca News (with inverse-ETF mapping) and evaluates via Gemini/OpenAI/lexicon."""

    def __init__(
        self,
        config: BotConfig,
        logger: logging.Logger | None = None,
        http_session: requests.Session | None = None,
    ) -> None:
        self.config = config
        self.logger = logger or logging.getLogger("alpaca_bot.ai_llm")
        self.http = http_session or requests.Session()
        self._cache: dict[str, tuple[float, NewsSentimentResult]] = {}

    @property
    def active_provider(self) -> tuple[str, str]:
        """Return (provider_name, model_name) based on configured credentials."""
        if not self.config.ai_llm_enabled:
            return ("disabled", "none")
        pref = self.config.ai_llm_provider
        if pref in {"auto", "gemini"} and self.config.gemini_api_key:
            return ("gemini", self.config.ai_gemini_model)
        if pref in {"auto", "openai"} and self.config.openai_api_key:
            return ("openai", self.config.ai_openai_model)
        return ("lexicon_fallback", "financial-lexicon-v1")

    def fetch_recent_news(self, symbol: str, limit: int = 5) -> list[dict[str, str]]:
        """Fetch latest headlines for `symbol` (or its underlying if inverse ETF)."""
        if not self.config.alpaca_api_key or not self.config.alpaca_secret_key:
            return []
        sym = symbol.upper()
        news_symbol = INVERSE_ETF_UNDERLYING.get(sym, sym)
        try:
            resp = self.http.get(
                ALPACA_NEWS_URL,
                params={"symbols": news_symbol, "limit": limit, "sort": "desc"},
                headers={
                    "APCA-API-KEY-ID": self.config.alpaca_api_key,
                    "APCA-API-SECRET-KEY": self.config.alpaca_secret_key,
                },
                timeout=self.config.ai_llm_timeout_seconds,
            )
            if resp.status_code != 200:
                self.logger.debug(
                    "Alpaca News returned HTTP %s for %s (queried %s)",
                    resp.status_code,
                    sym,
                    news_symbol,
                )
                return []
            payload = resp.json()
            items = payload.get("news") if isinstance(payload, dict) else []
            out: list[dict[str, str]] = []
            for item in items or []:
                headline = str(item.get("headline") or "").strip()
                if not headline:
                    continue
                summary = str(item.get("summary") or "").strip()[:220]
                created_at = str(item.get("created_at") or "").strip()
                out.append(
                    {
                        "headline": headline,
                        "summary": summary,
                        "created_at": created_at,
                    }
                )
            return out
        except Exception as exc:
            self.logger.debug("Alpaca News fetch error for %s: %s", sym, exc)
            return []

    @staticmethod
    def _parse_json_object(raw_text: str) -> dict[str, Any] | None:
        text = raw_text.strip()
        if not text:
            return None
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
        try:
            parsed = json.loads(text)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, flags=re.DOTALL)
            if match:
                try:
                    parsed = json.loads(match.group(0))
                    return parsed if isinstance(parsed, dict) else None
                except json.JSONDecodeError:
                    return None
        return None

    def _build_llm_prompt(
        self,
        symbol: str,
        strategy_reason: str,
        snapshot: IndicatorSnapshot | None,
        news_items: list[dict[str, str]],
        macro_context: str = "",
    ) -> str:
        sym = symbol.upper()
        underlying = INVERSE_ETF_UNDERLYING.get(sym)
        news_lines = []
        for idx, item in enumerate(news_items[:5], start=1):
            ts = item.get("created_at", "")[:16]
            line = f"{idx}. [{ts}] {item['headline']}"
            if item.get("summary"):
                line += f" — {item['summary']}"
            news_lines.append(line)
        news_block = "\n".join(news_lines) if news_lines else "No recent headlines."

        snap_line = ""
        if snapshot is not None:
            snap_line = (
                f"Price=${snapshot.close:.2f}, RSI={snapshot.rsi:.1f}, "
                f"RelVol={snapshot.rel_volume:.2f}x, ATR=${snapshot.atr:.2f}."
            )

        inverse_note = ""
        if underlying:
            inverse_note = (
                f"CRITICAL: {sym} is an INVERSE (short) ETF tracking {underlying}. "
                f"The headlines below are for {underlying}. "
                f"Bearish/bad news for {underlying} is BULLISH (positive sentiment_score) for buying {sym}. "
                f"Strong bullish catalysts for {underlying} (earnings beat, upgrade, surge) are BEARISH for {sym} and should set veto=true.\n"
            )

        return (
            "You are a quantitative risk-gate analyst for an automated 5-minute US equity paper-trading bot.\n"
            f"Candidate BUY ticker: {sym}\n"
            f"{inverse_note}"
            f"Technical trigger: {strategy_reason}\n"
            f"Market snapshot: {snap_line}\n"
            f"Macro regime: {macro_context or 'Unavailable'}\n"
            f"Latest news ({underlying or sym}):\n{news_block}\n\n"
            f"Score sentiment_score strictly from the perspective of BUYING {sym} right now.\n"
            "Set veto=true ONLY if there is a clear major catalyst against this trade.\n"
            "Respond with ONLY a valid JSON object matching this exact schema:\n"
            '{"sentiment_score": <float -1.0 to 1.0>, "confidence": <float 0.0 to 1.0>, '
            '"veto": <true|false>, "summary": "<concise 1-sentence reason <= 115 chars>"}'
        )

    def _call_gemini(self, prompt: str) -> dict[str, Any] | None:
        resp = self.http.post(
            GEMINI_OPENAI_COMPAT_URL,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.gemini_api_key}",
            },
            json={
                "model": self.config.ai_gemini_model,
                "temperature": 0.1,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": "Respond with valid JSON only."},
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=self.config.ai_llm_timeout_seconds,
        )
        if resp.status_code != 200:
            self.logger.warning("Gemini API returned HTTP %s", resp.status_code)
            return None
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return None
        text = str(choices[0].get("message", {}).get("content") or "")
        return self._parse_json_object(text)

    def _call_openai(self, prompt: str) -> dict[str, Any] | None:
        resp = self.http.post(
            OPENAI_CHAT_URL,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.openai_api_key}",
            },
            json={
                "model": self.config.ai_openai_model,
                "temperature": 0.1,
                "max_tokens": 180,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": "Respond with valid JSON only."},
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=self.config.ai_llm_timeout_seconds,
        )
        if resp.status_code != 200:
            self.logger.warning("OpenAI API returned HTTP %s", resp.status_code)
            return None
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return None
        text = str(choices[0].get("message", {}).get("content") or "")
        return self._parse_json_object(text)

    @staticmethod
    def _lexicon_score(
        symbol: str, news_items: list[dict[str, str]]
    ) -> NewsSentimentResult:
        sym = symbol.upper()
        underlying = INVERSE_ETF_UNDERLYING.get(sym)
        if not news_items:
            return NewsSentimentResult(
                symbol=sym,
                provider="no_news",
                model="none",
                sentiment_score=0.0,
                confidence=0.3,
                veto=False,
                summary="No recent Alpaca news headlines; relying on Local ML ensemble.",
                headlines=(),
                timestamp=_utc_now_iso(),
            )

        total = 0.0
        hits = 0
        headlines = tuple(item["headline"] for item in news_items[:5])
        for item in news_items[:5]:
            blob = f"{item['headline']} {item.get('summary', '')}".lower()
            for term, weight in _BULLISH_TERMS.items():
                if term in blob:
                    total += weight
                    hits += 1
            for term, weight in _BEARISH_TERMS.items():
                if term in blob:
                    total += weight
                    hits += 1

        raw_score = max(-1.0, min(1.0, round(total / max(1.0, len(news_items) * 0.6), 3)))
        # Invert polarity for inverse ETFs (bad underlying news = bullish for inverse ETF)
        score = round(-raw_score, 3) if underlying else raw_score
        veto = score <= -0.50
        tone = "bullish" if score >= 0.20 else ("bearish" if score <= -0.20 else "neutral")
        inv_tag = f" [inverted {underlying}]" if underlying else ""
        top_headline = headlines[0][:70] if headlines else ""
        return NewsSentimentResult(
            symbol=sym,
            provider="lexicon_fallback",
            model="financial-lexicon-v1",
            sentiment_score=score,
            confidence=min(0.85, 0.35 + 0.1 * hits),
            veto=veto,
            summary=f"Local news lexicon{inv_tag} ({len(headlines)} headlines, {tone} {score:+.2f}): {top_headline}",
            headlines=headlines,
            timestamp=_utc_now_iso(),
        )

    def analyze(
        self,
        symbol: str,
        strategy_reason: str = "",
        snapshot: IndicatorSnapshot | None = None,
        macro_context: str = "",
    ) -> NewsSentimentResult:
        """Analyze live news sentiment for a BUY candidate with TTL caching."""
        sym = symbol.upper()
        if not self.config.ai_llm_enabled:
            return NewsSentimentResult(
                symbol=sym,
                provider="disabled",
                model="none",
                sentiment_score=0.0,
                confidence=0.0,
                veto=False,
                summary="LLM news gate disabled by config.",
                timestamp=_utc_now_iso(),
            )

        now_mono = time.monotonic()
        cached_entry = self._cache.get(sym)
        if cached_entry is not None:
            cached_ts, cached_res = cached_entry
            if (now_mono - cached_ts) < self.config.ai_news_cache_seconds:
                return NewsSentimentResult(
                    symbol=cached_res.symbol,
                    provider=cached_res.provider,
                    model=cached_res.model,
                    sentiment_score=cached_res.sentiment_score,
                    confidence=cached_res.confidence,
                    veto=cached_res.veto,
                    summary=cached_res.summary,
                    headlines=cached_res.headlines,
                    cached=True,
                    timestamp=cached_res.timestamp,
                )

        news_items = self.fetch_recent_news(sym, limit=5)
        headlines = tuple(item["headline"] for item in news_items[:5])
        provider, model = self.active_provider

        result: NewsSentimentResult | None = None
        if news_items and provider in {"gemini", "openai"}:
            prompt = self._build_llm_prompt(
                sym,
                strategy_reason,
                snapshot,
                news_items,
                macro_context=macro_context,
            )
            try:
                parsed = (
                    self._call_gemini(prompt)
                    if provider == "gemini"
                    else self._call_openai(prompt)
                )
                if parsed is not None:
                    score = max(-1.0, min(1.0, float(parsed.get("sentiment_score", 0.0))))
                    conf = max(0.0, min(1.0, float(parsed.get("confidence", 0.6))))
                    veto = bool(parsed.get("veto", False))
                    summary = str(parsed.get("summary") or "LLM news check complete.").strip()[:140]
                    result = NewsSentimentResult(
                        symbol=sym,
                        provider=provider,
                        model=model,
                        sentiment_score=round(score, 3),
                        confidence=round(conf, 3),
                        veto=veto,
                        summary=summary,
                        headlines=headlines,
                        timestamp=_utc_now_iso(),
                    )
            except Exception as exc:
                self.logger.warning(
                    "LLM (%s) evaluation failed for %s; falling back to local news lexicon: %s",
                    provider,
                    sym,
                    exc,
                )

        if result is None:
            result = self._lexicon_score(sym, news_items)

        self._cache[sym] = (now_mono, result)
        return result


class HybridAIGatekeeper:
    """Combines Calibrated Local ML Ensemble + Inverse-Aware LLM News Gate into approval & sizing."""

    def __init__(
        self,
        config: BotConfig,
        ml_model: LocalMLModel | None = None,
        news_analyzer: LLMNewsAnalyzer | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.logger = logger or logging.getLogger("alpaca_bot.ai")
        self.ml_model = ml_model or LocalMLModel(
            model_path=config.ai_model_path,
            ema_window=config.ema_trend_window,
            retrain_hours=config.ai_ml_retrain_hours,
            logger=self.logger,
        )
        self.news_analyzer = news_analyzer or LLMNewsAnalyzer(config, logger=self.logger)
        self._recent_decisions: deque[dict[str, Any]] = deque(maxlen=40)
        self._approvals_count: int = 0
        self._vetoes_count: int = 0

    def maybe_train_ml(self, bars_by_symbol: Mapping[str, pd.DataFrame | None]) -> bool:
        """Train or refresh the local ML ensemble when needed using already-fetched bars."""
        if not self.config.ai_enabled or not self.config.ai_ml_enabled:
            return False
        if not self.ml_model.needs_retraining():
            return False
        meta = self.ml_model.train(bars_by_symbol)
        return meta.ready

    def _compute_size_multiplier(self, combined_score: float) -> float:
        """Map combined AI confidence [0.45..0.85] smoothly to [min_mult..max_mult]."""
        min_m = self.config.ai_min_size_multiplier
        max_m = self.config.ai_max_size_multiplier
        if max_m <= min_m:
            return round(min_m, 2)
        if combined_score >= 0.55:
            frac = min(1.0, (combined_score - 0.55) / 0.25)
            mult = 1.0 + frac * (max_m - 1.0)
        else:
            frac = min(1.0, max(0.0, (0.55 - combined_score) / 0.15))
            mult = 1.0 - frac * (1.0 - min_m)
        return round(max(min_m, min(max_m, mult)), 2)

    def evaluate_buy(
        self,
        symbol: str,
        df: pd.DataFrame | None,
        strategy_reason: str = "",
        snapshot: IndicatorSnapshot | None = None,
        bars_by_symbol: Mapping[str, pd.DataFrame | None] | None = None,
    ) -> AIDecision:
        """Run Hybrid AI gatekeeper on a candidate BUY signal."""
        sym = symbol.upper()
        now_iso = _utc_now_iso()

        if not self.config.ai_enabled:
            return AIDecision(
                symbol=sym,
                approved=True,
                size_multiplier=1.0,
                ml_probability=None,
                sentiment_score=None,
                combined_score=0.5,
                llm_provider="disabled",
                llm_model="none",
                headlines_count=0,
                reason="AI gatekeeper disabled; passing through at 1.00x size.",
                timestamp=now_iso,
            )

        spy_df = bars_by_symbol.get("SPY") if bars_by_symbol else None
        qqq_df = bars_by_symbol.get("QQQ") if bars_by_symbol else None
        macro_context = compute_macro_regime_summary(bars_by_symbol)

        # 1. Local ML calibrated probability (0 tokens)
        ml_prob: float | None = None
        if self.config.ai_ml_enabled:
            ml_prob = self.ml_model.predict_probability(
                df,
                symbol=sym,
                spy_df=spy_df,
                qqq_df=qqq_df,
            )

        # 2. Inverse-aware LLM / News sentiment gate (only called on BUY signals)
        news_res = self.news_analyzer.analyze(
            symbol=sym,
            strategy_reason=strategy_reason,
            snapshot=snapshot,
            macro_context=macro_context,
        )

        # 3. Blend ML confidence and News sentiment
        effective_ml = ml_prob if ml_prob is not None else 0.55
        has_news_signal = news_res.provider in {"gemini", "openai", "lexicon_fallback"}
        if has_news_signal:
            news_prob = (news_res.sentiment_score + 1.0) / 2.0
            combined = round(0.65 * effective_ml + 0.35 * news_prob, 4)
        else:
            combined = round(effective_ml, 4)

        # 4. Gatekeeper veto checks (only block when ai_allow_veto=True; otherwise supportive sizing mode)
        approved = True
        veto_reasons: list[str] = []

        if self.config.ai_allow_veto:
            if news_res.veto or news_res.sentiment_score <= self.config.ai_llm_veto_threshold:
                approved = False
                veto_reasons.append(
                    f"News/LLM veto (sentiment={news_res.sentiment_score:+.2f}, provider={news_res.provider})"
                )

            if (
                ml_prob is not None
                and ml_prob < self.config.ai_ml_min_confidence
                and combined < self.config.ai_min_combined_score
            ):
                approved = False
                veto_reasons.append(
                    f"Low ML confidence (ml={ml_prob * 100:.1f}% < {self.config.ai_ml_min_confidence * 100:.0f}%, "
                    f"combined={combined * 100:.1f}%)"
                )

        size_mult = self._compute_size_multiplier(combined) if approved else 0.0
        # In supportive (non-veto) mode, cautiously trim size if news flagged headwinds
        if approved and not self.config.ai_allow_veto and (
            news_res.veto or news_res.sentiment_score <= self.config.ai_llm_veto_threshold
        ):
            size_mult = round(max(self.config.ai_min_size_multiplier, size_mult * 0.75), 2)

        ml_txt = f"ML={ml_prob * 100:.1f}%" if ml_prob is not None else "ML=warming_up"
        news_txt = (
            f"News={news_res.sentiment_score:+.2f} ({news_res.provider})"
            if has_news_signal
            else f"News={news_res.provider}"
        )

        if approved:
            mode_tag = "AI SIZED" if not self.config.ai_allow_veto else "AI APPROVED"
            reason = (
                f"{mode_tag} ({size_mult:.2f}x size) | {ml_txt}, {news_txt}, "
                f"Combined={combined * 100:.1f}%"
            )
            self._approvals_count += 1
        else:
            reason = (
                f"AI VETOED | {'; '.join(veto_reasons)} | {ml_txt}, {news_txt}"
            )
            self._vetoes_count += 1

        decision = AIDecision(
            symbol=sym,
            approved=approved,
            size_multiplier=size_mult,
            ml_probability=ml_prob,
            sentiment_score=news_res.sentiment_score if has_news_signal else None,
            combined_score=combined,
            llm_provider=news_res.provider,
            llm_model=news_res.model,
            headlines_count=len(news_res.headlines),
            reason=reason,
            news_summary=news_res.summary,
            timestamp=now_iso,
        )
        self._recent_decisions.appendleft(decision.to_public_dict())
        return decision

    def get_status_payload(self) -> dict[str, Any]:
        """Return sanitized AI engine status & recent decisions for `docs/status.json`."""
        provider, model = self.news_analyzer.active_provider
        meta = self.ml_model.metadata
        return {
            "enabled": self.config.ai_enabled,
            "mode": "Hybrid (Calibrated LGBM Ensemble + Inverse-Aware LLM Gate)",
            "ml": {
                "enabled": self.config.ai_ml_enabled,
                "ready": meta.ready,
                "model_type": meta.model_type,
                "trained_at": meta.trained_at,
                "samples_total": meta.samples_total,
                "symbols_used": meta.symbols_used,
                "feature_count": meta.feature_count,
                "val_accuracy_pct": round(meta.val_accuracy * 100.0, 1),
                "val_auc": round(meta.val_auc, 3),
                "min_confidence_pct": round(self.config.ai_ml_min_confidence * 100.0, 1),
            },
            "llm": {
                "enabled": self.config.ai_llm_enabled,
                "provider": provider,
                "model": model,
                "api_key_configured": provider in {"gemini", "openai"},
                "veto_threshold": self.config.ai_llm_veto_threshold,
                "cache_seconds": self.config.ai_news_cache_seconds,
            },
            "sizing": {
                "min_multiplier": self.config.ai_min_size_multiplier,
                "max_multiplier": self.config.ai_max_size_multiplier,
            },
            "stats": {
                "approvals": self._approvals_count,
                "vetoes": self._vetoes_count,
                "total_evaluated": self._approvals_count + self._vetoes_count,
            },
            "recent_decisions": list(self._recent_decisions)[:20],
        }
