"""Hybrid AI Gatekeeper: Local ML Confidence Model + LLM News/Sentiment Gate.

Architecture:
1. LocalMLModel (0 API tokens):
   - Trains a scikit-learn HistGradientBoostingClassifier on causal technical &
     price-action features extracted from the bot's historical OHLCV bars.
   - Uses triple-barrier forward labeling (1.5x ATR take-profit vs 1.5x ATR stop
     within a 12-bar horizon) and chronological 80/20 walk-forward validation so
     accuracy/AUC metrics are strictly out-of-sample.
   - Persists to `ai_model.joblib` and auto-retrains periodically.

2. LLMNewsAnalyzer (triggered ONLY when a BUY signal fires):
   - Fetches recent headlines for the candidate ticker from Alpaca News API
     (`data.alpaca.markets/v1beta1/news`, free with existing Alpaca keys) with
     per-symbol TTL caching to avoid duplicate API calls.
   - Evaluates headline sentiment & event risk using:
       a) Gemini (`GEMINI_API_KEY`, default `gemini-2.5-flash`), or
       b) OpenAI (`OPENAI_API_KEY`, default `gpt-4o-mini`), or
       c) Deterministic financial lexicon fallback when no LLM key is set.

3. HybridAIGatekeeper:
   - Combines ML probability + news sentiment into a unified confidence score.
   - Approves or vetoes BUY entries and outputs a dynamic position-size multiplier
     (e.g. 0.50x to 1.35x) that still respects RiskManager's hard 10% cap.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator
from ta.volatility import AverageTrueRange, BollingerBands

from config import BotConfig
from strategy import IndicatorSnapshot

ALPACA_NEWS_URL = "https://data.alpaca.markets/v1beta1/news"
GEMINI_API_TEMPLATE = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)
OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"

ML_FEATURE_COLUMNS: tuple[str, ...] = (
    "ret_1",
    "ret_3",
    "ret_6",
    "ret_12",
    "rsi_14",
    "rsi_delta",
    "bb_pos",
    "bb_width",
    "ema_dist",
    "atr_pct",
    "rel_vol",
    "candle_body",
    "upper_wick",
    "lower_wick",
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
    """Training summary & out-of-sample validation stats for the local ML model."""

    trained_at: str = ""
    samples_total: int = 0
    symbols_used: int = 0
    positive_rate: float = 0.0
    val_accuracy: float = 0.0
    val_auc: float = 0.5
    feature_count: int = len(ML_FEATURE_COLUMNS)
    model_type: str = "HistGradientBoostingClassifier"
    ready: bool = False


@dataclass(frozen=True)
class NewsSentimentResult:
    """Structured output from the LLM (or lexicon fallback) news gate."""

    symbol: str
    provider: str  # "gemini", "openai", "lexicon_fallback", "no_news", "disabled"
    model: str
    sentiment_score: float  # -1.0 (very bearish) to +1.0 (very bullish)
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


def extract_ml_features(df: pd.DataFrame, ema_window: int = 100) -> pd.DataFrame:
    """Compute strictly causal technical & price-action features from an OHLCV DataFrame."""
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

    avg_vol = volume.rolling(window=20, min_periods=5).mean().replace(0.0, np.nan)
    rel_vol = (volume / avg_vol).clip(upper=10.0)

    # Candle microstructure
    bar_range = (high - low).replace(0.0, np.nan)
    candle_body = (close - open_) / bar_range
    upper_wick = (high - np.maximum(open_, close)) / bar_range
    lower_wick = (np.minimum(open_, close) - low) / bar_range

    feats = pd.DataFrame(
        {
            "ret_1": ret_1,
            "ret_3": ret_3,
            "ret_6": ret_6,
            "ret_12": ret_12,
            "rsi_14": rsi / 100.0,
            "rsi_delta": rsi_delta / 100.0,
            "bb_pos": bb_pos.clip(-2.0, 3.0),
            "bb_width": bb_width.clip(0.0, 0.5),
            "ema_dist": ema_dist.clip(-0.3, 0.3),
            "atr_pct": atr_pct.clip(0.0, 0.2),
            "rel_vol": rel_vol.fillna(1.0),
            "candle_body": candle_body.fillna(0.0).clip(-1.0, 1.0),
            "upper_wick": upper_wick.fillna(0.0).clip(0.0, 1.0),
            "lower_wick": lower_wick.fillna(0.0).clip(0.0, 1.0),
        },
        index=data.index,
    )
    feats["__atr"] = atr
    feats["__close"] = close
    feats["__high"] = high
    feats["__low"] = low
    return feats


def build_triple_barrier_labels(
    df: pd.DataFrame,
    atr_series: pd.Series,
    horizon: int = 12,
    tp_mult: float = 1.5,
    sl_mult: float = 1.5,
) -> pd.Series:
    """Label each bar 1 if forward price hits +tp_mult*ATR before -sl_mult*ATR (or closes higher)."""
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
            if hit_sl and not hit_tp:
                outcome = 0.0
                break
            if hit_tp and hit_sl:
                outcome = 0.0
                break
        if np.isnan(outcome):
            # Fallback at horizon expiry: positive net return > +0.10% counts as win
            end_close = closes[min(n - 1, i + horizon)]
            outcome = 1.0 if end_close > entry * 1.001 else 0.0
        labels[i] = outcome

    return pd.Series(labels, index=df.index, name="target")


class LocalMLModel:
    """Zero-token local scikit-learn classifier predicting probability of profitable BUY setups."""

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
        self.model: HistGradientBoostingClassifier | None = None
        self.metadata = MLModelMetadata()
        self._last_train_mono: float = 0.0
        self._load_if_exists()

    def _load_if_exists(self) -> None:
        if not self.model_path.exists():
            return
        try:
            bundle = joblib.load(self.model_path)
            if isinstance(bundle, dict) and "model" in bundle and "metadata" in bundle:
                self.model = bundle["model"]
                meta_dict = bundle["metadata"]
                self.metadata = MLModelMetadata(**meta_dict)
                self._last_train_mono = time.monotonic()
                self.logger.info(
                    "Loaded cached Local ML model (%d samples, val_acc=%.1f%%, val_auc=%.3f).",
                    self.metadata.samples_total,
                    self.metadata.val_accuracy * 100.0,
                    self.metadata.val_auc,
                )
        except Exception as exc:
            self.logger.warning("Could not load cached ML model %s: %s", self.model_path, exc)
            self.model = None
            self.metadata = MLModelMetadata()

    def needs_retraining(self) -> bool:
        if self.model is None or not self.metadata.ready:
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
        """Train on historical OHLCV bars across the watchlist using walk-forward validation."""
        frames_x: list[pd.DataFrame] = []
        frames_y: list[pd.Series] = []
        symbols_used = 0

        for sym, df in bars_by_symbol.items():
            if df is None or len(df) < 80:
                continue
            feats = extract_ml_features(df, ema_window=self.ema_window)
            labels = build_triple_barrier_labels(df, feats["__atr"])
            valid_mask = labels.notna() & feats[list(ML_FEATURE_COLUMNS)].notna().all(axis=1)
            if int(valid_mask.sum()) < 25:
                continue
            x_sym = feats.loc[valid_mask, list(ML_FEATURE_COLUMNS)].copy()
            x_sym["__ts"] = pd.to_datetime(x_sym.index, utc=True, errors="coerce")
            y_sym = labels.loc[valid_mask].astype(int)
            frames_x.append(x_sym)
            frames_y.append(y_sym)
            symbols_used += 1

        if not frames_x:
            self.logger.warning("Local ML training skipped: insufficient labeled historical bars.")
            return self.metadata

        all_x = pd.concat(frames_x, ignore_index=True)
        all_y = pd.concat(frames_y, ignore_index=True)

        # Chronological ordering for honest walk-forward split
        if "__ts" in all_x.columns and all_x["__ts"].notna().any():
            order = all_x["__ts"].argsort(kind="mergesort")
            all_x = all_x.iloc[order].reset_index(drop=True)
            all_y = all_y.iloc[order].reset_index(drop=True)

        x_mat = all_x[list(ML_FEATURE_COLUMNS)].to_numpy(dtype=float)
        y_vec = all_y.to_numpy(dtype=int)

        if len(y_vec) < 60 or len(np.unique(y_vec)) < 2:
            self.logger.warning(
                "Local ML training skipped: need >=60 samples with both classes (got %d).",
                len(y_vec),
            )
            return self.metadata

        split_idx = int(len(y_vec) * 0.80)
        x_train, x_val = x_mat[:split_idx], x_mat[split_idx:]
        y_train, y_val = y_vec[:split_idx], y_vec[split_idx:]

        val_model = HistGradientBoostingClassifier(
            max_iter=80,
            max_depth=4,
            learning_rate=0.08,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=42,
        )
        val_model.fit(x_train, y_train)
        val_probs = val_model.predict_proba(x_val)[:, 1]
        val_preds = (val_probs >= 0.5).astype(int)
        val_acc = float(accuracy_score(y_val, val_preds))
        val_auc = (
            float(roc_auc_score(y_val, val_probs))
            if len(np.unique(y_val)) > 1
            else 0.5
        )

        # Refit final production model on all labeled samples
        final_model = HistGradientBoostingClassifier(
            max_iter=80,
            max_depth=4,
            learning_rate=0.08,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=42,
        )
        final_model.fit(x_mat, y_vec)

        self.model = final_model
        self.metadata = MLModelMetadata(
            trained_at=_utc_now_iso(),
            samples_total=int(len(y_vec)),
            symbols_used=symbols_used,
            positive_rate=round(float(np.mean(y_vec)), 4),
            val_accuracy=round(val_acc, 4),
            val_auc=round(val_auc, 4),
            feature_count=len(ML_FEATURE_COLUMNS),
            model_type="HistGradientBoostingClassifier",
            ready=True,
        )
        self._last_train_mono = time.monotonic()

        try:
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.model_path.with_suffix(".joblib.tmp")
            joblib.dump(
                {"model": self.model, "metadata": asdict(self.metadata)},
                tmp_path,
            )
            tmp_path.replace(self.model_path)
        except Exception as exc:
            self.logger.warning("Failed to persist Local ML model to %s: %s", self.model_path, exc)

        self.logger.info(
            "Local ML model trained | samples=%d across %d symbols | val_acc=%.1f%% | val_auc=%.3f",
            self.metadata.samples_total,
            self.metadata.symbols_used,
            self.metadata.val_accuracy * 100.0,
            self.metadata.val_auc,
        )
        return self.metadata

    def predict_probability(self, df: pd.DataFrame | None) -> float | None:
        """Predict probability [0.0, 1.0] that the latest bar leads to a profitable move."""
        if self.model is None or not self.metadata.ready or df is None or len(df) < 25:
            return None
        try:
            feats = extract_ml_features(df, ema_window=self.ema_window)
            latest = feats[list(ML_FEATURE_COLUMNS)].iloc[[-1]]
            if latest.isna().any(axis=None):
                latest = latest.fillna(0.0)
            prob = float(self.model.predict_proba(latest.to_numpy(dtype=float))[0, 1])
            return max(0.0, min(1.0, prob))
        except Exception as exc:
            self.logger.warning("Local ML prediction error: %s", exc)
            return None


class LLMNewsAnalyzer:
    """Fetches live Alpaca News and evaluates sentiment via Gemini, OpenAI, or local lexicon fallback."""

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
        """Fetch latest headlines for `symbol` from Alpaca's free News endpoint."""
        if not self.config.alpaca_api_key or not self.config.alpaca_secret_key:
            return []
        try:
            resp = self.http.get(
                ALPACA_NEWS_URL,
                params={"symbols": symbol.upper(), "limit": limit, "sort": "desc"},
                headers={
                    "APCA-API-KEY-ID": self.config.alpaca_api_key,
                    "APCA-API-SECRET-KEY": self.config.alpaca_secret_key,
                },
                timeout=self.config.ai_llm_timeout_seconds,
            )
            if resp.status_code != 200:
                self.logger.debug(
                    "Alpaca News returned HTTP %s for %s", resp.status_code, symbol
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
            self.logger.debug("Alpaca News fetch error for %s: %s", symbol, exc)
            return []

    @staticmethod
    def _parse_json_object(raw_text: str) -> dict[str, Any] | None:
        text = raw_text.strip()
        if not text:
            return None
        # Strip optional markdown code fences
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
    ) -> str:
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

        return (
            "You are a quantitative risk-gate analyst for an automated US equity paper-trading bot.\n"
            f"Candidate BUY ticker: {symbol}\n"
            f"Technical trigger: {strategy_reason}\n"
            f"Market snapshot: {snap_line}\n"
            f"Latest news:\n{news_block}\n\n"
            "Evaluate whether recent news supports, is neutral to, or contradicts a short-term long entry.\n"
            "Set veto=true ONLY if there is a clear major negative catalyst (earnings miss, guidance cut, "
            "fraud/SEC investigation, dilution/offering, crash/downgrade shock).\n"
            "Respond with ONLY a valid JSON object matching this exact schema:\n"
            '{"sentiment_score": <float -1.0 to 1.0>, "confidence": <float 0.0 to 1.0>, '
            '"veto": <true|false>, "summary": "<concise 1-sentence reason <= 110 chars>"}'
        )

    def _call_gemini(self, prompt: str) -> dict[str, Any] | None:
        model = self.config.ai_gemini_model
        url = GEMINI_API_TEMPLATE.format(model=model)
        resp = self.http.post(
            url,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self.config.gemini_api_key,
            },
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": 0.1,
                    "maxOutputTokens": 180,
                    "responseMimeType": "application/json",
                },
            },
            timeout=self.config.ai_llm_timeout_seconds,
        )
        if resp.status_code != 200:
            self.logger.warning("Gemini API returned HTTP %s", resp.status_code)
            return None
        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            return None
        parts = candidates[0].get("content", {}).get("parts") or []
        text = "".join(str(p.get("text") or "") for p in parts)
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
        if not news_items:
            return NewsSentimentResult(
                symbol=symbol,
                provider="no_news",
                model="none",
                sentiment_score=0.0,
                confidence=0.3,
                veto=False,
                summary="No recent Alpaca news headlines; relying on Local ML score.",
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

        score = max(-1.0, min(1.0, round(total / max(1.0, len(news_items) * 0.6), 3)))
        veto = score <= -0.50
        tone = "bullish" if score >= 0.20 else ("bearish" if score <= -0.20 else "neutral")
        top_headline = headlines[0][:75] if headlines else ""
        return NewsSentimentResult(
            symbol=symbol,
            provider="lexicon_fallback",
            model="financial-lexicon-v1",
            sentiment_score=score,
            confidence=min(0.85, 0.35 + 0.1 * hits),
            veto=veto,
            summary=f"Local news lexicon ({len(headlines)} headlines, {tone} {score:+.2f}): {top_headline}",
            headlines=headlines,
            timestamp=_utc_now_iso(),
        )

    def analyze(
        self,
        symbol: str,
        strategy_reason: str = "",
        snapshot: IndicatorSnapshot | None = None,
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
            prompt = self._build_llm_prompt(sym, strategy_reason, snapshot, news_items)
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
    """Combines Local ML confidence + LLM news/sentiment into entry approval & position sizing."""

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
        """Train or refresh the local ML model when needed using already-fetched bars."""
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
        # Neutral baseline at 0.55 -> ~1.0x; lower scales down, higher scales up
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

        # 1. Local ML probability (0 tokens)
        ml_prob: float | None = None
        if self.config.ai_ml_enabled:
            ml_prob = self.ml_model.predict_probability(df)

        # 2. LLM / News sentiment gate (only called here, on BUY signals)
        news_res = self.news_analyzer.analyze(
            symbol=sym,
            strategy_reason=strategy_reason,
            snapshot=snapshot,
        )

        # 3. Blend ML confidence and News sentiment
        effective_ml = ml_prob if ml_prob is not None else 0.55
        has_news_signal = news_res.provider in {"gemini", "openai", "lexicon_fallback"}
        if has_news_signal:
            news_prob = (news_res.sentiment_score + 1.0) / 2.0
            combined = round(0.65 * effective_ml + 0.35 * news_prob, 4)
        else:
            combined = round(effective_ml, 4)

        # 4. Gatekeeper veto checks
        approved = True
        veto_reasons: list[str] = []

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
        ml_txt = f"ML={ml_prob * 100:.1f}%" if ml_prob is not None else "ML=warming_up"
        news_txt = (
            f"News={news_res.sentiment_score:+.2f} ({news_res.provider})"
            if has_news_signal
            else f"News={news_res.provider}"
        )

        if approved:
            reason = (
                f"AI APPROVED ({size_mult:.2f}x size) | {ml_txt}, {news_txt}, "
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
            "mode": "Hybrid (Local ML + LLM News Gatekeeper & Sizer)",
            "ml": {
                "enabled": self.config.ai_ml_enabled,
                "ready": meta.ready,
                "model_type": meta.model_type,
                "trained_at": meta.trained_at,
                "samples_total": meta.samples_total,
                "symbols_used": meta.symbols_used,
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
