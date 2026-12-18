"""Configuration management for the autonomous Alpaca paper-trading bot.

Loads settings from environment variables / `.env` and strictly enforces
the Alpaca Paper Trading API endpoint so live accounts can never be touched.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PAPER_TRADING_BASE_URL = "https://paper-api.alpaca.markets"
DEFAULT_WATCHLIST: tuple[str, ...] = (
    "NVDA",
    "AVGO",
    "AAPL",
    "MSFT",
    "AMD",
    "META",
    "TSLA",
    "QQQ",
)


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_watchlist(value: str | None) -> tuple[str, ...]:
    if not value:
        return DEFAULT_WATCHLIST
    symbols = tuple(
        sym.strip().upper()
        for sym in value.split(",")
        if sym.strip()
    )
    return symbols or DEFAULT_WATCHLIST


@dataclass(frozen=True)
class BotConfig:
    """Immutable, validated configuration for the paper-trading bot."""

    # Alpaca Paper API credentials & endpoint
    alpaca_api_key: str = ""
    alpaca_secret_key: str = ""
    alpaca_base_url: str = PAPER_TRADING_BASE_URL
    alpaca_data_feed: str = "iex"

    # Watchlist & scheduling
    watchlist: tuple[str, ...] = field(default_factory=lambda: DEFAULT_WATCHLIST)
    bar_timeframe: str = "1Hour"
    strategy_mode: str = "pullback"
    poll_interval_seconds: int = 30
    poll_interval_minutes: int = 15  # Legacy fallback if POLL_INTERVAL_SECONDS is unset
    bar_refresh_seconds: int = 300
    allow_extended_hours: bool = False
    extended_hours_limit_slippage_pct: float = 0.002
    relax_volume_extended_hours: bool = True
    lookback_days: int = 65

    # Strategy parameters (1H Momentum & Volatility Reversion / 5Min Active Dual)
    bb_window: int = 20
    bb_std_dev: float = 2.0
    rsi_window: int = 14
    rsi_oversold_threshold: float = 32.0
    ema_trend_window: int = 200
    atr_window: int = 14
    rel_volume_window: int = 20
    min_relative_volume: float = 1.0

    # Risk guardrails
    max_trading_capital: float = 0.0  # 0 = use full account equity; >0 = hard virtual capital cap ($)
    risk_per_trade_pct: float = 0.01
    max_position_pct: float = 0.10
    atr_stop_multiplier: float = 2.0
    atr_tp_multiplier: float = 3.0
    max_concurrent_positions: int = 5
    daily_max_loss_pct: float = 0.03
    disable_daily_circuit_breaker: bool = False
    min_entry_price: float = 0.0  # >0 blocks penny stocks below this price ($)
    reentry_cooldown_seconds: int = 0  # >0 prevents rapid re-entry churn on same symbol

    # Persistence, logging & public dashboard publishing
    state_db_path: Path = Path("bot_state.db")
    audit_log_path: Path = Path("trade_audit.log")
    trades_csv_path: Path = Path("trades.csv")
    log_level: str = "INFO"
    github_pages_enabled: bool = True
    github_pages_auto_push: bool = False
    github_pages_push_interval_seconds: int = 120
    github_pages_docs_dir: Path = Path("docs")

    # Hybrid AI Gatekeeper (Local ML confidence + LLM news/sentiment + dynamic sizing)
    ai_enabled: bool = False
    ai_allow_veto: bool = True  # False = supportive sizing mode (news & ML boost/reduce size without blocking)
    ai_ml_enabled: bool = True
    ai_ml_min_confidence: float = 0.48
    ai_min_combined_score: float = 0.50
    ai_ml_retrain_hours: float = 6.0
    ai_model_path: Path = Path("ai_model.joblib")
    ai_llm_enabled: bool = True
    ai_llm_provider: str = "auto"  # "auto", "gemini", "openai", "lexicon"
    ai_gemini_model: str = "gemini-2.5-flash"
    ai_openai_model: str = "gpt-4o-mini"
    ai_llm_veto_threshold: float = -0.45
    ai_news_cache_seconds: int = 900
    ai_llm_timeout_seconds: float = 12.0
    ai_min_size_multiplier: float = 0.50
    ai_max_size_multiplier: float = 1.35
    gemini_api_key: str = ""
    openai_api_key: str = ""

    # Dynamic US Market Screener (discovers top active / top moving stocks automatically)
    dynamic_screener_enabled: bool = False
    dynamic_screener_top: int = 12
    dynamic_screener_refresh_seconds: int = 1800

    # Market-Wide Breaking News & Early High-Volume Breakout Radar ("Suggested Buy" Tracker)
    breakout_radar_enabled: bool = False
    signal_only_mode: bool = False  # True = suggest & track live profit without placing new Alpaca orders
    breakout_sim_stake: float = 1000.0
    breakout_scan_interval_seconds: int = 120

    def __post_init__(self) -> None:
        normalized_url = self.alpaca_base_url.strip().rstrip("/")
        object.__setattr__(self, "alpaca_base_url", normalized_url)
        object.__setattr__(self, "alpaca_data_feed", self.alpaca_data_feed.strip().lower())
        object.__setattr__(self, "bar_timeframe", self.bar_timeframe.strip())
        object.__setattr__(self, "strategy_mode", self.strategy_mode.strip().lower())
        object.__setattr__(self, "state_db_path", Path(self.state_db_path))
        object.__setattr__(self, "audit_log_path", Path(self.audit_log_path))
        object.__setattr__(self, "trades_csv_path", Path(self.trades_csv_path))
        object.__setattr__(self, "github_pages_docs_dir", Path(self.github_pages_docs_dir))
        object.__setattr__(self, "ai_model_path", Path(self.ai_model_path))
        object.__setattr__(self, "ai_llm_provider", self.ai_llm_provider.strip().lower())

        # Strict paper-only guardrail
        if self.alpaca_base_url != PAPER_TRADING_BASE_URL:
            raise ValueError(
                f"Live trading is prohibited. ALPACA_BASE_URL must strictly be "
                f"'{PAPER_TRADING_BASE_URL}', got '{self.alpaca_base_url}'."
            )
        if self.alpaca_data_feed not in {"iex", "sip"}:
            raise ValueError(
                f"ALPACA_DATA_FEED must be 'iex' or 'sip', got '{self.alpaca_data_feed}'."
            )
        if self.bar_timeframe not in {"1Min", "5Min", "15Min", "1Hour"}:
            raise ValueError(
                f"BAR_TIMEFRAME must be one of 1Min, 5Min, 15Min, 1Hour; got '{self.bar_timeframe}'."
            )
        if self.strategy_mode not in {"pullback", "active_dual", "momentum_only"}:
            raise ValueError(
                f"STRATEGY_MODE must be 'pullback', 'active_dual', or 'momentum_only'; got '{self.strategy_mode}'."
            )
        if not self.watchlist:
            raise ValueError("WATCHLIST must contain at least one ticker symbol.")
        if not (0.0 < self.risk_per_trade_pct <= 0.10):
            raise ValueError("RISK_PER_TRADE_PCT must be between 0 and 0.10.")
        if not (0.0 < self.max_position_pct <= 1.0):
            raise ValueError("MAX_POSITION_PCT must be between 0 and 1.0.")
        if self.atr_stop_multiplier <= 0 or self.atr_tp_multiplier <= 0:
            raise ValueError("ATR multipliers must be strictly positive.")
        if self.max_concurrent_positions < 1:
            raise ValueError("MAX_CONCURRENT_POSITIONS must be at least 1.")
        if not (0.0 < self.daily_max_loss_pct < 1.0):
            raise ValueError("DAILY_MAX_LOSS_PCT must be between 0 and 1.0.")
        if self.poll_interval_seconds < 5:
            raise ValueError("POLL_INTERVAL_SECONDS must be at least 5.")
        if self.poll_interval_minutes < 1:
            raise ValueError("POLL_INTERVAL_MINUTES must be at least 1.")
        if self.bar_refresh_seconds < 10:
            raise ValueError("BAR_REFRESH_SECONDS must be at least 10.")
        if not (0.0 <= self.extended_hours_limit_slippage_pct <= 0.05):
            raise ValueError("EXTENDED_HOURS_LIMIT_SLIPPAGE_PCT must be between 0 and 0.05.")
        if self.ai_llm_provider not in {"auto", "gemini", "openai", "lexicon"}:
            raise ValueError("AI_LLM_PROVIDER must be one of auto, gemini, openai, lexicon.")
        if not (0.0 <= self.ai_ml_min_confidence <= 1.0):
            raise ValueError("AI_ML_MIN_CONFIDENCE must be between 0 and 1.")
        if not (0.1 <= self.ai_min_size_multiplier <= self.ai_max_size_multiplier <= 2.0):
            raise ValueError("AI size multipliers must satisfy 0.1 <= min <= max <= 2.0.")

    def validate_credentials(self) -> None:
        """Ensure real API keys are present before initiating live network calls."""
        placeholders = {"", "your_paper_api_key_here", "your_paper_secret_key_here"}
        if (
            self.alpaca_api_key.strip() in placeholders
            or self.alpaca_secret_key.strip() in placeholders
        ):
            raise ValueError(
                "Missing Alpaca Paper API credentials. Copy .env.example to .env and "
                "set ALPACA_API_KEY and ALPACA_SECRET_KEY."
            )

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> "BotConfig":
        """Load configuration from `.env` and process environment variables."""
        if env_file is not None:
            load_dotenv(dotenv_path=env_file, override=False)
        else:
            load_dotenv(override=False)

        poll_minutes = int(os.getenv("POLL_INTERVAL_MINUTES", "15"))
        raw_poll_sec = os.getenv("POLL_INTERVAL_SECONDS")
        poll_seconds = int(raw_poll_sec) if raw_poll_sec is not None else 30

        return cls(
            alpaca_api_key=(
                os.getenv("ALPACA_ACTIVE_API_KEY")
                or os.getenv("ALPACA_10K_API_KEY")
                or os.getenv("ALPACA_PAPER_API_KEY")
                or os.getenv("ALPACA_API_KEY", "")
            ).strip(),
            alpaca_secret_key=(
                os.getenv("ALPACA_ACTIVE_SECRET_KEY")
                or os.getenv("ALPACA_10K_SECRET_KEY")
                or os.getenv("ALPACA_PAPER_SECRET_KEY")
                or os.getenv("ALPACA_SECRET_KEY", "")
            ).strip(),
            alpaca_base_url=os.getenv("ALPACA_BASE_URL", PAPER_TRADING_BASE_URL),
            alpaca_data_feed=os.getenv("ALPACA_DATA_FEED", "iex"),
            watchlist=_parse_watchlist(os.getenv("WATCHLIST")),
            bar_timeframe=os.getenv("BAR_TIMEFRAME", "1Hour"),
            strategy_mode=os.getenv("STRATEGY_MODE", "pullback"),
            poll_interval_seconds=poll_seconds,
            poll_interval_minutes=poll_minutes,
            bar_refresh_seconds=int(os.getenv("BAR_REFRESH_SECONDS", "300")),
            allow_extended_hours=_parse_bool(os.getenv("ALLOW_EXTENDED_HOURS"), False),
            extended_hours_limit_slippage_pct=float(
                os.getenv("EXTENDED_HOURS_LIMIT_SLIPPAGE_PCT", "0.002")
            ),
            relax_volume_extended_hours=_parse_bool(
                os.getenv("RELAX_VOLUME_EXTENDED_HOURS"), True
            ),
            lookback_days=int(os.getenv("LOOKBACK_DAYS", "65")),
            bb_window=int(os.getenv("BB_WINDOW", "20")),
            bb_std_dev=float(os.getenv("BB_STD_DEV", "2.0")),
            rsi_window=int(os.getenv("RSI_WINDOW", "14")),
            rsi_oversold_threshold=float(os.getenv("RSI_OVERSOLD_THRESHOLD", "32.0")),
            ema_trend_window=int(os.getenv("EMA_TREND_WINDOW", "200")),
            atr_window=int(os.getenv("ATR_WINDOW", "14")),
            rel_volume_window=int(os.getenv("REL_VOLUME_WINDOW", "20")),
            min_relative_volume=float(os.getenv("MIN_RELATIVE_VOLUME", "1.0")),
            max_trading_capital=float(os.getenv("MAX_TRADING_CAPITAL", "0")),
            risk_per_trade_pct=float(os.getenv("RISK_PER_TRADE_PCT", "0.01")),
            max_position_pct=float(os.getenv("MAX_POSITION_PCT", "0.10")),
            atr_stop_multiplier=float(os.getenv("ATR_STOP_MULTIPLIER", "2.0")),
            atr_tp_multiplier=float(os.getenv("ATR_TP_MULTIPLIER", "3.0")),
            max_concurrent_positions=int(os.getenv("MAX_CONCURRENT_POSITIONS", "5")),
            daily_max_loss_pct=float(os.getenv("DAILY_MAX_LOSS_PCT", "0.03")),
            disable_daily_circuit_breaker=_parse_bool(
                os.getenv("DISABLE_DAILY_CIRCUIT_BREAKER"), False
            ),
            min_entry_price=float(os.getenv("MIN_ENTRY_PRICE", "0")),
            reentry_cooldown_seconds=int(os.getenv("REENTRY_COOLDOWN_SECONDS", "0")),
            state_db_path=Path(os.getenv("STATE_DB_PATH", "bot_state.db")),
            audit_log_path=Path(os.getenv("AUDIT_LOG_PATH", "trade_audit.log")),
            trades_csv_path=Path(os.getenv("TRADES_CSV_PATH", "trades.csv")),
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
            github_pages_enabled=_parse_bool(os.getenv("GITHUB_PAGES_ENABLED"), True),
            github_pages_auto_push=_parse_bool(os.getenv("GITHUB_PAGES_AUTO_PUSH"), False),
            github_pages_push_interval_seconds=int(
                os.getenv("GITHUB_PAGES_PUSH_INTERVAL_SECONDS", "120")
            ),
            github_pages_docs_dir=Path(os.getenv("GITHUB_PAGES_DOCS_DIR", "docs")),
            ai_enabled=_parse_bool(os.getenv("AI_ENABLED"), True),
            ai_allow_veto=_parse_bool(os.getenv("AI_ALLOW_VETO"), True),
            ai_ml_enabled=_parse_bool(os.getenv("AI_ML_ENABLED"), True),
            ai_ml_min_confidence=float(os.getenv("AI_ML_MIN_CONFIDENCE", "0.48")),
            ai_min_combined_score=float(os.getenv("AI_MIN_COMBINED_SCORE", "0.50")),
            ai_ml_retrain_hours=float(os.getenv("AI_ML_RETRAIN_HOURS", "6.0")),
            ai_model_path=Path(os.getenv("AI_MODEL_PATH", "ai_model.joblib")),
            ai_llm_enabled=_parse_bool(os.getenv("AI_LLM_ENABLED"), True),
            ai_llm_provider=os.getenv("AI_LLM_PROVIDER", "auto"),
            ai_gemini_model=os.getenv("AI_GEMINI_MODEL", "gemini-2.5-flash"),
            ai_openai_model=os.getenv("AI_OPENAI_MODEL", "gpt-4o-mini"),
            ai_llm_veto_threshold=float(os.getenv("AI_LLM_VETO_THRESHOLD", "-0.45")),
            ai_news_cache_seconds=int(os.getenv("AI_NEWS_CACHE_SECONDS", "900")),
            ai_llm_timeout_seconds=float(os.getenv("AI_LLM_TIMEOUT_SECONDS", "12.0")),
            ai_min_size_multiplier=float(os.getenv("AI_MIN_SIZE_MULTIPLIER", "0.50")),
            ai_max_size_multiplier=float(os.getenv("AI_MAX_SIZE_MULTIPLIER", "1.35")),
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
            dynamic_screener_enabled=_parse_bool(os.getenv("DYNAMIC_SCREENER_ENABLED"), False),
            dynamic_screener_top=int(os.getenv("DYNAMIC_SCREENER_TOP", "12")),
            dynamic_screener_refresh_seconds=int(
                os.getenv("DYNAMIC_SCREENER_REFRESH_SECONDS", "1800")
            ),
            breakout_radar_enabled=_parse_bool(os.getenv("BREAKOUT_RADAR_ENABLED"), False),
            signal_only_mode=_parse_bool(os.getenv("SIGNAL_ONLY_MODE"), False),
            breakout_sim_stake=float(os.getenv("BREAKOUT_SIM_STAKE", "1000.0")),
            breakout_scan_interval_seconds=int(
                os.getenv("BREAKOUT_SCAN_INTERVAL_SECONDS", "120")
            ),
        )
