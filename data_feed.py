"""Live/historical 1-hour OHLCV market data feed powered by alpaca-py."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Sequence

import pandas as pd
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockSnapshotRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

from config import BotConfig

REQUIRED_OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")

TIMEFRAME_MAP: dict[str, tuple[TimeFrame, str]] = {
    "1Min": (TimeFrame(1, TimeFrameUnit.Minute), "1min"),
    "5Min": (TimeFrame(5, TimeFrameUnit.Minute), "5min"),
    "15Min": (TimeFrame(15, TimeFrameUnit.Minute), "15min"),
    "1Hour": (TimeFrame.Hour, "1h"),
}


@dataclass(frozen=True)
class LiveQuoteSnapshot:
    """Real-time trade and bid/ask quote snapshot for a single ticker."""

    symbol: str
    price: float
    bid: float | None = None
    ask: float | None = None
    timestamp: datetime | None = None
    feed: str = "iex"


class MarketDataFeed:
    """Polls OHLCV bars (1Min/5Min/15Min/1Hour) and real-time trade/quote snapshots from Alpaca."""

    def __init__(
        self,
        config: BotConfig,
        data_client: StockHistoricalDataClient | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.logger = logger or logging.getLogger("trading_bot.data_feed")
        if data_client is not None:
            self._client = data_client
        else:
            config.validate_credentials()
            self._client = StockHistoricalDataClient(
                api_key=config.alpaca_api_key,
                secret_key=config.alpaca_secret_key,
            )

    @property
    def _feed_enum(self) -> DataFeed:
        return DataFeed.SIP if self.config.alpaca_data_feed == "sip" else DataFeed.IEX

    @property
    def _timeframe_spec(self) -> tuple[TimeFrame, str]:
        return TIMEFRAME_MAP.get(self.config.bar_timeframe, (TimeFrame.Hour, "1h"))

    @property
    def pandas_freq(self) -> str:
        return self._timeframe_spec[1]

    def fetch_hourly_bars(
        self,
        symbols: Sequence[str] | None = None,
        lookback_days: int | None = None,
        end_time: datetime | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Fetch OHLCV bars for all watchlist tickers using `config.bar_timeframe`.

        (Kept method name `fetch_hourly_bars` for backwards compatibility with existing callers/tests.)
        """
        target_symbols = [s.strip().upper() for s in (symbols or self.config.watchlist)]
        if not target_symbols:
            return {}

        days = lookback_days if lookback_days is not None else self.config.lookback_days
        end_dt = end_time or datetime.now(timezone.utc)
        if end_dt.tzinfo is None:
            end_dt = end_dt.replace(tzinfo=timezone.utc)
        start_dt = end_dt - timedelta(days=days)

        tf_enum, _ = self._timeframe_spec
        request = StockBarsRequest(
            symbol_or_symbols=target_symbols,
            timeframe=tf_enum,
            start=start_dt,
            end=end_dt,
            feed=self._feed_enum,
            adjustment=Adjustment.SPLIT,
        )

        self.logger.debug(
            "Polling %s bars for %d symbols (%s to %s, feed=%s)",
            self.config.bar_timeframe,
            len(target_symbols),
            start_dt.isoformat(),
            end_dt.isoformat(),
            self.config.alpaca_data_feed,
        )

        raw_bars = self._client.get_stock_bars(request)
        return self._normalize_barset(raw_bars, target_symbols)

    def fetch_live_snapshots(
        self,
        symbols: Sequence[str] | None = None,
        use_overnight_feed: bool = False,
        reference_time: datetime | None = None,
        max_age_hours: float | None = 4.0,
    ) -> dict[str, LiveQuoteSnapshot]:
        """Fetch live real-time trade & quote snapshots.

        Uses `DataFeed.OVERNIGHT` during the 8:00 PM – 4:00 AM ET overnight session
        for fresh overnight prints/quotes, and the configured feed (`IEX`/`SIP`) otherwise.
        Automatically drops stale snapshots older than `max_age_hours` relative to `reference_time`.
        """
        target_symbols = [s.strip().upper() for s in (symbols or self.config.watchlist)]
        if not target_symbols:
            return {}

        feed_enum = (
            DataFeed.OVERNIGHT
            if use_overnight_feed and hasattr(DataFeed, "OVERNIGHT")
            else self._feed_enum
        )
        req = StockSnapshotRequest(symbol_or_symbols=target_symbols, feed=feed_enum)
        try:
            raw = self._client.get_stock_snapshot(req)
        except Exception as exc:
            self.logger.warning("Live snapshot fetch failed (feed=%s): %s", feed_enum.value, exc)
            return {}

        if not isinstance(raw, dict):
            return {}

        ref_utc = reference_time or datetime.now(timezone.utc)
        if ref_utc.tzinfo is None:
            ref_utc = ref_utc.replace(tzinfo=timezone.utc)
        else:
            ref_utc = ref_utc.astimezone(timezone.utc)

        snapshots: dict[str, LiveQuoteSnapshot] = {}
        for sym in target_symbols:
            item = raw.get(sym)
            if item is None:
                continue
            latest_trade = getattr(item, "latest_trade", None)
            latest_quote = getattr(item, "latest_quote", None)

            bid_val = getattr(latest_quote, "bid_price", None) if latest_quote else None
            ask_val = getattr(latest_quote, "ask_price", None) if latest_quote else None
            bid = float(bid_val) if bid_val is not None and float(bid_val) > 0 else None
            ask = float(ask_val) if ask_val is not None and float(ask_val) > 0 else None

            trade_price = getattr(latest_trade, "price", None) if latest_trade else None
            trade_ts = getattr(latest_trade, "timestamp", None) if latest_trade else None
            quote_ts = getattr(latest_quote, "timestamp", None) if latest_quote else None

            if isinstance(trade_ts, datetime):
                trade_ts = trade_ts.replace(tzinfo=timezone.utc) if trade_ts.tzinfo is None else trade_ts.astimezone(timezone.utc)
            else:
                trade_ts = None
            if isinstance(quote_ts, datetime):
                quote_ts = quote_ts.replace(tzinfo=timezone.utc) if quote_ts.tzinfo is None else quote_ts.astimezone(timezone.utc)
            else:
                quote_ts = None

            # Prefer tight live bid/ask midpoint when quote is fresher than last print
            tight_quote = (
                bid is not None
                and ask is not None
                and ask >= bid
                and ((ask - bid) / bid) <= 0.01
            )
            if tight_quote and quote_ts and (trade_ts is None or quote_ts > trade_ts):
                price = round((bid + ask) / 2.0, 4)
                ts = quote_ts
            elif trade_price is not None and float(trade_price) > 0:
                price = float(trade_price)
                ts = trade_ts or quote_ts or ref_utc
            elif bid is not None and ask is not None:
                price = round((bid + ask) / 2.0, 4)
                ts = quote_ts or ref_utc
            elif bid is not None:
                price = bid
                ts = quote_ts or ref_utc
            elif ask is not None:
                price = ask
                ts = quote_ts or ref_utc
            else:
                continue

            # Drop stale quotes (e.g., 12-day-old overnight quotes on illiquid leveraged ETFs)
            if max_age_hours is not None and (ref_utc - ts) > timedelta(hours=max_age_hours):
                self.logger.debug(
                    "Ignoring stale %s snapshot for %s (ts=%s, ref=%s)",
                    feed_enum.value,
                    sym,
                    ts.isoformat(),
                    ref_utc.isoformat(),
                )
                continue

            snapshots[sym] = LiveQuoteSnapshot(
                symbol=sym,
                price=price,
                bid=bid,
                ask=ask,
                timestamp=ts,
                feed=feed_enum.value,
            )

        return snapshots

    @staticmethod
    def merge_live_snapshot_into_bars(
        df: pd.DataFrame | None,
        snapshot: LiveQuoteSnapshot | None,
        freq: str = "1h",
    ) -> pd.DataFrame:
        """Inject a live real-time trade price into the latest (or new in-progress) candle.

        Strictly ignores stale snapshots whose timestamp is older than the last historical bar
        (prevents stale overnight prints like 12-day-old leveraged ETF quotes from corrupting bars).
        """
        if df is None or df.empty:
            return pd.DataFrame()
        if snapshot is None or snapshot.price <= 0:
            return df

        last_ts = pd.Timestamp(df.index[-1]).tz_convert("UTC")
        snap_ts = pd.Timestamp(snapshot.timestamp or datetime.now(timezone.utc)).tz_convert("UTC")

        # Stale snapshot guard: reject snapshots older than the latest historical bar
        if snap_ts < last_ts:
            return df

        out = df.copy()
        snap_bucket = snap_ts.floor(freq)
        last_bucket = last_ts.floor(freq)

        price = float(snapshot.price)
        if snap_bucket > last_bucket:
            prev_close = float(out["close"].iloc[-1])
            new_row = pd.DataFrame(
                {
                    "open": [prev_close],
                    "high": [max(prev_close, price)],
                    "low": [min(prev_close, price)],
                    "close": [price],
                    "volume": [0.0],
                },
                index=pd.DatetimeIndex([snap_bucket], name=out.index.name),
            )
            out = pd.concat([out, new_row])
        else:
            out.iloc[-1, out.columns.get_loc("close")] = price
            out.iloc[-1, out.columns.get_loc("high")] = max(
                float(out["high"].iloc[-1]), price
            )
            out.iloc[-1, out.columns.get_loc("low")] = min(
                float(out["low"].iloc[-1]), price
            )
        return out

    def _normalize_barset(
        self, raw_bars: object, target_symbols: list[str]
    ) -> dict[str, pd.DataFrame]:
        """Convert alpaca-py BarSet (or mocked dict) into clean per-symbol DataFrames."""
        result: dict[str, pd.DataFrame] = {sym: pd.DataFrame() for sym in target_symbols}

        if raw_bars is None:
            return result

        # Support direct dict[str, DataFrame] for lightweight mocks
        if isinstance(raw_bars, dict):
            for sym in target_symbols:
                df = raw_bars.get(sym)
                if isinstance(df, pd.DataFrame) and not df.empty:
                    result[sym] = self._clean_symbol_df(df)
            return result

        bar_df = getattr(raw_bars, "df", None)
        if bar_df is None or bar_df.empty:
            return result

        if isinstance(bar_df.index, pd.MultiIndex) and "symbol" in bar_df.index.names:
            available_symbols = set(bar_df.index.get_level_values("symbol").unique())
            for sym in target_symbols:
                if sym in available_symbols:
                    sym_df = bar_df.xs(sym, level="symbol").copy()
                    result[sym] = self._clean_symbol_df(sym_df)
                else:
                    self.logger.warning("No 1H bars returned for %s", sym)
        elif len(target_symbols) == 1:
            result[target_symbols[0]] = self._clean_symbol_df(bar_df.copy())
        elif "symbol" in bar_df.columns:
            for sym in target_symbols:
                sym_df = bar_df.loc[bar_df["symbol"] == sym].copy()
                if not sym_df.empty:
                    result[sym] = self._clean_symbol_df(sym_df)
                else:
                    self.logger.warning("No 1H bars returned for %s", sym)

        return result

    @staticmethod
    def _clean_symbol_df(df: pd.DataFrame) -> pd.DataFrame:
        cleaned = df.copy()
        cleaned.columns = [str(col).lower() for col in cleaned.columns]

        if "timestamp" in cleaned.columns:
            cleaned["timestamp"] = pd.to_datetime(cleaned["timestamp"], utc=True)
            cleaned = cleaned.set_index("timestamp")
        elif not isinstance(cleaned.index, pd.DatetimeIndex):
            cleaned.index = pd.to_datetime(cleaned.index, utc=True)
        elif cleaned.index.tz is None:
            cleaned.index = cleaned.index.tz_localize("UTC")
        else:
            cleaned.index = cleaned.index.tz_convert("UTC")

        missing = [c for c in REQUIRED_OHLCV_COLUMNS if c not in cleaned.columns]
        if missing:
            raise ValueError(f"OHLCV DataFrame missing required columns: {missing}")

        cleaned = cleaned[list(REQUIRED_OHLCV_COLUMNS)].astype(float)
        cleaned = cleaned[~cleaned.index.duplicated(keep="last")]
        cleaned = cleaned.sort_index()
        cleaned = cleaned.dropna(subset=["open", "high", "low", "close", "volume"])
        cleaned = cleaned[cleaned["close"] > 0]
        return cleaned

    def fetch_dynamic_screener_symbols(
        self, top: int = 12, min_price: float = 3.0
    ) -> list[str]:
        """Discover live most-active & top-moving US equities via Alpaca Screener API."""
        import requests

        if not self.config.alpaca_api_key or not self.config.alpaca_secret_key:
            return []
        headers = {
            "APCA-API-KEY-ID": self.config.alpaca_api_key,
            "APCA-API-SECRET-KEY": self.config.alpaca_secret_key,
        }
        discovered: list[str] = []
        seen: set[str] = set()

        def _is_clean_ticker(sym: str) -> bool:
            s = sym.strip().upper()
            if not s or not s.isalpha() or len(s) > 4:
                return False
            return True

        endpoints = [
            ("https://data.alpaca.markets/v1beta1/screener/stocks/most-actives", "most_actives", top),
            ("https://data.alpaca.markets/v1beta1/screener/stocks/movers", "gainers", max(6, top // 2)),
        ]
        for url, key, limit in endpoints:
            try:
                resp = requests.get(url, params={"top": limit}, headers=headers, timeout=6)
                if resp.status_code != 200:
                    continue
                items = resp.json().get(key) or []
                for item in items:
                    sym = str(item.get("symbol") or "").strip().upper()
                    price = float(item.get("price") or 0.0)
                    if not _is_clean_ticker(sym) or sym in seen:
                        continue
                    if price > 0 and price < min_price:
                        continue
                    seen.add(sym)
                    discovered.append(sym)
                    if len(discovered) >= top:
                        return discovered
            except Exception as exc:
                self.logger.debug("Screener endpoint %s skipped: %s", key, exc)

        return discovered
