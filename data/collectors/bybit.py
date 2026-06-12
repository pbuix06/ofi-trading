"""
Async Bybit V5 linear-perp data collector.

Subscribes to orderbook.200 + publicTrade + tickers for each symbol.
Writes rotating daily Parquet via DailyParquetWriter.

Run:  python -m data.collectors.bybit
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import TYPE_CHECKING

import websockets
from websockets.exceptions import ConnectionClosed

from configs.settings import TradingEnv, get_settings

from ._parquet import DailyParquetWriter

if TYPE_CHECKING:
    pass

log = logging.getLogger(__name__)


class BookGapError(RuntimeError):
    """Raised on a detected sequence gap to force a reconnect + fresh snapshot.

    A distinct type so the run loop can log it as a routine warning rather than
    an unexpected-error traceback — over a multi-day run, gaps happen and would
    otherwise flood the logs and bury real failures.
    """


# ── Constants ────────────────────────────────────────────────────────────────

# Public market-data streams.  IMPORTANT: Bybit's demo-trading host
# (stream-demo.bybit.com) only serves PRIVATE streams (orders/positions/wallet)
# — it has no public order-book/trade feed and returns HTTP 404.  Public data
# needs no auth, so demo trading collects from the MAINNET public stream; only
# the trading/private side ever points at the demo host.
_PUBLIC_WS_URLS = {
    TradingEnv.MAINNET: "wss://stream.bybit.com/v5/public/linear",
    TradingEnv.TESTNET: "wss://stream-testnet.bybit.com/v5/public/linear",
}


def public_ws_url(env: TradingEnv) -> str:
    """
    Resolve the public market-data WebSocket URL for a trading environment.

    DEMO has no public stream, so it falls back to the mainnet public feed (real
    market data — demo only changes where *orders* are routed).
    """
    if env == TradingEnv.TESTNET:
        return _PUBLIC_WS_URLS[TradingEnv.TESTNET]
    # MAINNET and DEMO both use the mainnet public market-data stream.
    return _PUBLIC_WS_URLS[TradingEnv.MAINNET]


SYMBOLS = ["BTCUSDT", "ETHUSDT"]
BOOK_DEPTH = 200
RECONNECT_BASE = 1.0  # seconds
RECONNECT_MAX = 60.0
PING_INTERVAL = 20  # seconds


# ── Order book state ─────────────────────────────────────────────────────────


class OrderBook:
    """Maintains bid/ask price→qty mapping from Bybit V5 orderbook stream."""

    def __init__(self, symbol: str) -> None:
        self.symbol = symbol
        self.bids: dict[str, float] = {}
        self.asks: dict[str, float] = {}
        self.last_seq: int = -1
        self.initialised = False

    def apply_snapshot(self, bids: list[list[str]], asks: list[list[str]], seq: int) -> None:
        self.bids = {px: float(qty) for px, qty in bids}
        self.asks = {px: float(qty) for px, qty in asks}
        self.last_seq = seq
        self.initialised = True

    def apply_delta(self, bids: list[list[str]], asks: list[list[str]], seq: int) -> None:
        for px, qty in bids:
            fqty = float(qty)
            if fqty == 0.0:
                self.bids.pop(px, None)
            else:
                self.bids[px] = fqty
        for px, qty in asks:
            fqty = float(qty)
            if fqty == 0.0:
                self.asks.pop(px, None)
            else:
                self.asks[px] = fqty
        self.last_seq = seq

    def best_bid(self) -> float | None:
        return max((float(p) for p in self.bids), default=None)

    def best_ask(self) -> float | None:
        return min((float(p) for p in self.asks), default=None)

    def is_crossed(self) -> bool:
        bb, ba = self.best_bid(), self.best_ask()
        return bb is not None and ba is not None and bb >= ba

    def reset(self) -> None:
        self.bids.clear()
        self.asks.clear()
        self.last_seq = -1
        self.initialised = False


# ── Sequence gap tracker ──────────────────────────────────────────────────────


class GapTracker:
    """Detects missing messages from a monotone sequence field."""

    def __init__(self) -> None:
        self._last: int = -1

    def check(self, seq: int) -> bool:
        """Return True (and log) if a gap was detected."""
        if self._last == -1:
            self._last = seq
            return False
        gap = seq - self._last - 1
        self._last = seq
        if gap > 0:
            log.warning("Sequence gap of %d detected (prev=%d curr=%d)", gap, self._last - gap, seq)
            return True
        return False

    def seed(self, seq: int) -> None:
        """
        Set the baseline sequence without gap-checking (e.g. from a fresh
        snapshot).  The next delta is then expected at ``seq + 1``, so a jump
        between the snapshot and the first delta is correctly caught.
        """
        self._last = seq

    def reset(self) -> None:
        self._last = -1


# ── Main collector ────────────────────────────────────────────────────────────


class BybitCollector:
    def __init__(
        self,
        symbols: list[str] = SYMBOLS,
        data_dir: str = "data/parquet",
    ) -> None:
        cfg = get_settings()
        self._url = public_ws_url(cfg.env)
        self._symbols = symbols
        self._data_dir = data_dir
        self._writers: dict[str, DailyParquetWriter] = {}

    async def run(self) -> None:
        tasks = [self._run_symbol(sym) for sym in self._symbols]
        try:
            await asyncio.gather(*tasks)
        finally:
            # Guaranteed final flush on shutdown (Ctrl-C / cancellation).  The
            # per-task finally is not reliable when gather cancels children
            # mid-flight, so flush every writer here from refs we hold directly.
            for w in self._writers.values():
                try:
                    w.flush()
                except Exception:
                    log.exception("Final flush failed")

    async def _run_symbol(self, symbol: str) -> None:
        writer = DailyParquetWriter(self._data_dir, "bybit", symbol)
        self._writers[symbol] = writer  # registered so run() can flush on shutdown
        book = OrderBook(symbol)
        gap = GapTracker()
        backoff = RECONNECT_BASE

        while True:
            try:
                log.info("Connecting for %s → %s", symbol, self._url)
                async with websockets.connect(
                    self._url,
                    ping_interval=PING_INTERVAL,
                    ping_timeout=10,
                    max_size=2**22,  # 4 MB
                ) as ws:
                    book.reset()
                    gap.reset()
                    backoff = RECONNECT_BASE

                    await self._subscribe(ws, symbol)
                    async for raw in ws:
                        local_ts_us = time.time_ns() // 1_000
                        try:
                            self._handle(raw, symbol, local_ts_us, writer, book, gap)
                        except (json.JSONDecodeError, KeyError, ValueError, TypeError):
                            # Transient parse errors: log and keep running.
                            # RuntimeError (seq gap) is NOT caught here — it
                            # propagates to the outer loop to force reconnect.
                            log.exception("Parse error for %s", symbol)

            except BookGapError as exc:
                # Routine on a live stream — resync via a fresh snapshot, no traceback.
                log.warning("%s sequence gap (%s), reconnecting", symbol, exc)
            except ConnectionClosed as exc:
                log.warning(
                    "%s connection closed (%s), reconnecting in %.1fs", symbol, exc, backoff
                )
            except Exception:
                log.exception("Unexpected error for %s, reconnecting in %.1fs", symbol, backoff)
            finally:
                writer.flush()

            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, RECONNECT_MAX)

    async def _subscribe(self, ws, symbol: str) -> None:
        topics = [
            f"orderbook.{BOOK_DEPTH}.{symbol}",
            f"publicTrade.{symbol}",
            f"tickers.{symbol}",
        ]
        await ws.send(json.dumps({"op": "subscribe", "args": topics}))

    def _handle(
        self,
        raw: str,
        symbol: str,
        local_ts_us: int,
        writer: DailyParquetWriter,
        book: OrderBook,
        gap: GapTracker,
    ) -> None:
        msg = json.loads(raw)

        # Ignore ping/pong and subscription confirmations
        if "op" in msg or "ret_msg" in msg:
            return

        topic: str = msg.get("topic", "")
        exch_ts_us: int = msg.get("ts", 0) * 1_000  # ms → μs
        data = msg.get("data", {})
        msg_type: str = msg.get("type", "")

        if topic.startswith("orderbook."):
            self._handle_depth(msg, exch_ts_us, local_ts_us, symbol, writer, book, gap, msg_type)

        elif topic.startswith("publicTrade."):
            self._handle_trades(data, exch_ts_us, local_ts_us, symbol, writer)

        elif topic.startswith("tickers."):
            self._handle_ticker(data, exch_ts_us, local_ts_us, symbol, writer)

    def _handle_depth(
        self,
        msg: dict,
        exch_ts_us: int,
        local_ts_us: int,
        symbol: str,
        writer: DailyParquetWriter,
        book: OrderBook,
        gap: GapTracker,
        msg_type: str,
    ) -> None:
        data = msg.get("data", {})
        # Orderbook continuity uses data."u" (updateId): +1 per delta, resets on
        # snapshot.  NOT top-level "seq" (absent here → 0, which silently dead-ends
        # gap detection) and NOT data."seq" (a global cross-topic counter that
        # jumps ~1000s between messages and would flag false gaps every tick).
        seq: int = data.get("u", 0)
        bids: list = data.get("b", [])
        asks: list = data.get("a", [])
        is_snapshot = msg_type == "snapshot"

        if is_snapshot:
            book.apply_snapshot(bids, asks, seq)
            gap.seed(seq)  # next delta must be seq+1; seeding catches a snapshot→delta gap
        else:
            if gap.check(seq):
                # Gap detected — stale book until next snapshot; request reconnect
                # by raising so the outer loop reconnects and gets a fresh snapshot
                raise BookGapError(f"Gap on {symbol} seq={seq}, reconnecting")
            book.apply_delta(bids, asks, seq)

        if book.is_crossed():
            log.warning("Crossed book on %s after seq=%d", symbol, seq)

        rows = []
        for px, qty in bids:
            rows.append(
                {
                    "exchange": "bybit",
                    "symbol": symbol,
                    "timestamp": exch_ts_us,
                    "local_timestamp": local_ts_us,
                    "is_snapshot": is_snapshot,
                    "side": "bid",
                    "price": float(px),
                    "amount": float(qty),
                }
            )
        for px, qty in asks:
            rows.append(
                {
                    "exchange": "bybit",
                    "symbol": symbol,
                    "timestamp": exch_ts_us,
                    "local_timestamp": local_ts_us,
                    "is_snapshot": is_snapshot,
                    "side": "ask",
                    "price": float(px),
                    "amount": float(qty),
                }
            )
        writer.append_depth(rows)

    def _handle_trades(
        self,
        trades: list[dict],
        exch_ts_us: int,
        local_ts_us: int,
        symbol: str,
        writer: DailyParquetWriter,
    ) -> None:
        rows = []
        for t in trades:
            rows.append(
                {
                    "exchange": "bybit",
                    "symbol": symbol,
                    "timestamp": int(t["T"]) * 1_000,  # ms → μs, use trade ts
                    "local_timestamp": local_ts_us,
                    "id": str(t.get("i", "")),
                    "side": "buy" if t["S"] == "Buy" else "sell",
                    "price": float(t["p"]),
                    "amount": float(t["v"]),
                }
            )
        writer.append_trades(rows)

    def _handle_ticker(
        self,
        data: dict,
        exch_ts_us: int,
        local_ts_us: int,
        symbol: str,
        writer: DailyParquetWriter,
    ) -> None:
        bid_px = data.get("bid1Price")
        ask_px = data.get("ask1Price")
        bid_qty = data.get("bid1Size")
        ask_qty = data.get("ask1Size")

        # Partial tickers (delta updates) may omit some fields
        if None in (bid_px, ask_px, bid_qty, ask_qty):
            return
        if not all(str(v) for v in (bid_px, ask_px, bid_qty, ask_qty)):
            return

        writer.append_book_ticker(
            [
                {
                    "exchange": "bybit",
                    "symbol": symbol,
                    "timestamp": exch_ts_us,
                    "local_timestamp": local_ts_us,
                    "ask_amount": float(ask_qty),
                    "ask_price": float(ask_px),
                    "bid_price": float(bid_px),
                    "bid_amount": float(bid_qty),
                }
            ]
        )


# ── Entry point ───────────────────────────────────────────────────────────────


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    cfg = get_settings()
    log.info("Starting collector env=%s symbols=%s", cfg.env, SYMBOLS)
    collector = BybitCollector(data_dir=cfg.data_dir)
    asyncio.run(collector.run())


if __name__ == "__main__":
    main()
