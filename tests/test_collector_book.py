"""
Unit tests for OrderBook and GapTracker.

These run without any network connection — all inputs are synthetic.
"""

from __future__ import annotations

import pytest

from configs.settings import TradingEnv
from data.collectors.bybit import GapTracker, OrderBook, public_ws_url

# ── Public WS URL resolver ────────────────────────────────────────────────────


class TestPublicWsUrl:
    def test_mainnet(self):
        assert public_ws_url(TradingEnv.MAINNET) == "wss://stream.bybit.com/v5/public/linear"

    def test_testnet(self):
        url = public_ws_url(TradingEnv.TESTNET)
        assert url == "wss://stream-testnet.bybit.com/v5/public/linear"

    def test_demo_falls_back_to_mainnet_public(self):
        # Bybit demo host has no public stream (404) → must use mainnet public.
        url = public_ws_url(TradingEnv.DEMO)
        assert url == "wss://stream.bybit.com/v5/public/linear"
        assert "stream-demo" not in url


# ── OrderBook ─────────────────────────────────────────────────────────────────


class TestOrderBook:
    def test_apply_snapshot_sets_state(self):
        book = OrderBook("BTCUSDT")
        book.apply_snapshot(
            bids=[["29000.00", "1.5"], ["28999.00", "2.0"]],
            asks=[["29001.00", "0.5"], ["29002.00", "1.0"]],
            seq=1,
        )
        assert book.initialised
        assert book.bids["29000.00"] == 1.5
        assert book.asks["29001.00"] == 0.5
        assert book.last_seq == 1

    def test_best_bid_ask(self):
        book = OrderBook("BTCUSDT")
        book.apply_snapshot(
            bids=[["29000.00", "1.0"], ["28990.00", "2.0"]],
            asks=[["29010.00", "1.0"], ["29020.00", "2.0"]],
            seq=1,
        )
        assert book.best_bid() == pytest.approx(29000.0)
        assert book.best_ask() == pytest.approx(29010.0)

    def test_delta_add_and_modify(self):
        book = OrderBook("BTCUSDT")
        book.apply_snapshot(
            bids=[["29000.00", "1.0"]],
            asks=[["29001.00", "0.5"]],
            seq=1,
        )
        # Modify existing bid, add new ask level
        book.apply_delta(
            bids=[["29000.00", "3.0"]],
            asks=[["29001.50", "0.8"]],
            seq=2,
        )
        assert book.bids["29000.00"] == pytest.approx(3.0)
        assert book.asks["29001.50"] == pytest.approx(0.8)

    def test_delta_removes_level_when_qty_zero(self):
        book = OrderBook("BTCUSDT")
        book.apply_snapshot(
            bids=[["29000.00", "1.0"], ["28999.00", "2.0"]],
            asks=[["29001.00", "0.5"]],
            seq=1,
        )
        book.apply_delta(bids=[["28999.00", "0"]], asks=[], seq=2)
        assert "28999.00" not in book.bids
        assert "29000.00" in book.bids  # untouched

    def test_not_crossed_normal_book(self):
        book = OrderBook("BTCUSDT")
        book.apply_snapshot(
            bids=[["29000.00", "1.0"]],
            asks=[["29001.00", "0.5"]],
            seq=1,
        )
        assert not book.is_crossed()

    def test_crossed_book_detected(self):
        book = OrderBook("BTCUSDT")
        book.apply_snapshot(
            bids=[["29005.00", "1.0"]],
            asks=[["29001.00", "0.5"]],  # ask < bid → crossed
            seq=1,
        )
        assert book.is_crossed()

    def test_reset_clears_state(self):
        book = OrderBook("BTCUSDT")
        book.apply_snapshot(bids=[["29000.00", "1.0"]], asks=[["29001.00", "0.5"]], seq=5)
        book.reset()
        assert not book.initialised
        assert book.bids == {}
        assert book.asks == {}
        assert book.last_seq == -1

    def test_snapshot_replaces_previous_book(self):
        book = OrderBook("BTCUSDT")
        book.apply_snapshot(bids=[["29000.00", "1.0"]], asks=[["29001.00", "0.5"]], seq=1)
        # Second snapshot (e.g. after reconnect) must fully replace
        book.apply_snapshot(bids=[["28500.00", "5.0"]], asks=[["28501.00", "3.0"]], seq=100)
        assert "29000.00" not in book.bids
        assert book.bids["28500.00"] == pytest.approx(5.0)

    def test_empty_book_returns_none_bbo(self):
        book = OrderBook("BTCUSDT")
        assert book.best_bid() is None
        assert book.best_ask() is None


# ── GapTracker ────────────────────────────────────────────────────────────────


class TestGapTracker:
    def test_no_gap_sequential(self):
        g = GapTracker()
        assert not g.check(100)
        assert not g.check(101)
        assert not g.check(102)

    def test_gap_detected(self):
        g = GapTracker()
        g.check(100)
        assert g.check(105)  # skipped 101-104

    def test_first_message_never_gap(self):
        g = GapTracker()
        assert not g.check(999_999)  # any seq on first call

    def test_reset_forgets_last_seq(self):
        g = GapTracker()
        g.check(100)
        g.reset()
        # After reset the next message should not trigger a gap
        assert not g.check(200)

    def test_consecutive_non_gap(self):
        g = GapTracker()
        g.check(0)
        for i in range(1, 50):
            assert not g.check(i), f"False gap at seq={i}"


class TestGapCausesReconnect:
    """
    The collector must re-raise RuntimeError on a sequence gap so the outer
    reconnect loop fires.  Verify that the exception is NOT swallowed by the
    inner parse-error handler (which only catches JSON/type errors).

    Messages mirror the REAL Bybit V5 shape: the orderbook sequence lives in
    ``data.u`` (updateId, +1 per delta); there is NO top-level ``seq``.  A prior
    version read top-level ``seq`` → always 0 → gap detection silently dead, so
    these tests use realistic messages to lock the fix.
    """

    @staticmethod
    def _ob_msg(msg_type: str, u: int, bids=None, asks=None) -> str:
        import json

        return json.dumps(
            {
                "topic": "orderbook.200.BTCUSDT",
                "type": msg_type,
                "ts": 1_717_200_000_000,
                "cts": 1_717_200_000_000,
                "data": {"s": "BTCUSDT", "b": bids or [], "a": asks or [], "u": u, "seq": 9_999},
            }
        )

    def _fresh(self):
        from unittest.mock import MagicMock

        from data.collectors.bybit import BybitCollector, GapTracker, OrderBook

        collector = object.__new__(BybitCollector)  # bypass __init__/network
        return collector, OrderBook("BTCUSDT"), GapTracker(), MagicMock()

    def test_gap_raises_runtime_error(self):
        collector, book, gap, writer = self._fresh()
        # Snapshot (u=5) seeds the tracker, then a delta that skips u=6 → gap.
        collector._handle(
            self._ob_msg("snapshot", 5, bids=[["29000", "1"]], asks=[["29001", "0.5"]]),
            "BTCUSDT",
            0,
            writer,
            book,
            gap,
        )
        from data.collectors.bybit import BookGapError

        # BookGapError (a RuntimeError subclass) lets the run loop log a clean
        # warning instead of an unexpected-error traceback on routine gaps.
        assert issubclass(BookGapError, RuntimeError)
        with pytest.raises(BookGapError, match="Gap on BTCUSDT"):
            collector._handle(self._ob_msg("delta", 10), "BTCUSDT", 0, writer, book, gap)

    def test_consecutive_updates_do_not_raise(self):
        collector, book, gap, writer = self._fresh()
        collector._handle(
            self._ob_msg("snapshot", 100, bids=[["29000", "1"]], asks=[["29001", "0.5"]]),
            "BTCUSDT",
            0,
            writer,
            book,
            gap,
        )
        # u = 101, 102, 103 are consecutive → no gap, no raise.
        for u in (101, 102, 103):
            collector._handle(
                self._ob_msg("delta", u, bids=[["29000", "2"]]), "BTCUSDT", 0, writer, book, gap
            )
        assert writer.append_depth.call_count == 4  # snapshot + 3 deltas written

    def test_snapshot_resets_gap_tracker(self):
        collector, book, gap, writer = self._fresh()
        collector._handle(
            self._ob_msg("snapshot", 50, bids=[["29000", "1"]], asks=[["29001", "1"]]),
            "BTCUSDT",
            0,
            writer,
            book,
            gap,
        )
        # A fresh snapshot at a non-consecutive u (service restart) must NOT raise.
        collector._handle(
            self._ob_msg("snapshot", 999, bids=[["29010", "1"]], asks=[["29011", "1"]]),
            "BTCUSDT",
            0,
            writer,
            book,
            gap,
        )
        # And a delta consecutive to the new snapshot is fine.
        collector._handle(
            self._ob_msg("delta", 1000, asks=[["29011", "2"]]), "BTCUSDT", 0, writer, book, gap
        )


class TestShutdownFlush:
    """
    run() must flush every writer on shutdown.  The per-task ``finally`` is not
    reliable when ``asyncio.gather`` cancels children mid-flight (observed live:
    one symbol silently lost its whole buffer), so run() holds writer refs and
    flushes them in its own finally.
    """

    async def test_run_flushes_all_writers_on_cancel(self):
        import asyncio
        from unittest.mock import MagicMock

        from data.collectors.bybit import BybitCollector

        c = object.__new__(BybitCollector)  # bypass __init__/network
        c._symbols = ["BTCUSDT", "ETHUSDT"]
        c._writers = {}

        async def fake_run_symbol(symbol: str) -> None:
            c._writers[symbol] = MagicMock()
            await asyncio.sleep(60)  # block until cancelled

        c._run_symbol = fake_run_symbol

        task = asyncio.create_task(c.run())
        await asyncio.sleep(0.02)  # let both symbols register their writers
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert set(c._writers) == {"BTCUSDT", "ETHUSDT"}
        for w in c._writers.values():
            w.flush.assert_called_once()
