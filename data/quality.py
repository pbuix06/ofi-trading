"""
Data quality report for one day's Parquet output.

Checks:
  - Gap time: intervals between consecutive depth messages > GAP_THRESHOLD_S
  - Crossed books: snapshots where best_bid >= best_ask
  - Message rates per hour for each stream
  - % stale-book time (no depth update for > STALE_THRESHOLD_S)

Usage:
    from data.quality import report

    summary = report("data/parquet", "BTCUSDT", "2024-06-01")
    print(summary)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

from data.collectors._parquet import read_stream

log = logging.getLogger(__name__)

GAP_THRESHOLD_S: float = 5.0  # seconds; flag gaps longer than this
STALE_THRESHOLD_S: float = 10.0  # seconds; flag intervals with no depth update


@dataclass
class QualityReport:
    symbol: str
    date: str
    depth_rows: int = 0
    trade_rows: int = 0
    ticker_rows: int = 0
    gap_count: int = 0
    max_gap_s: float = 0.0
    gap_pct: float = 0.0  # % of day with no depth update
    crossed_book_count: int = 0
    msg_rates_per_hour: dict[str, float] = field(default_factory=dict)
    ok: bool = True
    warnings: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        lines = [
            f"=== Quality Report: {self.symbol} {self.date} ===",
            f"  Depth rows:     {self.depth_rows:,}",
            f"  Trade rows:     {self.trade_rows:,}",
            f"  Ticker rows:    {self.ticker_rows:,}",
            f"  Gaps > {GAP_THRESHOLD_S}s:   {self.gap_count}  (max {self.max_gap_s:.1f}s)",
            f"  Stale time:     {self.gap_pct:.2f}%",
            f"  Crossed books:  {self.crossed_book_count}",
        ]
        for stream, rate in self.msg_rates_per_hour.items():
            lines.append(f"  {stream} msg/hr: {rate:,.0f}")
        if self.warnings:
            lines.append("  WARNINGS:")
            for w in self.warnings:
                lines.append(f"    - {w}")
        lines.append(f"  Overall: {'PASS' if self.ok else 'FAIL'}")
        return "\n".join(lines)


def report(
    base_dir: str | Path,
    symbol: str,
    date: str,
    gap_threshold_s: float = GAP_THRESHOLD_S,
    stale_threshold_s: float = STALE_THRESHOLD_S,
) -> QualityReport:
    day_dir = Path(base_dir) / "bybit" / symbol / date
    r = QualityReport(symbol=symbol, date=date)

    # ── depth ────────────────────────────────────────────────────────────────
    # The streaming collector writes many ``depth-<session>-NNN.parquet`` parts;
    # read_stream globs+concatenates them (and still matches a legacy single
    # ``depth.parquet``).  It raises FileNotFoundError when no parts exist.
    try:
        df = read_stream(day_dir, "depth").sort("local_timestamp")
    except FileNotFoundError:
        df = None
    if df is not None:
        r.depth_rows = len(df)

        # Gaps between consecutive depth messages (use local_timestamp, μs)
        if r.depth_rows > 1:
            ts = df["local_timestamp"].to_numpy()
            diffs_s = (ts[1:] - ts[:-1]) / 1_000_000.0
            gaps = diffs_s[diffs_s > gap_threshold_s]
            r.gap_count = int(len(gaps))
            r.max_gap_s = float(gaps.max()) if len(gaps) > 0 else 0.0

            stale = diffs_s[diffs_s > stale_threshold_s]
            total_s = float(ts[-1] - ts[0]) / 1_000_000.0
            r.gap_pct = 100.0 * float(stale.sum()) / total_s if total_s > 0 else 0.0

        # Crossed books: look at snapshot rows only; build BBO per snapshot
        snaps = df.filter(pl.col("is_snapshot"))
        if len(snaps) > 0:
            bids = (
                snaps.filter(pl.col("side") == "bid")
                .group_by("timestamp")
                .agg(pl.col("price").max().alias("best_bid"))
            )
            asks = (
                snaps.filter(pl.col("side") == "ask")
                .group_by("timestamp")
                .agg(pl.col("price").min().alias("best_ask"))
            )
            bbo = bids.join(asks, on="timestamp", how="inner")
            r.crossed_book_count = int(bbo.filter(pl.col("best_bid") >= pl.col("best_ask")).height)

        # Message rate per hour
        span_h = (float(df["local_timestamp"][-1]) - float(df["local_timestamp"][0])) / 3.6e9
        r.msg_rates_per_hour["depth"] = r.depth_rows / span_h if span_h > 0 else 0.0
    else:
        r.warnings.append("depth stream missing")

    # ── trades ───────────────────────────────────────────────────────────────
    try:
        df_t = read_stream(day_dir, "trades")
    except FileNotFoundError:
        df_t = None
    if df_t is not None:
        r.trade_rows = len(df_t)
        if r.trade_rows > 1:
            span_h = (
                float(df_t["local_timestamp"][-1]) - float(df_t["local_timestamp"][0])
            ) / 3.6e9
            r.msg_rates_per_hour["trades"] = r.trade_rows / span_h if span_h > 0 else 0.0
    else:
        r.warnings.append("trades stream missing")

    # ── tickers ──────────────────────────────────────────────────────────────
    try:
        df_k = read_stream(day_dir, "book_ticker")
    except FileNotFoundError:
        df_k = None
    if df_k is not None:
        r.ticker_rows = len(df_k)
        if r.ticker_rows > 1:
            span_h = (
                float(df_k["local_timestamp"][-1]) - float(df_k["local_timestamp"][0])
            ) / 3.6e9
            r.msg_rates_per_hour["book_ticker"] = r.ticker_rows / span_h if span_h > 0 else 0.0
    else:
        r.warnings.append("book_ticker stream missing")

    # ── gate checks ──────────────────────────────────────────────────────────
    if r.gap_pct > 1.0:
        r.warnings.append(f"Gap time {r.gap_pct:.2f}% exceeds 1% gate")
        r.ok = False
    if r.crossed_book_count > 0:
        r.warnings.append(f"{r.crossed_book_count} crossed-book snapshot(s)")
    if r.depth_rows == 0 or r.trade_rows == 0:
        r.ok = False

    return r
