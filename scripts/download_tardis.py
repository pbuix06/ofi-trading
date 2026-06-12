"""
Download historical Bybit data from Tardis.dev and convert to hftbacktest npz.

Data types downloaded per symbol per day:
  - trades
  - incremental_book_L2
  - book_ticker

Then calls hftbacktest.data.utils.tardis.convert_fuse to produce .npz files
ready for the backtester.

Usage:
    # Dry run (no API key needed — first day of each month is free on Tardis)
    uv run python scripts/download_tardis.py \\
        --symbols BTCUSDT ETHUSDT \\
        --from-date 2024-06-01 \\
        --to-date   2024-06-02

    # With API key
    TARDIS_API_KEY=xxx uv run python scripts/download_tardis.py \\
        --symbols BTCUSDT ETHUSDT \\
        --from-date 2024-01-01 \\
        --to-date   2024-03-31 \\
        --output-dir data/npz

Notes:
  - Tardis Bybit data is captured from Tokyo; Bybit's matching engine is in
    Singapore (~30ms RTT).  base_latency=-30_000 μs corrects this.
  - Trade files must precede depth files in convert_fuse's input list.
  - The first day of each calendar month is available without a paid plan.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from tardis_dev import download_datasets

log = logging.getLogger(__name__)

# ── Tardis exchange/data-type identifiers ─────────────────────────────────────
EXCHANGE = "bybit"
DATA_TYPES = ["trades", "incremental_book_L2", "book_ticker"]

# ── hftbacktest parameters for Bybit USDT perpetuals ─────────────────────────
TICK_SIZES = {"BTCUSDT": 0.1, "ETHUSDT": 0.01}
LOT_SIZES = {"BTCUSDT": 0.001, "ETHUSDT": 0.01}
BASE_LATENCY_US = -30_000  # μs; corrects Tokyo capture → Singapore matching engine


def _get_api_key() -> str:
    from configs.settings import get_settings

    key = get_settings().tardis_api_key.get_secret_value()
    if not key:
        log.warning(
            "TARDIS_API_KEY not set.  Only the 1st of each month is free. "
            "Set OFI_TARDIS_API_KEY in .env for full access."
        )
    return key


def download(
    symbols: list[str],
    from_date: str,
    to_date: str,
    raw_dir: str | Path = "data/tardis_raw",
    output_dir: str | Path | None = None,
) -> None:
    """
    Download raw CSVs from Tardis and (optionally) convert to hftbacktest npz.

    Args:
        symbols:    e.g. ["BTCUSDT", "ETHUSDT"]
        from_date:  "YYYY-MM-DD"
        to_date:    "YYYY-MM-DD" (exclusive upper bound for Tardis)
        raw_dir:    Where to store downloaded gzip CSVs.
        output_dir: If given, run convert_fuse for each symbol/day and write npz files.
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    api_key = _get_api_key()

    log.info(
        "Downloading %s %s %s → %s into %s",
        EXCHANGE,
        symbols,
        from_date,
        to_date,
        raw_dir,
    )

    download_datasets(
        exchange=EXCHANGE,
        data_types=DATA_TYPES,
        symbols=symbols,
        from_date=from_date,
        to_date=to_date,
        api_key=api_key,
        download_dir=str(raw_dir),
        skip_if_exists=True,
    )

    if output_dir is not None:
        _convert_all(raw_dir, symbols, from_date, to_date, Path(output_dir))


def _convert_all(
    raw_dir: Path,
    symbols: list[str],
    from_date: str,
    to_date: str,
    output_dir: Path,
) -> None:
    """Convert downloaded Tardis CSVs to hftbacktest npz for every symbol/day."""
    from datetime import date, timedelta

    from hftbacktest.data.utils.tardis import convert_fuse

    output_dir.mkdir(parents=True, exist_ok=True)

    start = date.fromisoformat(from_date)
    end = date.fromisoformat(to_date)
    current = start

    while current < end:
        date_str = current.strftime("%Y-%m-%d")
        for sym in symbols:
            _convert_day(raw_dir, sym, date_str, output_dir, convert_fuse)
        current += timedelta(days=1)


def _convert_day(
    raw_dir: Path,
    symbol: str,
    date_str: str,
    output_dir: Path,
    convert_fuse,
) -> None:
    # Tardis default filenames: {exchange}_{data_type}_{symbol}_{YYYY-MM-DD}.csv.gz
    def _find(data_type: str) -> Path | None:
        pattern = f"{EXCHANGE}_{data_type}_{symbol}_{date_str}.csv.gz"
        for p in raw_dir.rglob(pattern):
            return p
        return None

    trades_f = _find("trades")
    depth_f = _find("incremental_book_L2")
    ticker_f = _find("book_ticker")

    if not all([trades_f, depth_f, ticker_f]):
        missing = [
            n
            for n, f in [("trades", trades_f), ("depth", depth_f), ("ticker", ticker_f)]
            if f is None
        ]
        log.warning("Skipping %s %s — missing files: %s", symbol, date_str, missing)
        return

    out = output_dir / f"bybit_{symbol}_{date_str}.npz"
    if out.exists():
        log.info("Already exists, skipping: %s", out)
        return

    tick = TICK_SIZES.get(symbol, 0.01)
    lot = LOT_SIZES.get(symbol, 0.01)

    log.info("Converting %s %s → %s", symbol, date_str, out)
    try:
        convert_fuse(
            trades_filename=str(trades_f),
            depth_filename=str(depth_f),
            book_ticker_filename=str(ticker_f),
            tick_size=tick,
            lot_size=lot,
            output_filename=str(out),
            base_latency=float(BASE_LATENCY_US),
            snapshot_mode="ignore_sod",
        )
    except Exception:
        log.exception("convert_fuse failed for %s %s", symbol, date_str)


# ── CLI ───────────────────────────────────────────────────────────────────────


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    p.add_argument("--from-date", required=True, metavar="YYYY-MM-DD")
    p.add_argument("--to-date", required=True, metavar="YYYY-MM-DD")
    p.add_argument("--raw-dir", default="data/tardis_raw")
    p.add_argument("--output-dir", default=None, help="If set, also run convert_fuse → npz")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    download(
        symbols=args.symbols,
        from_date=args.from_date,
        to_date=args.to_date,
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main(sys.argv[1:])
