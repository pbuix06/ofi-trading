"""
OFI signal-research sweep: load collected depth, grid-search signal specs,
log every trial, and report the Phase-3 gate (CPCV median Sharpe ≥1.5, DSR >0.95).

Every (window, entry, horizon) combination is one honestly-logged trial, so the
Deflated Sharpe Ratio sees the true trial count and the deflation tightens as
the search widens — the whole point of the gate.

Usage:
    uv run python scripts/research_ofi.py \\
        --symbol BTCUSDT \\
        --from-date 2024-06-01 --to-date 2024-06-07 \\
        --windows 30,60,120 --entries 1.0,1.5,2.0 --horizons 1,5 \\
        --sample-ns 1000000000 --db ofi_experiments.db

Notes:
  - periods_per_year is derived from --sample-ns and the horizon (never hand-typed;
    a mismatch silently rescales the ≥1.5 gate).
  - The OFI is z-scored inside the signal, so per-day depth normalisation washes
    out — days are simply concatenated.  Forward returns are computed PER DAY so a
    label never reaches across the overnight gap.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, replace
from datetime import date, timedelta

import numpy as np

from research.dataset import build_dataset, periods_per_year
from research.features import forward_log_return
from research.signal import SignalParams, run_and_log_trial
from research.validation import CPCVGateResult

log = logging.getLogger("research_ofi")


def daterange(from_date: str, to_date: str) -> list[str]:
    """Inclusive list of ``YYYY-MM-DD`` strings from ``from_date`` to ``to_date``."""
    d0 = date.fromisoformat(from_date)
    d1 = date.fromisoformat(to_date)
    if d1 < d0:
        raise ValueError(f"to-date {to_date} precedes from-date {from_date}")
    out = []
    d = d0
    while d <= d1:
        out.append(d.isoformat())
        d += timedelta(days=1)
    return out


def _floats(csv: str) -> list[float]:
    return [float(x) for x in csv.split(",") if x.strip()]


def _ints(csv: str) -> list[int]:
    return [int(x) for x in csv.split(",") if x.strip()]


@dataclass
class TrialResult:
    params: SignalParams
    gate: CPCVGateResult
    row_id: int


def sweep_ofi(
    per_day_ofi: list[np.ndarray],
    per_day_mid: list[np.ndarray],
    windows: list[int],
    entries: list[float],
    horizons: list[int],
    sample_ns: int,
    dataset_range: str,
    base_params: SignalParams | None = None,
    db_path: str = "ofi_experiments.db",
) -> list[TrialResult]:
    """
    Grid-search ``(horizon × window × entry)`` and log each spec as a trial.

    Forward returns are recomputed per horizon from each day's mid price (so
    labels stay within a day); the OFI series is shared across all specs.

    Returns the list of :class:`TrialResult`, one per evaluated spec.
    """
    if base_params is None:
        base_params = SignalParams()

    ofi_all = np.concatenate(per_day_ofi)
    results: list[TrialResult] = []

    for horizon in horizons:
        per_day_fwd = [forward_log_return(mid.copy(), horizon) for mid in per_day_mid]
        fwd_all = np.concatenate(per_day_fwd)
        ppy = periods_per_year(sample_ns, horizon)

        for window in windows:
            for entry in entries:
                params = replace(base_params, zscore_window=window, entry=entry, horizon=horizon)
                gate, row_id = run_and_log_trial(
                    ofi_all,
                    fwd_all,
                    dataset_range=dataset_range,
                    periods_per_year=ppy,
                    params=params,
                    db_path=db_path,
                    notes=f"sweep h={horizon} w={window} entry={entry}",
                )
                results.append(TrialResult(params=params, gate=gate, row_id=row_id))
                log.info(
                    "trial #%d  h=%-2d w=%-3d entry=%.2f  median_SR=%+7.3f  DSR=%.3f  %s",
                    row_id,
                    horizon,
                    window,
                    entry,
                    gate.median_sharpe,
                    gate.dsr.deflated_sharpe,
                    "PASS" if gate.passed else "fail",
                )
    return results


def _load_days(
    base_dir: str,
    symbol: str,
    dates: list[str],
    n_levels: int,
    sample_ns: int,
    ofi_col: str,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Build per-day feature frames; return ``(per_day_ofi, per_day_mid)``."""
    per_day_ofi: list[np.ndarray] = []
    per_day_mid: list[np.ndarray] = []
    for d in dates:
        try:
            feat = build_dataset(
                base_dir, symbol, d, n_levels=n_levels, sample_ns=sample_ns, horizon=1
            )
        except FileNotFoundError:
            log.warning("no data for %s %s — skipping", symbol, d)
            continue
        except ValueError as e:
            log.warning("%s %s: %s — skipping", symbol, d, e)
            continue
        per_day_ofi.append(feat[ofi_col].to_numpy())
        per_day_mid.append(feat["mid"].to_numpy())
        log.info("loaded %s %s: %d rows", symbol, d, feat.height)
    return per_day_ofi, per_day_mid


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="OFI signal-research sweep (Phase 3 gate).")
    p.add_argument("--symbol", default="BTCUSDT")
    p.add_argument("--from-date", required=True)
    p.add_argument("--to-date", required=True)
    p.add_argument("--base-dir", default="data/parquet")
    p.add_argument("--n-levels", type=int, default=5)
    p.add_argument("--sample-ns", type=int, default=1_000_000_000, help="grid spacing (ns)")
    p.add_argument(
        "--ofi-col",
        default="ofi_integrated",
        choices=["ofi_integrated", "ofi_best", "book_imbalance"],
    )
    p.add_argument("--windows", default="30,60,120", help="z-score windows (csv)")
    p.add_argument("--entries", default="1.0,1.5,2.0", help="entry z thresholds (csv)")
    p.add_argument("--horizons", default="1,5", help="forward-return horizons in rows (csv)")
    p.add_argument("--cost-frac", type=float, default=SignalParams.cost_frac)
    p.add_argument("--embargo-pct", type=float, default=SignalParams.embargo_pct)
    p.add_argument("--db", default="ofi_experiments.db")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    dates = daterange(args.from_date, args.to_date)
    per_day_ofi, per_day_mid = _load_days(
        args.base_dir, args.symbol, dates, args.n_levels, args.sample_ns, args.ofi_col
    )
    if not per_day_ofi:
        log.error("No data loaded for %s in %s..%s", args.symbol, args.from_date, args.to_date)
        return 1

    total_rows = sum(a.shape[0] for a in per_day_ofi)
    log.info(
        "Sweeping %d day(s), %d rows, OFI=%s",
        len(per_day_ofi),
        total_rows,
        args.ofi_col,
    )

    base = SignalParams(
        ofi_col=args.ofi_col,
        cost_frac=args.cost_frac,
        embargo_pct=args.embargo_pct,
    )
    dataset_range = f"{dates[0]}/{dates[-1]}"
    results = sweep_ofi(
        per_day_ofi,
        per_day_mid,
        windows=_ints(args.windows),
        entries=_floats(args.entries),
        horizons=_ints(args.horizons),
        sample_ns=args.sample_ns,
        dataset_range=dataset_range,
        base_params=base,
        db_path=args.db,
    )

    # ── Summary, best spec first ───────────────────────────────────────────────
    results.sort(key=lambda r: r.gate.median_sharpe, reverse=True)
    print("\n─── OFI sweep summary (best first) ─────────────────────────")
    print(f"  Symbol  : {args.symbol}   Range: {dataset_range}")
    print(f"  Trials  : {len(results)}   DB: {args.db}")
    print("  rank  h   w   entry   median_SR     DSR   gate")
    for i, r in enumerate(results[:20], 1):
        print(
            f"  {i:>4}  {r.params.horizon:<2}  {r.params.zscore_window:<3} "
            f"{r.params.entry:>5.2f}  {r.gate.median_sharpe:>+9.3f}  "
            f"{r.gate.dsr.deflated_sharpe:>6.3f}  {'PASS' if r.gate.passed else 'fail'}"
        )
    passing = [r for r in results if r.gate.passed]
    print("────────────────────────────────────────────────────────────")
    if passing:
        b = passing[0]
        print(
            f"  GATE CLEARED by {len(passing)} spec(s). Best: h={b.params.horizon} "
            f"w={b.params.zscore_window} entry={b.params.entry} "
            f"median_SR={b.gate.median_sharpe:.3f} DSR={b.gate.dsr.deflated_sharpe:.3f}"
        )
    else:
        print("  No spec cleared the gate (median Sharpe ≥1.5 AND DSR >0.95).")
    print("────────────────────────────────────────────────────────────")
    return 0


if __name__ == "__main__":
    sys.exit(main())
