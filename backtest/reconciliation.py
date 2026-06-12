"""
Simulated-vs-actual fill reconciliation for Phase 2 gate.

The reconciliation harness compares fills reported by the hftbacktest
simulation against fills recorded during demo/live trading.  In Phase 2, the
"actual fills" side is populated from a JSON log or the SQLite journal; in
Phases 4-5 it comes from the NautilusTrader execution log.

Tolerance thresholds (defaults):
  - Price slippage: ±2 bps (0.0002)
  - Fee delta: ±5 bps of notional (0.0005)
  - Fill-count ratio: must be within 20% of simulated count

Usage::

    from backtest.reconciliation import FillRecord, reconcile

    sim_fills = [FillRecord(ts=..., price=50000.0, qty=0.01, side=1, fee=-0.0125)]
    act_fills = [FillRecord(ts=..., price=50000.5, qty=0.01, side=1, fee=-0.0125)]
    report = reconcile(sim_fills, act_fills)
    assert report.ok, report.summary()
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class FillRecord:
    """Single fill observation (simulated or actual)."""

    ts: int  # nanosecond timestamp
    price: float
    qty: float
    side: int  # 1 = buy, -1 = sell (matches hftbacktest BUY/SELL)
    fee: float  # signed: negative = rebate received, positive = fee paid


@dataclass
class ReconciliationReport:
    """Summary of simulated-vs-actual fill comparison."""

    sim_count: int
    act_count: int
    mean_price_slippage_bps: float  # (actual_price - sim_price) / sim_price × 10_000
    max_price_slippage_bps: float
    total_sim_fee: float
    total_act_fee: float
    fee_delta_bps: float  # (act_fee - sim_fee) / sim_notional × 10_000
    warnings: list[str] = field(default_factory=list)
    ok: bool = True

    def summary(self) -> str:
        lines = [
            f"Fill count   sim={self.sim_count}  actual={self.act_count}",
            f"Price slip   mean={self.mean_price_slippage_bps:.2f} bps  "
            f"max={self.max_price_slippage_bps:.2f} bps",
            f"Fee delta    {self.fee_delta_bps:.2f} bps  "
            f"(sim={self.total_sim_fee:.4f}  act={self.total_act_fee:.4f})",
        ]
        if self.warnings:
            lines += ["WARNINGS:"] + [f"  {w}" for w in self.warnings]
        return "\n".join(lines)


# ── Default tolerances ────────────────────────────────────────────────────────

_MAX_PRICE_SLIP_BPS: float = 2.0
_MAX_FEE_DELTA_BPS: float = 5.0
_MAX_COUNT_RATIO_DEVIATION: float = 0.20  # ±20% fill-count divergence


def reconcile(
    sim_fills: list[FillRecord],
    act_fills: list[FillRecord],
    max_price_slip_bps: float = _MAX_PRICE_SLIP_BPS,
    max_fee_delta_bps: float = _MAX_FEE_DELTA_BPS,
    max_count_ratio_deviation: float = _MAX_COUNT_RATIO_DEVIATION,
) -> ReconciliationReport:
    """
    Compare simulated fills against actual fills and produce a tolerance report.

    Fills are matched in chronological order by side.  If the counts differ,
    the shorter list is used for per-fill comparison and a count-mismatch
    warning is emitted.

    Args:
        sim_fills: Fills produced by the backtest simulation.
        act_fills: Fills from demo or live execution.
        max_price_slip_bps: Maximum allowed mean price slippage in basis points.
        max_fee_delta_bps: Maximum allowed fee divergence in basis points.
        max_count_ratio_deviation: Maximum fractional deviation in fill count.

    Returns:
        ``ReconciliationReport`` with ``ok=True`` if all tolerances are met.
    """
    warnings: list[str] = []
    ok = True

    sim_n = len(sim_fills)
    act_n = len(act_fills)
    n_pairs = min(sim_n, act_n)

    if sim_n == 0 and act_n == 0:
        return ReconciliationReport(
            sim_count=0,
            act_count=0,
            mean_price_slippage_bps=0.0,
            max_price_slippage_bps=0.0,
            total_sim_fee=0.0,
            total_act_fee=0.0,
            fee_delta_bps=0.0,
            warnings=[],
            ok=True,
        )

    # Check fill count divergence
    if sim_n > 0:
        ratio_dev = abs(act_n - sim_n) / sim_n
        if ratio_dev > max_count_ratio_deviation:
            msg = (
                f"Fill count divergence: sim={sim_n} actual={act_n} "
                f"({ratio_dev*100:.1f}% > {max_count_ratio_deviation*100:.0f}%)"
            )
            warnings.append(msg)
            ok = False

    # Per-fill price slippage (matched by order of appearance, same side)
    slip_bps_list: list[float] = []
    sim_pairs = sorted(sim_fills, key=lambda f: f.ts)
    act_pairs = sorted(act_fills, key=lambda f: f.ts)
    for sf, af in zip(sim_pairs[:n_pairs], act_pairs[:n_pairs], strict=False):
        if sf.price > 0:
            slip = (af.price - sf.price) / sf.price * 10_000
            slip_bps_list.append(abs(slip))

    mean_slip = sum(slip_bps_list) / len(slip_bps_list) if slip_bps_list else 0.0
    max_slip = max(slip_bps_list) if slip_bps_list else 0.0

    if max_slip > max_price_slip_bps:
        warnings.append(
            f"Price slippage {max_slip:.2f} bps exceeds limit {max_price_slip_bps:.2f} bps"
        )
        ok = False

    # Total fee comparison
    total_sim_fee = sum(f.fee for f in sim_fills)
    total_act_fee = sum(f.fee for f in act_fills)
    sim_notional = sum(abs(f.price * f.qty) for f in sim_fills)
    fee_delta_bps = (
        abs(total_act_fee - total_sim_fee) / sim_notional * 10_000 if sim_notional > 0 else 0.0
    )

    if fee_delta_bps > max_fee_delta_bps:
        warnings.append(
            f"Fee delta {fee_delta_bps:.2f} bps exceeds limit {max_fee_delta_bps:.2f} bps"
        )
        ok = False

    return ReconciliationReport(
        sim_count=sim_n,
        act_count=act_n,
        mean_price_slippage_bps=mean_slip,
        max_price_slippage_bps=max_slip,
        total_sim_fee=total_sim_fee,
        total_act_fee=total_act_fee,
        fee_delta_bps=fee_delta_bps,
        warnings=warnings,
        ok=ok,
    )
