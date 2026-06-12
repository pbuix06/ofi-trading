"""
Order-flow imbalance features for short-horizon mean-reversion research.

All heavy kernels are numba ``@njit`` so they run over millions of book updates
without the Python interpreter in the loop.  Inputs are plain numpy arrays of
reconstructed book state (level 0 = best); the library does not parse raw
hftbacktest event arrays here — book reconstruction happens upstream in the
loader / collector and is fed in as price/size columns.

Definitions follow Cont, Kukanov & Stoikov (2014) for best-level OFI and
Cont, Cucuringu & Zohren (2021) for the multi-level / integrated extension.

Per-level order flow at event ``n`` (level ``m``):

    bid flow  OF^b =  q^b_n              if P^b_n  > P^b_{n-1}
                      q^b_n - q^b_{n-1}  if P^b_n == P^b_{n-1}
                     -q^b_{n-1}          if P^b_n  < P^b_{n-1}

    ask flow  OF^a = -q^a_{n-1}          if P^a_n  > P^a_{n-1}
                      q^a_n - q^a_{n-1}  if P^a_n == P^a_{n-1}
                      q^a_n              if P^a_n  < P^a_{n-1}

    OFI^m_n = OF^b - OF^a

Sign convention: rising bid / retreating ask → positive OFI (buy pressure).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numba import njit

if TYPE_CHECKING:
    import polars as pl

# ── Top-of-book queue imbalance ───────────────────────────────────────────────


@njit(cache=True)
def book_imbalance(bid_qty: np.ndarray, ask_qty: np.ndarray) -> np.ndarray:
    """
    Top-of-book queue imbalance ``(q^b - q^a) / (q^b + q^a)`` in ``[-1, 1]``.

    Returns 0.0 where both sides are empty.  +1 means the bid queue dominates
    (upward pressure); -1 means the ask queue dominates.
    """
    n = bid_qty.shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        denom = bid_qty[i] + ask_qty[i]
        if denom > 0.0:
            out[i] = (bid_qty[i] - ask_qty[i]) / denom
        else:
            out[i] = 0.0
    return out


# ── Best-level OFI (Cont-Kukanov-Stoikov) ─────────────────────────────────────


@njit(cache=True)
def _level_flow(
    bp: float,
    bp_prev: float,
    bq: float,
    bq_prev: float,
    ap: float,
    ap_prev: float,
    aq: float,
    aq_prev: float,
) -> float:
    """Signed OFI contribution of one price level between two consecutive events."""
    # Bid-side order flow
    if bp > bp_prev:
        of_b = bq
    elif bp == bp_prev:
        of_b = bq - bq_prev
    else:
        of_b = -bq_prev
    # Ask-side order flow
    if ap > ap_prev:
        of_a = -aq_prev
    elif ap == ap_prev:
        of_a = aq - aq_prev
    else:
        of_a = aq
    return of_b - of_a


@njit(cache=True)
def ofi_best(
    bid_px: np.ndarray,
    bid_qty: np.ndarray,
    ask_px: np.ndarray,
    ask_qty: np.ndarray,
) -> np.ndarray:
    """
    Best-level order-flow imbalance per event.  ``out[0]`` is 0 (no prior event).

    All four inputs are 1-D arrays of equal length (the best bid/ask price and
    size sampled at each book update).
    """
    n = bid_px.shape[0]
    out = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        out[i] = _level_flow(
            bid_px[i],
            bid_px[i - 1],
            bid_qty[i],
            bid_qty[i - 1],
            ask_px[i],
            ask_px[i - 1],
            ask_qty[i],
            ask_qty[i - 1],
        )
    return out


# ── Multi-level OFI ───────────────────────────────────────────────────────────


@njit(cache=True)
def ofi_multilevel(
    bid_px: np.ndarray,
    bid_qty: np.ndarray,
    ask_px: np.ndarray,
    ask_qty: np.ndarray,
) -> np.ndarray:
    """
    Per-level OFI matrix.  Inputs are 2-D ``(N, M)`` arrays (column 0 = best).

    Returns an ``(N, M)`` array whose ``[i, m]`` entry is the OFI of level ``m``
    between events ``i-1`` and ``i``.  Row 0 is all zeros.
    """
    n, m = bid_px.shape
    out = np.zeros((n, m), dtype=np.float64)
    for i in range(1, n):
        for j in range(m):
            out[i, j] = _level_flow(
                bid_px[i, j],
                bid_px[i - 1, j],
                bid_qty[i, j],
                bid_qty[i - 1, j],
                ask_px[i, j],
                ask_px[i - 1, j],
                ask_qty[i, j],
                ask_qty[i - 1, j],
            )
    return out


@njit(cache=True)
def _avg_depth(bid_qty: np.ndarray, ask_qty: np.ndarray) -> float:
    """Mean of ``(q^b + q^a) / 2`` across all events and levels (the OFI scale)."""
    n, m = bid_qty.shape
    total = 0.0
    count = 0
    for i in range(n):
        for j in range(m):
            total += 0.5 * (bid_qty[i, j] + ask_qty[i, j])
            count += 1
    if count == 0:
        return 0.0
    return total / count


def integrated_ofi(
    bid_px: np.ndarray,
    bid_qty: np.ndarray,
    ask_px: np.ndarray,
    ask_qty: np.ndarray,
    depth_scale: float | None = None,
) -> np.ndarray:
    """
    Integrated multi-level OFI: the across-level sum normalised by average depth.

    Cont-Cucuringu-Zohren scale each level's OFI by the average order-book depth
    so the feature is dimensionless and comparable across regimes.  We use a
    single scalar ``depth_scale`` (mean half-depth over all events and levels);
    pass an explicit value to keep the normalisation fixed across train/test
    folds and avoid look-ahead through the scale.

    Args:
        bid_px, bid_qty, ask_px, ask_qty: 2-D ``(N, M)`` book arrays.
        depth_scale: Normalisation constant.  When ``None`` it is computed from
                     the supplied data (look-ahead safe only on a single fold).

    Returns:
        1-D ``(N,)`` array of integrated OFI.
    """
    levels = ofi_multilevel(bid_px, bid_qty, ask_px, ask_qty)
    if depth_scale is None:
        depth_scale = _avg_depth(bid_qty, ask_qty)
    m = bid_px.shape[1]
    denom = m * depth_scale
    if denom <= 0.0:
        return np.zeros(bid_px.shape[0], dtype=np.float64)
    return levels.sum(axis=1) / denom


# ── Time-bucket aggregation ───────────────────────────────────────────────────


@njit(cache=True)
def bucket_sum(
    ts_ns: np.ndarray,
    values: np.ndarray,
    bucket_ns: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sum ``values`` into fixed-width time buckets of ``bucket_ns`` nanoseconds.

    Event-level OFI is bursty; trading decisions act on OFI accumulated over a
    fixed horizon (e.g. 1 s).  ``ts_ns`` must be non-decreasing.

    Returns:
        ``(bucket_start_ns, summed)`` — one entry per non-empty bucket.
    """
    n = ts_ns.shape[0]
    if n == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )

    # First pass: count distinct buckets (buckets are contiguous since ts sorted)
    n_buckets = 1
    prev_b = ts_ns[0] // bucket_ns
    for i in range(1, n):
        b = ts_ns[i] // bucket_ns
        if b != prev_b:
            n_buckets += 1
            prev_b = b

    bucket_start = np.empty(n_buckets, dtype=np.int64)
    summed = np.zeros(n_buckets, dtype=np.float64)

    idx = 0
    prev_b = ts_ns[0] // bucket_ns
    bucket_start[0] = prev_b * bucket_ns
    summed[0] = values[0]
    for i in range(1, n):
        b = ts_ns[i] // bucket_ns
        if b != prev_b:
            idx += 1
            bucket_start[idx] = b * bucket_ns
            prev_b = b
        summed[idx] += values[i]
    return bucket_start, summed


# ── Forward returns (labels) ──────────────────────────────────────────────────


@njit(cache=True)
def forward_log_return(mid: np.ndarray, horizon: int) -> np.ndarray:
    """
    Forward log return over ``horizon`` steps: ``log(mid[i+h] / mid[i])``.

    The last ``horizon`` entries are NaN (no future observation).  These are the
    labels for the mean-reversion signal and define the label interval used by
    purged cross-validation.
    """
    n = mid.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    for i in range(n - horizon):
        if mid[i] > 0.0 and mid[i + horizon] > 0.0:
            out[i] = np.log(mid[i + horizon] / mid[i])
    return out


# ── Polars convenience wrapper ────────────────────────────────────────────────


def compute_feature_frame(
    df: pl.DataFrame,
    horizon: int = 1,
    depth_scale: float | None = None,
) -> pl.DataFrame:
    """
    Compute the core OFI features on a book DataFrame.

    Expected columns (level 0 = best, level ``k`` suffixed ``_k``):
        ``ts_ns``, ``bid_px_0..k``, ``bid_qty_0..k``, ``ask_px_0..k``,
        ``ask_qty_0..k``.

    Adds columns: ``book_imbalance``, ``ofi_best``, ``ofi_integrated``,
    ``mid``, ``fwd_ret`` (forward log return over ``horizon`` rows).
    """
    import polars as pl

    n_levels = sum(1 for c in df.columns if c.startswith("bid_px_"))
    if n_levels == 0:
        raise ValueError("DataFrame must contain at least bid_px_0/ask_px_0 columns")

    def _stack(prefix: str) -> np.ndarray:
        cols = [f"{prefix}_{k}" for k in range(n_levels)]
        return df.select(cols).to_numpy().astype(np.float64)

    bid_px = _stack("bid_px")
    bid_qty = _stack("bid_qty")
    ask_px = _stack("ask_px")
    ask_qty = _stack("ask_qty")

    imb = book_imbalance(bid_qty[:, 0].copy(), ask_qty[:, 0].copy())
    ofi0 = ofi_best(
        bid_px[:, 0].copy(),
        bid_qty[:, 0].copy(),
        ask_px[:, 0].copy(),
        ask_qty[:, 0].copy(),
    )
    ofi_int = integrated_ofi(bid_px, bid_qty, ask_px, ask_qty, depth_scale=depth_scale)
    mid = 0.5 * (bid_px[:, 0] + ask_px[:, 0])
    fwd = forward_log_return(mid.copy(), horizon)

    return df.with_columns(
        pl.Series("book_imbalance", imb),
        pl.Series("ofi_best", ofi0),
        pl.Series("ofi_integrated", ofi_int),
        pl.Series("mid", mid),
        pl.Series("fwd_ret", fwd),
    )
