"""
Order-latency array utilities for hftbacktest.

The latency array format expected by ``BacktestAsset.intp_order_latency`` is a
numpy int64 array of shape (N, 3):

    [[timestamp_ns, entry_latency_ns, response_latency_ns], ...]

where:
  - ``timestamp_ns``: exchange-aligned nanosecond timestamp (same epoch as
    the event data)
  - ``entry_latency_ns``: time from local order submission to exchange receipt
  - ``response_latency_ns``: time from exchange ack/fill to local receipt

Usage::

    # Constant 30 ms each way for the full day
    from backtest.latency import constant_latency_array
    lat = constant_latency_array(
        start_ns=1_700_000_000_000_000_000,
        end_ns  =1_700_086_400_000_000_000,   # +24 h
    )

    # From a measured RTT log (e.g. scripts/latency_probe.py output)
    from backtest.latency import build_latency_array
    lat = build_latency_array(timestamps_ns, rtts_ns)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

_LATENCY_DTYPE = np.dtype(
    [
        ("timestamp_ns", np.int64),
        ("entry_ns", np.int64),
        ("resp_ns", np.int64),
    ]
)


def constant_latency_array(
    start_ns: int,
    end_ns: int,
    entry_ns: int = 30_000_000,
    resp_ns: int = 30_000_000,
    n_points: int = 128,
) -> np.ndarray:
    """
    Return a synthetic constant-latency array spanning [start_ns, end_ns].

    Args:
        start_ns: Start timestamp in nanoseconds (first row).
        end_ns: End timestamp in nanoseconds (last row).
        entry_ns: Order entry latency (local → exchange) in ns. Default 30 ms.
        resp_ns: Order response latency (exchange → local) in ns. Default 30 ms.
        n_points: Number of equally-spaced sample points.

    Returns:
        int64 ndarray of shape (n_points, 3).
    """
    timestamps = np.linspace(start_ns, end_ns, n_points, dtype=np.int64)
    entry_arr = np.full(n_points, entry_ns, dtype=np.int64)
    resp_arr = np.full(n_points, resp_ns, dtype=np.int64)
    return np.column_stack([timestamps, entry_arr, resp_arr]).astype(np.int64)


def build_latency_array(
    timestamps_ns: np.ndarray,
    rtts_ns: np.ndarray,
) -> np.ndarray:
    """
    Convert measured round-trip time (RTT) observations into the hftbacktest
    latency format.

    Assumes symmetric latency: ``entry_ns = resp_ns = rtt_ns // 2``.

    Args:
        timestamps_ns: 1-D int64 array of measurement timestamps (ns epoch).
        rtts_ns: 1-D int64 array of observed RTTs in nanoseconds, same length
                 as ``timestamps_ns``.

    Returns:
        int64 ndarray of shape (N, 3): [timestamp_ns, entry_ns, resp_ns].
    """
    timestamps_ns = np.asarray(timestamps_ns, dtype=np.int64)
    rtts_ns = np.asarray(rtts_ns, dtype=np.int64)
    if timestamps_ns.shape != rtts_ns.shape:
        raise ValueError("timestamps_ns and rtts_ns must have the same shape")
    half = rtts_ns // 2
    return np.column_stack([timestamps_ns, half, half]).astype(np.int64)


def save_latency_npz(arr: np.ndarray, path: str | Path) -> None:
    """
    Save a latency array to npz so it can be passed to ``intp_order_latency``
    as a file path.

    Args:
        arr: Latency array of shape (N, 3), int64.
        path: Destination file path (will have ``.npz`` appended by numpy if
              the suffix is absent).
    """
    np.savez(str(path), data=arr)


def load_latency_npz(path: str | Path) -> np.ndarray:
    """
    Load a latency array previously saved with ``save_latency_npz``.

    Returns:
        int64 ndarray of shape (N, 3).
    """
    loaded = np.load(str(path))
    return loaded["data"].astype(np.int64)
