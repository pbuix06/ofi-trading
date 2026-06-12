"""
SQLite experiment tracker.
Log every trial so the Deflated Sharpe Ratio uses an honest trial count.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path


@dataclass
class Trial:
    params_json: str
    dataset_range: str  # e.g. "2024-01-01/2024-12-31"
    sharpe: float
    deflated_sharpe: float
    n_trials_in_family: int  # total trials tested with this parameter family
    notes: str = ""


def _connect(db_path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db(db_path: str | Path = "ofi_experiments.db") -> None:
    """Create the trials table if it doesn't exist."""
    with _connect(db_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS trials (
                id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                ts                  TEXT    NOT NULL,
                params_json         TEXT    NOT NULL,
                dataset_range       TEXT    NOT NULL,
                sharpe              REAL    NOT NULL,
                deflated_sharpe     REAL    NOT NULL,
                n_trials_in_family  INTEGER NOT NULL,
                notes               TEXT    DEFAULT ''
            )
        """)
        conn.commit()


def log_trial(trial: Trial, db_path: str | Path = "ofi_experiments.db") -> int:
    """Insert a trial record; returns the new row id."""
    init_db(db_path)
    ts = datetime.now(UTC).isoformat()
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO trials
                (ts, params_json, dataset_range, sharpe, deflated_sharpe,
                 n_trials_in_family, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                trial.params_json,
                trial.dataset_range,
                trial.sharpe,
                trial.deflated_sharpe,
                trial.n_trials_in_family,
                trial.notes,
            ),
        )
        conn.commit()
        return cur.lastrowid


def count_trials(db_path: str | Path = "ofi_experiments.db") -> int:
    """Total trials logged (use as N in DSR calculation)."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute("SELECT COUNT(*) FROM trials").fetchone()
        return row[0]


def trial_sharpes(db_path: str | Path = "ofi_experiments.db") -> list[float]:
    """
    All logged trial Sharpe ratios, oldest first.

    This is the trial *family* whose cross-sectional variance feeds the Deflated
    Sharpe Ratio's expected-maximum term — the canonical Bailey-López de Prado
    ``V`` (variance of Sharpe estimates *across trials*, not across CV paths of a
    single config, which is degenerate because the Sharpe is scale-invariant).
    """
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute("SELECT sharpe FROM trials ORDER BY id").fetchall()
        return [float(r[0]) for r in rows]
