import json
from pathlib import Path

import pytest

from research.tracker import Trial, count_trials, init_db, log_trial


@pytest.fixture()
def tmp_db(tmp_path: Path) -> Path:
    return tmp_path / "test_experiments.db"


def test_init_creates_table(tmp_db):
    init_db(tmp_db)
    assert tmp_db.exists()


def test_log_trial_returns_id(tmp_db):
    trial = Trial(
        params_json=json.dumps({"horizon": 30, "levels": 5}),
        dataset_range="2024-01-01/2024-06-30",
        sharpe=1.8,
        deflated_sharpe=1.2,
        n_trials_in_family=10,
        notes="baseline",
    )
    row_id = log_trial(trial, tmp_db)
    assert row_id == 1


def test_count_trials(tmp_db):
    trial = Trial(
        params_json="{}",
        dataset_range="2024-01-01/2024-03-31",
        sharpe=0.5,
        deflated_sharpe=0.3,
        n_trials_in_family=3,
    )
    log_trial(trial, tmp_db)
    log_trial(trial, tmp_db)
    assert count_trials(tmp_db) == 2


def test_idempotent_init(tmp_db):
    init_db(tmp_db)
    init_db(tmp_db)  # second call must not raise
    assert tmp_db.exists()
