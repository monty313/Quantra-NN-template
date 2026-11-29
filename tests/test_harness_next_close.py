"""Harness for the two scored close-to-close heads. Typical-price labels are reference only."""

from __future__ import annotations

from pathlib import Path

import pytest

from holygrail.columns import FEATURE_COLUMNS
from holygrail.harness_next_close import (
    DATA_DEFAULT,
    GOAL_HEADS,
    N_COLUMNS,
    REFERENCE_LABELS,
    data_ready,
    labels_never_in_x,
    leak_mutate_future_flips_y_not_x,
    leak_shift_y_x_unchanged,
    run,
)
from tests.conftest import make_m1

assert N_COLUMNS == 180
assert len(FEATURE_COLUMNS) == 180


@pytest.mark.parametrize("key", ["5m", "10m"])
def test_leak_shift_y_leaves_x(key):
    spec = GOAL_HEADS[key]
    leak_shift_y_x_unchanged(make_m1(800, seed=9), spec["builder"])


@pytest.mark.parametrize("key", ["5m", "10m"])
def test_leak_mutate_future_close_flips_y_not_x(key):
    spec = GOAL_HEADS[key]
    leak_mutate_future_flips_y_not_x(make_m1(800, seed=13 if key == "5m" else 17), spec["builder"], spec["n_bars"])


def test_goal_and_reference_labels_never_in_x():
    labels_never_in_x(make_m1(400, seed=4))
    for name in list(h["label"] for h in GOAL_HEADS.values()) + list(REFERENCE_LABELS):
        assert name not in FEATURE_COLUMNS


@pytest.mark.skipif(not data_ready(), reason="processed_round2 parquet or EURUSD CSV missing")
def test_score_both_heads_fold_60_20():
    result = run(log_trials=True)
    assert result["sealed_scored"] is False
    assert result["new_columns"] is False
    assert result["n_columns"] == 180
    assert result["not_the_goal"] == list(REFERENCE_LABELS)
    for key in ("5m", "10m"):
        h = result["heads"][key]
        assert h["label"] == GOAL_HEADS[key]["label"]
        assert h["purge_minutes"] == GOAL_HEADS[key]["purge_minutes"]
        assert h["embargo_minutes"] == GOAL_HEADS[key]["embargo_minutes"]
        assert h["n_val"] > 10_000
        acc = h["logistic_180"]["acc"]
        maj = h["majority"]["acc"]
        persist = h["persist"]["acc"]
        placebo = h["placebo_shuffled_label"]["acc"]
        assert acc is not None and maj is not None and persist is not None
        assert 0.45 <= placebo <= 0.55
        print(
            f"{key} 180={acc:.4f} majority={maj:.4f} persist={persist:.4f} placebo={placebo:.4f} "
            f"purge={h['purge_minutes']} embargo={h['embargo_minutes']}",
            flush=True,
        )
    trials = Path("/cursor/stores/bc-63d4488e-eaab-49e7-b822-99139192b098/docs/harness-next-close-trials.csv")
    assert trials.is_file()
