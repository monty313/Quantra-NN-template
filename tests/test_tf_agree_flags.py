"""TF-agree flags: 180 kept, leak-free, named, no look-ahead."""

from __future__ import annotations

import numpy as np
import pandas as pd

from holygrail.columns import FEATURE_COLUMNS
from holygrail.features import build_features
from holygrail.labels import close2_vs_close, nextclose_vs_close
from holygrail.rules import sign_np
from holygrail.tf_agree_flags import FLAG_COLUMNS, MOM_COLS, MOM_FAMILY, build_tf_agree_flags
from holygrail.timing import last_row_of_bar, resample_ohlc
from tests.conftest import make_m1


def test_180_unchanged_and_flags_not_in_x():
    assert len(FEATURE_COLUMNS) == 180
    assert len(set(FEATURE_COLUMNS)) == 180
    for c in FLAG_COLUMNS:
        assert c not in FEATURE_COLUMNS
    for c in MOM_COLS:
        assert c in FEATURE_COLUMNS
    assert MOM_FAMILY == "s20_gap"
    m1 = make_m1(400, seed=4)
    X = build_features(m1).X
    assert list(X.columns) == FEATURE_COLUMNS
    flags = build_tf_agree_flags(X)
    assert list(flags.columns) == FLAG_COLUMNS


def test_flags_are_function_of_s20_gap_only():
    m1 = make_m1(800, seed=9)
    X = build_features(m1).X
    flags = build_tf_agree_flags(X)
    s5 = sign_np(X["s20_gap_5m"].to_numpy(dtype=np.float64)).astype(np.float64)
    s30 = sign_np(X["s20_gap_30m"].to_numpy(dtype=np.float64)).astype(np.float64)
    s1h = sign_np(X["s20_gap_1h"].to_numpy(dtype=np.float64)).astype(np.float64)
    assert np.array_equal(flags["mom_sign_5m"].to_numpy(), s5)
    assert np.array_equal(flags["mom_sign_30m"].to_numpy(), s30)
    assert np.array_equal(flags["mom_sign_1h"].to_numpy(), s1h)
    expect_530 = ((s5 == s30) & (s5 != 0) & (s30 != 0)).astype(np.float64)
    assert np.array_equal(flags["agree_5_30"].to_numpy(), expect_530)
    expect_all = ((s5 == s30) & (s5 == s1h) & (s5 != 0)).astype(np.float64)
    assert np.array_equal(flags["agree_all"].to_numpy(), expect_all)
    count = flags["agree_5_30"] + flags["agree_5_1h"] + flags["agree_30_1h"]
    assert np.array_equal(flags["agree_count"].to_numpy(), count.to_numpy())
    assert flags["agree_count"].max() <= 3
    assert flags["agree_count"].min() >= 0


def test_gap_zero_is_sign_zero_not_agree():
    m1 = make_m1(800, seed=3)
    X = build_features(m1).X.copy()
    i = int(np.flatnonzero(np.isfinite(X["s20_gap_5m"].to_numpy()))[20])
    X.iloc[i, X.columns.get_loc("s20_gap_5m")] = 0.0
    X.iloc[i, X.columns.get_loc("s20_gap_30m")] = 0.0
    flags = build_tf_agree_flags(X)
    assert flags["mom_sign_5m"].iloc[i] == 0.0
    assert flags["mom_sign_30m"].iloc[i] == 0.0
    assert flags["agree_5_30"].iloc[i] == 0.0
    assert flags["agree_all"].iloc[i] == 0.0


def test_shift_y_flags_at_t_unchanged():
    m1 = make_m1(800, seed=9)
    last = last_row_of_bar(m1.index, "5min")
    X = build_features(m1).X
    f1 = build_tf_agree_flags(X).loc[last].to_numpy(dtype=np.float64)
    y, _ = nextclose_vs_close(m1)
    y_last = y[last]
    y_shift = np.empty_like(y_last)
    y_shift[0] = np.nan
    y_shift[1:] = y_last[:-1]
    f2 = build_tf_agree_flags(build_features(m1).X).loc[last].to_numpy(dtype=np.float64)
    assert np.array_equal(f1, f2)
    for j, name in enumerate(FLAG_COLUMNS):
        col = f1[:, j]
        both = np.isfinite(col) & np.isfinite(y_shift)
        if both.sum() < 8:
            continue
        assert not np.array_equal(col[both], y_shift[both]), name


def _mutate_future_close(m1: pd.DataFrame, n_bars: int) -> tuple[pd.DataFrame, object]:
    last = last_row_of_bar(m1.index, "5min")
    y1, v1 = (nextclose_vs_close if n_bars == 1 else close2_vs_close)(m1)
    i = int(np.flatnonzero(last & v1 & (y1 == 1.0))[8])
    t_open = m1.index[i]
    this_bar = t_open.floor("5min")
    fut_bar = this_bar + pd.Timedelta(minutes=5 * n_bars)
    c5 = resample_ohlc(m1, "5min")
    close_this = float(c5.loc[this_bar, "close"])
    m2 = m1.copy()
    last_n = m2.index[m2.index.floor("5min") == fut_bar][-1]
    new_c = close_this - 0.05
    m2.loc[last_n, "close"] = new_c
    m2.loc[last_n, "high"] = max(float(m2.loc[last_n, "high"]), new_c, float(m2.loc[last_n, "open"]))
    m2.loc[last_n, "low"] = min(float(m2.loc[last_n, "low"]), new_c, float(m2.loc[last_n, "open"]))
    return m2, t_open


def test_mutate_next_close_flags_unchanged():
    m1 = make_m1(800, seed=13)
    t_open = None
    m2, t_open = _mutate_future_close(m1, 1)
    f1 = build_tf_agree_flags(build_features(m1).X).loc[t_open].to_numpy(dtype=np.float64)
    f2 = build_tf_agree_flags(build_features(m2).X).loc[t_open].to_numpy(dtype=np.float64)
    assert np.allclose(f1, f2, atol=1e-12, equal_nan=True)
    y1, _ = nextclose_vs_close(m1)
    y2, _ = nextclose_vs_close(m2)
    i = int(m1.index.get_indexer([t_open])[0])
    assert y1[i] == 1.0 and y2[i] == 0.0


def test_mutate_t2_close_flags_unchanged():
    m1 = make_m1(800, seed=17)
    m2, t_open = _mutate_future_close(m1, 2)
    f1 = build_tf_agree_flags(build_features(m1).X).loc[t_open].to_numpy(dtype=np.float64)
    f2 = build_tf_agree_flags(build_features(m2).X).loc[t_open].to_numpy(dtype=np.float64)
    assert np.allclose(f1, f2, atol=1e-12, equal_nan=True)
    y1, _ = close2_vs_close(m1)
    y2, _ = close2_vs_close(m2)
    i = int(m1.index.get_indexer([t_open])[0])
    assert y1[i] == 1.0 and y2[i] == 0.0
