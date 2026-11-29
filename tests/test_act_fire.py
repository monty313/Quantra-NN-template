"""ACT FIRE mask is a function of X at t. Mutate next close: FIRE unchanged."""

from __future__ import annotations

import numpy as np
import pandas as pd

from holygrail.act_fire import CONFIRMATORY, build_act
from holygrail.columns import FEATURE_COLUMNS
from holygrail.features import build_features
from holygrail.labels import close2_vs_close, nextclose_vs_close
from holygrail.timing import last_row_of_bar, resample_ohlc
from tests.conftest import make_m1


def test_confirmatory_frozen_16():
    assert len(CONFIRMATORY) == 16
    assert CONFIRMATORY[0]["id"] == "P1"
    assert all(s["horizon"] in ("5m", "10m") for s in CONFIRMATORY)


def test_fire_never_against_tide():
    m1 = make_m1(800, seed=9)
    X = build_features(m1).X
    act = build_act(X)
    buy = act["fire_buy"].to_numpy() == 1.0
    sell = act["fire_sell"].to_numpy() == 1.0
    assert np.all(act.loc[buy, "tide"].to_numpy() == 1.0)
    assert np.all(act.loc[sell, "tide"].to_numpy() == -1.0)
    assert not np.any(buy & sell)
    assert "fire" not in FEATURE_COLUMNS
    fire30 = act["fire_30"].to_numpy() == 1.0
    assert np.all(act.loc[fire30, "fire"].to_numpy() == 1.0)
    assert np.all(act.loc[fire30, "agree_5_30"].to_numpy() == 1.0)
    assert np.all(act.loc[fire30, "agree_5_1h"].to_numpy() == 1.0)
    s30 = act.loc[fire30, "mom_sign_30m"].to_numpy()
    s5 = act.loc[fire30, "mom_sign_5m"].to_numpy()
    assert np.all(s30 == s5)
    assert np.all(s30 != 0)


def _mutate(m1, n_bars):
    last = last_row_of_bar(m1.index, "5min")
    y1, v1 = (nextclose_vs_close if n_bars == 1 else close2_vs_close)(m1)
    i = int(np.flatnonzero(last & v1 & (y1 == 1.0))[8])
    t_open = m1.index[i]
    this_bar = t_open.floor("5min")
    fut = this_bar + pd.Timedelta(minutes=5 * n_bars)
    c5 = resample_ohlc(m1, "5min")
    close_this = float(c5.loc[this_bar, "close"])
    m2 = m1.copy()
    last_n = m2.index[m2.index.floor("5min") == fut][-1]
    new_c = close_this - 0.05
    m2.loc[last_n, "close"] = new_c
    m2.loc[last_n, "high"] = max(float(m2.loc[last_n, "high"]), new_c, float(m2.loc[last_n, "open"]))
    m2.loc[last_n, "low"] = min(float(m2.loc[last_n, "low"]), new_c, float(m2.loc[last_n, "open"]))
    return m2, t_open


def test_mutate_next_close_fire_unchanged():
    m1 = make_m1(800, seed=13)
    m2, t = _mutate(m1, 1)
    cols = ["fire", "fire_30", "side", "tide"]
    a1 = build_act(build_features(m1).X).loc[t, cols].to_numpy(dtype=np.float64)
    a2 = build_act(build_features(m2).X).loc[t, cols].to_numpy(dtype=np.float64)
    assert np.allclose(a1, a2, atol=1e-12)
    i = int(m1.index.get_indexer([t])[0])
    assert nextclose_vs_close(m1)[0][i] == 1.0
    assert nextclose_vs_close(m2)[0][i] == 0.0
