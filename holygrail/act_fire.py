"""ACT paper-FIRE from existing 180 + TF-agree flags. Leak-free. Observation only.

TIDE: sign(s20_gap_1h). long_only / short_only. FLAT only if gap==0.
FIRE_BUY (v1): tide long AND mom_sign_5m long AND agree_5_1h. FIRE_SELL mirror.
FIRE_BUY (v1+30m): v1 AND agree_5_30 (mom_sign_30m == mom_sign_5m, both nonzero).
Never fire against 1h tide. WAIT is not a miss.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from holygrail.columns import FEATURE_COLUMNS
from holygrail.tf_agree_flags import build_tf_agree_flags

SPREAD_PRICE = 0.00001  # 0.1 pip EURUSD. No spread column in the 180.
PIP = 0.0001
BLOCK_BARS = 12  # 12 × 5m = 1 hour
N_BOOT = 400
N_PLACEBO = 200
SEED = 0
MIN_N_CALL = 200

# Pre-registered confirmatory slices. Frozen before looking at winners.
# Family C (full tide×regime×breath×horizon cross) is descriptive only — not Holm.
CONFIRMATORY: list[dict] = [
    {"id": "P1", "horizon": "5m", "tide": None, "regime": None, "breath": None},
    {"id": "P2", "horizon": "10m", "tide": None, "regime": None, "breath": None},
    {"id": "P3", "horizon": "5m", "tide": "long", "regime": None, "breath": None},
    {"id": "P4", "horizon": "5m", "tide": "short", "regime": None, "breath": None},
    {"id": "P5", "horizon": "5m", "tide": None, "regime": "low", "breath": None},
    {"id": "P6", "horizon": "5m", "tide": None, "regime": "mid", "breath": None},
    {"id": "P7", "horizon": "5m", "tide": None, "regime": "high", "breath": None},
    {"id": "P8", "horizon": "5m", "tide": None, "regime": None, "breath": "breath"},
    {"id": "P9", "horizon": "5m", "tide": None, "regime": None, "breath": "launch"},
    {"id": "P10", "horizon": "10m", "tide": "long", "regime": None, "breath": None},
    {"id": "P11", "horizon": "10m", "tide": "short", "regime": None, "breath": None},
    {"id": "P12", "horizon": "10m", "tide": None, "regime": "low", "breath": None},
    {"id": "P13", "horizon": "10m", "tide": None, "regime": "mid", "breath": None},
    {"id": "P14", "horizon": "10m", "tide": None, "regime": "high", "breath": None},
    {"id": "P15", "horizon": "10m", "tide": None, "regime": None, "breath": "breath"},
    {"id": "P16", "horizon": "10m", "tide": None, "regime": None, "breath": "launch"},
]


def train_bins(atr: np.ndarray, abs_s20: np.ndarray, train: np.ndarray) -> dict:
    a = atr[train]
    g = abs_s20[train]
    a = a[np.isfinite(a) & (a > 0)]
    g = g[np.isfinite(g)]
    return {
        "atr_q": np.quantile(a, [1 / 3, 2 / 3]) if len(a) else np.array([np.nan, np.nan]),
        "s20_q66": float(np.quantile(g, 2 / 3)) if len(g) else np.nan,
    }


def regime_vol(atr: np.ndarray, q) -> np.ndarray:
    out = np.full(len(atr), "mid", dtype=object)
    ok = np.isfinite(atr)
    out[~ok] = "na"
    out[ok & (atr <= q[0])] = "low"
    out[ok & (atr > q[1])] = "high"
    return out


def breath_launch(pullback: np.ndarray, abs_s20: np.ndarray, q66: float) -> np.ndarray:
    out = np.full(len(pullback), "other", dtype=object)
    pb = np.isfinite(pullback) & (pullback != 0)
    out[pb] = "breath"
    launch = (~pb) & np.isfinite(abs_s20) & (abs_s20 >= q66)
    out[launch] = "launch"
    return out


def build_act(X: pd.DataFrame) -> pd.DataFrame:
    """Flags + tide + fire. No y. Known at this 5m close."""
    assert list(X.columns)[:180] == FEATURE_COLUMNS or list(X[FEATURE_COLUMNS].columns) == FEATURE_COLUMNS
    flags = build_tf_agree_flags(X)
    tide = flags["mom_sign_1h"].to_numpy()
    s5 = flags["mom_sign_5m"].to_numpy()
    a51 = flags["agree_5_1h"].to_numpy()
    a530 = flags["agree_5_30"].to_numpy()
    buy = (tide == 1.0) & (s5 == 1.0) & (a51 == 1.0)
    sell = (tide == -1.0) & (s5 == -1.0) & (a51 == 1.0)
    buy30 = buy & (a530 == 1.0)
    sell30 = sell & (a530 == 1.0)
    fire = buy | sell
    fire30 = buy30 | sell30
    side = np.zeros(len(X), dtype=np.float64)
    side[buy] = 1.0
    side[sell] = -1.0
    out = flags.copy()
    out["tide"] = tide
    out["fire_buy"] = buy.astype(np.float64)
    out["fire_sell"] = sell.astype(np.float64)
    out["fire"] = fire.astype(np.float64)
    out["fire_buy_30"] = buy30.astype(np.float64)
    out["fire_sell_30"] = sell30.astype(np.float64)
    out["fire_30"] = fire30.astype(np.float64)
    out["side"] = side
    return out


def holm_reject(pvals: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    m = len(pvals)
    order = np.argsort(pvals)
    reject = np.zeros(m, dtype=bool)
    for k, i in enumerate(order):
        p = pvals[i]
        if not np.isfinite(p):
            break
        if p <= alpha / (m - k):
            reject[i] = True
        else:
            break
    return reject
