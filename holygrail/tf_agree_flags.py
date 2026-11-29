"""Leak-free TF-agree flags. Encoding of existing s20_gap signs. Not new indicators.

Flags use only columns already in the 180 at this 5m close. HTF s20_gap is the
developing 30m/1h bar from completed 1m (Stage 1 SNAPSHOT_MODE=live_1m,
HTF_BAR_MODE=developing). The 180 list is unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from holygrail.columns import FEATURE_COLUMNS
from holygrail.rules import sign_np

# Close − SMA20 / ATR14, already in the 180. Same family on 5m / 30m / 1h.
MOM_FAMILY = "s20_gap"
MOM_COLS = ("s20_gap_5m", "s20_gap_30m", "s20_gap_1h")

FLAG_COLUMNS: list[str] = [
    "mom_sign_5m",
    "mom_sign_30m",
    "mom_sign_1h",
    "agree_5_30",
    "agree_5_1h",
    "agree_30_1h",
    "agree_all",
    "agree_count",
]

assert len(FEATURE_COLUMNS) == 180
assert all(c in FEATURE_COLUMNS for c in MOM_COLS)
assert not any(c in FEATURE_COLUMNS for c in FLAG_COLUMNS)


def _pair_agree(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """1 if both nonzero and equal. Gap==0 (sign 0) does not count as agree."""
    return ((a == b) & (a != 0) & (b != 0)).astype(np.float64)


def build_tf_agree_flags(X: pd.DataFrame) -> pd.DataFrame:
    """Eight flags from s20_gap_{5m,30m,1h}. Index aligned with X. Never looks at y."""
    g5 = X["s20_gap_5m"].to_numpy(dtype=np.float64)
    g30 = X["s20_gap_30m"].to_numpy(dtype=np.float64)
    g1h = X["s20_gap_1h"].to_numpy(dtype=np.float64)
    s5 = sign_np(g5).astype(np.float64)
    s30 = sign_np(g30).astype(np.float64)
    s1h = sign_np(g1h).astype(np.float64)
    a530 = _pair_agree(s5, s30)
    a51h = _pair_agree(s5, s1h)
    a301h = _pair_agree(s30, s1h)
    agree_all = ((s5 == s30) & (s5 == s1h) & (s5 != 0)).astype(np.float64)
    out = pd.DataFrame(
        {
            "mom_sign_5m": s5,
            "mom_sign_30m": s30,
            "mom_sign_1h": s1h,
            "agree_5_30": a530,
            "agree_5_1h": a51h,
            "agree_30_1h": a301h,
            "agree_all": agree_all,
            "agree_count": a530 + a51h + a301h,
        },
        index=X.index,
    )
    return out[FLAG_COLUMNS]


def gap_zero_counts(X: pd.DataFrame) -> dict[str, int]:
    return {
        "n_gap_zero_5m": int((X["s20_gap_5m"].to_numpy(dtype=np.float64) == 0.0).sum()),
        "n_gap_zero_30m": int((X["s20_gap_30m"].to_numpy(dtype=np.float64) == 0.0).sum()),
        "n_gap_zero_1h": int((X["s20_gap_1h"].to_numpy(dtype=np.float64) == 0.0).sum()),
    }
