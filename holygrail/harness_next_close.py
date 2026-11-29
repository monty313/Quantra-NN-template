"""Scored heads: 5m and 10m close-to-close. Typical-price labels are reference only.

Prediction time: right after a 5m bar closes. Direction only. No new columns.
"""

from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

from holygrail.columns import FEATURE_COLUMNS, SCALER_COLUMNS
from holygrail.config import SCALER_QUANTILE_RANGE
from holygrail.features import build_features
from holygrail.io import load_mt5_m1
from holygrail.labels import (
    build_labels,
    close2_vs_close,
    nextclose_vs_close,
)
from holygrail.models.logistic import LogisticPolicy
from holygrail.policy import decode_y
from holygrail.timing import last_row_of_bar, resample_ohlc

SEED = 0
C = 1.0
MAX_ITER = 400
FOLD = "fold_60_20"
N_COLUMNS = 180
CSV_DEFAULT = "data/mt5_raw/EURUSD_M1_202101131130_202605270000_2020_2026.csv"
DATA_DEFAULT = Path("data/processed_round2")
STORE_DEFAULT = Path("/cursor/stores/bc-63d4488e-eaab-49e7-b822-99139192b098/docs")

GOAL_HEADS = {
    "5m": {
        "label": "y_5m_nextclose_vs_close",
        "n_bars": 1,
        "purge_minutes": 5,
        "embargo_minutes": 5,
        "builder": nextclose_vs_close,
    },
    "10m": {
        "label": "y_5m_close2_vs_close",
        "n_bars": 2,
        "purge_minutes": 10,
        "embargo_minutes": 10,
        "builder": close2_vs_close,
    },
}

REFERENCE_LABELS = (
    "y_5m_dir",
    "y_5m_nextclose_vs_typ",
    "y_5m_close2_vs_typ",
)

assert len(FEATURE_COLUMNS) == N_COLUMNS


def fit_scaler(X: pd.DataFrame, cols: list[str]) -> RobustScaler:
    scaler = RobustScaler(quantile_range=SCALER_QUANTILE_RANGE)
    scaler.fit(X[cols].to_numpy(dtype=np.float64))
    scale = scaler.scale_.copy()
    scale[~np.isfinite(scale) | (scale == 0)] = 1.0
    scaler.scale_ = scale
    return scaler


def apply_scaler(X: pd.DataFrame, scaler: RobustScaler, cols: list[str]) -> pd.DataFrame:
    out = X.copy()
    arr = scaler.transform(out[cols].to_numpy(dtype=np.float64)).astype(np.float32, copy=False)
    for i, c in enumerate(cols):
        out[c] = arr[:, i]
    return out


def fold_slices(n: int) -> dict:
    sealed = int(n * 0.80)
    return {
        "name": FOLD,
        "train": (0, int(n * 0.60)),
        "val": (int(n * 0.60), sealed),
        "sealed": (sealed, n),
    }


def purge_train(
    times: pd.DatetimeIndex,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    *,
    purge_minutes: int,
    embargo_minutes: int,
) -> np.ndarray:
    val_start = times[val_idx[0]]
    cutoff = val_start - pd.Timedelta(minutes=purge_minutes + embargo_minutes)
    return train_idx[times[train_idx] <= cutoff]


def to_signed(y01: np.ndarray) -> np.ndarray:
    y01 = np.asarray(y01, dtype=np.float64)
    out = np.full(y01.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(y01)
    out[ok] = np.where(y01[ok] == 1.0, 1.0, -1.0)
    return out


def acc_01(y: np.ndarray, pred: np.ndarray) -> dict:
    y = np.asarray(y)
    pred = np.asarray(pred)
    ok = np.isfinite(y) & np.isfinite(pred)
    n = int(ok.sum())
    if n == 0:
        return {"n": 0, "acc": None, "n_dropped": int(len(y) - n)}
    return {"n": n, "acc": float(np.mean(y[ok] == pred[ok])), "n_dropped": int(len(y) - n)}


def make_y_close_ahead(close_now: np.ndarray, close_fut: np.ndarray) -> np.ndarray:
    y = np.full(len(close_now), np.nan, dtype=np.float64)
    move = close_fut - close_now
    ok = np.isfinite(move) & (move != 0.0)
    y[ok] = np.where(move[ok] > 0.0, 1.0, 0.0)
    return y


def persist_sign(close_t: np.ndarray, close_tm1: np.ndarray) -> np.ndarray:
    out = np.full(len(close_t), np.nan, dtype=np.float64)
    d = close_t - close_tm1
    ok = np.isfinite(d) & (d != 0.0)
    out[ok] = np.where(d[ok] > 0.0, 1.0, 0.0)
    return out


def _rows_equal(a: np.ndarray, b: np.ndarray) -> None:
    assert np.array_equal(np.isnan(a), np.isnan(b))
    finite = np.isfinite(a)
    assert np.allclose(a[finite], b[finite], atol=1e-12, equal_nan=True)


def leak_shift_y_x_unchanged(m1: pd.DataFrame, builder) -> None:
    last = last_row_of_bar(m1.index, "5min")
    X = build_features(m1).X.loc[last][FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y, _ = builder(m1)
    y_last = y[last]
    y_shift = np.empty_like(y_last)
    y_shift[0] = np.nan
    y_shift[1:] = y_last[:-1]
    X2 = build_features(m1).X.loc[last][FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    _rows_equal(X, X2)
    for j, name in enumerate(FEATURE_COLUMNS):
        col = X[:, j]
        both = np.isfinite(col) & np.isfinite(y_shift)
        if both.sum() < 8:
            continue
        assert not np.array_equal(col[both], y_shift[both]), name


def leak_mutate_future_flips_y_not_x(m1: pd.DataFrame, builder, n_bars: int) -> None:
    last = last_row_of_bar(m1.index, "5min")
    y1, v1 = builder(m1)
    i = int(np.flatnonzero(last & v1 & (y1 == 1.0))[8])
    t_open = m1.index[i]
    this_bar = t_open.floor("5min")
    fut_bar = this_bar + pd.Timedelta(minutes=5 * n_bars)
    c5 = resample_ohlc(m1, "5min")
    close_this = float(c5.loc[this_bar, "close"])
    row = build_features(m1).X.loc[t_open].to_numpy(dtype=np.float64).copy()
    m2 = m1.copy()
    last_n = m2.index[m2.index.floor("5min") == fut_bar][-1]
    new_c = close_this - 0.05
    m2.loc[last_n, "close"] = new_c
    m2.loc[last_n, "high"] = max(float(m2.loc[last_n, "high"]), new_c, float(m2.loc[last_n, "open"]))
    m2.loc[last_n, "low"] = min(float(m2.loc[last_n, "low"]), new_c, float(m2.loc[last_n, "open"]))
    y2, v2 = builder(m2)
    row2 = build_features(m2).X.loc[t_open].to_numpy(dtype=np.float64)
    _rows_equal(row, row2)
    assert v1[i] and v2[i]
    assert y1[i] == 1.0
    assert y2[i] == 0.0


def labels_never_in_x(m1: pd.DataFrame) -> None:
    ft = build_features(m1)
    lab = build_labels(m1, ft)
    for name in list(GOAL_HEADS[k]["label"] for k in GOAL_HEADS) + list(REFERENCE_LABELS):
        assert name not in ft.X.columns
        assert name not in FEATURE_COLUMNS
    assert lab.y_5m_dir is lab.y_5m
    assert lab.label_valid_nextclose_vs_close.any()
    assert lab.label_valid_close2_vs_close.any()
    assert lab.label_valid_nextclose_vs_typ.any()
    assert lab.label_valid_close2_vs_typ.any()


def data_ready(data: Path = DATA_DEFAULT, csv_path: str = CSV_DEFAULT) -> bool:
    return Path(data, "X_180.parquet").is_file() and Path(data, "y.parquet").is_file() and Path(csv_path).is_file()


def score_head(
    *,
    key: str,
    y_all: np.ndarray,
    X180: pd.DataFrame,
    times: pd.DatetimeIndex,
    persist: np.ndarray,
    train_raw: np.ndarray,
    val_idx: np.ndarray,
    rng: np.random.Generator,
) -> tuple[dict, list[dict]]:
    spec = GOAL_HEADS[key]
    label = spec["label"]
    purge = int(spec["purge_minutes"])
    embargo = int(spec["embargo_minutes"])
    train_idx = purge_train(
        times, train_raw, val_idx, purge_minutes=purge, embargo_minutes=embargo
    )
    ok_tr = np.isfinite(y_all[train_idx])
    ok_va = np.isfinite(y_all[val_idx])
    train_use = train_idx[ok_tr]
    val_use = val_idx[ok_va]
    ytr = y_all[train_use]
    yva = y_all[val_use]
    Xtr = X180.iloc[train_use]
    Xva = X180.iloc[val_use]
    scaler = fit_scaler(Xtr, SCALER_COLUMNS)
    pol = LogisticPolicy(C=C, max_iter=MAX_ITER)
    pol.fit(apply_scaler(Xtr[FEATURE_COLUMNS], scaler, SCALER_COLUMNS), to_signed(ytr))
    proba = pol.predict_proba(apply_scaler(Xva[FEATURE_COLUMNS], scaler, SCALER_COLUMNS))
    pred = (decode_y(proba.argmax(axis=1)) > 0).astype(np.float64)
    model = acc_01(yva, pred)
    maj = 1.0 if float((ytr == 1.0).mean()) >= 0.5 else 0.0
    majority = acc_01(yva, np.full(len(yva), maj))
    persist_m = acc_01(yva, persist[val_use])
    y_shuf = rng.permutation(yva)
    placebo = acc_01(y_shuf, pred)
    report = {
        "head": key,
        "label": label,
        "n_bars": spec["n_bars"],
        "purge_minutes": purge,
        "embargo_minutes": embargo,
        "n_train": int(len(train_use)),
        "n_val": int(len(val_use)),
        "ties_val": int((~ok_va).sum()),
        "logistic_180": model,
        "majority": majority,
        "persist": persist_m,
        "placebo_shuffled_label": placebo,
        "majority_class": maj,
        "n_columns": N_COLUMNS,
        "seed": SEED,
        "fold": FOLD,
        "C": C,
    }
    today = date.today().isoformat()
    trials = [
        {
            "date": today,
            "label": label,
            "features": "180",
            "seed": SEED,
            "fold": FOLD,
            "model": name,
            "n": row["n"],
            "accuracy": row["acc"],
            "ties_dropped": report["ties_val"],
            "purge_minutes": purge,
            "embargo_minutes": embargo,
        }
        for name, row in (
            ("logistic_180", model),
            ("majority", majority),
            ("persist_close_t_vs_tminus1", persist_m),
            ("placebo_shuffled_label", placebo),
        )
    ]
    return report, trials


def append_trials(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "date",
        "label",
        "features",
        "seed",
        "fold",
        "model",
        "n",
        "accuracy",
        "ties_dropped",
        "purge_minutes",
        "embargo_minutes",
    ]
    exists = path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if not exists:
            w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})


def run(
    *,
    data: Path = DATA_DEFAULT,
    csv_path: str = CSV_DEFAULT,
    store: Path = STORE_DEFAULT,
    log_trials: bool = True,
) -> dict:
    data = Path(data)
    store = Path(store)
    X180 = pd.read_parquet(data / "X_180.parquet")[FEATURE_COLUMNS]
    yf = pd.read_parquet(data / "y.parquet")
    n = len(yf)
    assert len(X180) == n
    assert list(X180.columns) == FEATURE_COLUMNS
    times = pd.DatetimeIndex(yf["last_1m"])
    m1 = load_mt5_m1(csv_path)
    c5 = resample_ohlc(m1, "5min")
    bar = pd.DatetimeIndex(yf["open_time"])
    close_t = c5["close"].reindex(bar).to_numpy(dtype=np.float64)
    close_t1 = c5["close"].reindex(bar + pd.Timedelta(minutes=5)).to_numpy(dtype=np.float64)
    close_t2 = c5["close"].reindex(bar + pd.Timedelta(minutes=10)).to_numpy(dtype=np.float64)
    close_tm1 = c5["close"].reindex(bar - pd.Timedelta(minutes=5)).to_numpy(dtype=np.float64)
    persist = persist_sign(close_t, close_tm1)
    ys = {
        "5m": make_y_close_ahead(close_t, close_t1),
        "10m": make_y_close_ahead(close_t, close_t2),
    }
    spec = fold_slices(n)
    val_idx = np.arange(*spec["val"])
    train_raw = np.arange(*spec["train"])
    sealed_idx = np.arange(*spec["sealed"])
    assert val_idx[-1] < sealed_idx[0]
    rng = np.random.default_rng(SEED)
    heads = {}
    trials: list[dict] = []
    for key in ("5m", "10m"):
        rep, tr = score_head(
            key=key,
            y_all=ys[key],
            X180=X180,
            times=times,
            persist=persist,
            train_raw=train_raw,
            val_idx=val_idx,
            rng=rng,
        )
        heads[key] = rep
        trials.extend(tr)
    out = {
        "goal": "close-to-close direction after a 5m close",
        "not_the_goal": list(REFERENCE_LABELS),
        "fold": FOLD,
        "seed": SEED,
        "n_columns": N_COLUMNS,
        "n_parquet": n,
        "n_sealed": int(len(sealed_idx)),
        "sealed_scored": False,
        "new_columns": False,
        "heads": heads,
    }
    if log_trials:
        store.mkdir(parents=True, exist_ok=True)
        tpath = store / "harness-next-close-trials.csv"
        append_trials(tpath, trials)
        out["trials_log"] = str(tpath)
    return out


def pp(x) -> str:
    if x is None:
        return "—"
    return f"{100.0 * float(x):.2f}%"


def write_doc(path: Path, result: dict) -> None:
    h5 = result["heads"]["5m"]
    h10 = result["heads"]["10m"]
    lines = [
        "# Harness — next close (the goal)",
        "",
        "Two scored heads. Direction only. Predict right after a 5m bar closes.",
        "180 columns, fold_60_20, logistic C=1, seed 0, train-only scaler. Sealed unscored.",
        "No new columns. Typical-price labels stay in the repo as **reference only**.",
        "",
        "## How to run",
        "",
        "```",
        "pytest tests/test_harness_next_close.py -q",
        "python -m holygrail.harness_next_close",
        "```",
        "",
        "Needs `data/processed_round2/X_180.parquet` and the EURUSD 1m CSV.",
        "",
        "## Current val",
        "",
        "| Head | Label | Purge | Embargo | n | 180 | Majority | Persist sign(close_t − close_{t−1}) | Placebo |",
        "|---|---|---|---|---|---|---|---|---|",
        (
            f"| 5 minutes | `{h5['label']}` | {h5['purge_minutes']}m | {h5['embargo_minutes']}m | "
            f"{h5['n_val']:,} | **{pp(h5['logistic_180']['acc'])}** | {pp(h5['majority']['acc'])} | "
            f"{pp(h5['persist']['acc'])} | {pp(h5['placebo_shuffled_label']['acc'])} |"
        ),
        (
            f"| 10 minutes | `{h10['label']}` | {h10['purge_minutes']}m | {h10['embargo_minutes']}m | "
            f"{h10['n_val']:,} | **{pp(h10['logistic_180']['acc'])}** | {pp(h10['majority']['acc'])} | "
            f"{pp(h10['persist']['acc'])} | {pp(h10['placebo_shuffled_label']['acc'])} |"
        ),
        "",
        f"Ties dropped (val): 5m {h5['ties_val']:,}, 10m {h10['ties_val']:,}.",
        "",
        "## Not the goal",
        "",
        "- `y_5m_dir`, `y_5m_nextclose_vs_typ`, `y_5m_close2_vs_typ` — typical-price labels. Reference only. Do not score them as the primary result.",
        "- Sealed newest 20%. Do not open it.",
        "- PR #1. Do not touch it.",
        "- New feature columns. Do not add them.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    result = run()
    store = STORE_DEFAULT
    write_doc(store / "harness-next-close.md", result)
    repo_docs = Path("docs/harness-next-close.md")
    write_doc(repo_docs, result)
    (store / "harness-next-close.json").write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps({k: result["heads"][k]["logistic_180"] for k in ("5m", "10m")}, indent=2))
    print(f"wrote {store / 'harness-next-close.md'}")
    print(f"wrote {repo_docs}")


if __name__ == "__main__":
    main()
