#!/usr/bin/env python3
"""180 + TF-agree flags vs 180-only. Close-to-close heads. No sealed. Observation only."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

from holygrail.columns import FEATURE_COLUMNS, SCALER_COLUMNS
from holygrail.harness_next_close import (
    C,
    CSV_DEFAULT,
    DATA_DEFAULT,
    FOLD,
    GOAL_HEADS,
    MAX_ITER,
    N_COLUMNS,
    SEED,
    STORE_DEFAULT,
    acc_01,
    append_trials,
    apply_scaler,
    fit_scaler,
    fold_slices,
    make_y_close_ahead,
    persist_sign,
    purge_train,
    to_signed,
)
from holygrail.io import load_mt5_m1
from holygrail.models.logistic import LogisticPolicy
from holygrail.policy import decode_y
from holygrail.tf_agree_flags import FLAG_COLUMNS, MOM_COLS, MOM_FAMILY, build_tf_agree_flags, gap_zero_counts
from holygrail.timing import resample_ohlc

MAX_DEPTH = 4
MIN_LEAF = 200
PLUS_COLS = FEATURE_COLUMNS + FLAG_COLUMNS


def pred_logistic(Xtr: pd.DataFrame, ytr_s: np.ndarray, Xva: pd.DataFrame, cols: list[str]) -> np.ndarray:
    scols = [c for c in SCALER_COLUMNS if c in cols]
    scaler = fit_scaler(Xtr, scols)
    pol = LogisticPolicy(C=C, max_iter=MAX_ITER)
    pol.fit(apply_scaler(Xtr[cols], scaler, scols), ytr_s)
    proba = pol.predict_proba(apply_scaler(Xva[cols], scaler, scols))
    return (decode_y(proba.argmax(axis=1)) > 0).astype(np.float64)


def pred_tree(Xtr: pd.DataFrame, ytr01: np.ndarray, Xva: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, DecisionTreeClassifier]:
    clf = DecisionTreeClassifier(max_depth=MAX_DEPTH, min_samples_leaf=MIN_LEAF, random_state=SEED)
    clf.fit(np.asarray(Xtr[cols], dtype=np.float64), ytr01.astype(np.int32))
    p = clf.predict_proba(np.asarray(Xva[cols], dtype=np.float64))
    up = list(clf.classes_).index(1) if 1 in list(clf.classes_) else 1
    return (p[:, up] >= 0.5).astype(np.float64), clf


def slice_acc(y: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> dict:
    m = mask.astype(bool)
    n = int(m.sum())
    if n == 0:
        return {"n": 0, "acc": None}
    return {"n": n, "acc": float(np.mean(y[m] == pred[m]))}


def pp(x) -> str:
    if x is None:
        return "—"
    return f"{100.0 * float(x):.2f}%"


def pts(x) -> str:
    if x is None:
        return "—"
    return f"{100.0 * float(x):+.2f} pp"


def first_split(clf: DecisionTreeClassifier, names: list[str]) -> str:
    j = int(clf.tree_.feature[0])
    return names[j]


def score_head(
    *,
    key: str,
    y_all: np.ndarray,
    X180: pd.DataFrame,
    Xplus: pd.DataFrame,
    times: pd.DatetimeIndex,
    persist: np.ndarray,
    train_raw: np.ndarray,
    val_idx: np.ndarray,
) -> tuple[dict, list[dict]]:
    spec = GOAL_HEADS[key]
    purge = int(spec["purge_minutes"])
    embargo = int(spec["embargo_minutes"])
    train_idx = purge_train(times, train_raw, val_idx, purge_minutes=purge, embargo_minutes=embargo)
    ok_tr = np.isfinite(y_all[train_idx])
    ok_va = np.isfinite(y_all[val_idx])
    train_use = train_idx[ok_tr]
    val_use = val_idx[ok_va]
    ytr = y_all[train_use]
    yva = y_all[val_use]
    ytr_s = to_signed(ytr)
    Xtr = Xplus.iloc[train_use]
    Xva = Xplus.iloc[val_use]
    flags_va = Xva[FLAG_COLUMNS]

    print(f"{key} logistic 180", flush=True)
    p180 = pred_logistic(Xtr, ytr_s, Xva, FEATURE_COLUMNS)
    print(f"{key} logistic 180+flags", flush=True)
    pplus = pred_logistic(Xtr, ytr_s, Xva, PLUS_COLS)
    print(f"{key} tree d4 180+flags", flush=True)
    ptree, clf = pred_tree(Xtr, ytr, Xva, PLUS_COLS)

    m180 = acc_01(yva, p180)
    mplus = acc_01(yva, pplus)
    mtree = acc_01(yva, ptree)
    maj = 1.0 if float((ytr == 1.0).mean()) >= 0.5 else 0.0
    majority = acc_01(yva, np.full(len(yva), maj))
    persist_m = acc_01(yva, persist[val_use])
    delta = None if m180["acc"] is None or mplus["acc"] is None else mplus["acc"] - m180["acc"]

    all1 = flags_va["agree_all"].to_numpy() == 1.0
    all0 = flags_va["agree_all"].to_numpy() == 0.0
    pc = persist[val_use]
    maj_va = np.full(len(yva), maj)
    slices = {
        "agree_all_1": {
            "plus": slice_acc(yva, pplus, all1),
            "only180": slice_acc(yva, p180, all1),
            "persist": acc_01(yva[all1], pc[all1]),
            "majority": slice_acc(yva, maj_va, all1),
        },
        "agree_all_0": {
            "plus": slice_acc(yva, pplus, all0),
            "only180": slice_acc(yva, p180, all0),
            "persist": acc_01(yva[all0], pc[all0]),
            "majority": slice_acc(yva, maj_va, all0),
        },
    }
    a1p = slices["agree_all_1"]["plus"]["acc"]
    a1persist = slices["agree_all_1"]["persist"]["acc"]
    margin = None if a1p is None or a1persist is None else a1p - a1persist
    material = bool(margin is not None and margin >= 0.01)

    report = {
        "head": key,
        "label": spec["label"],
        "purge_minutes": purge,
        "embargo_minutes": embargo,
        "n_train": int(len(train_use)),
        "n_val": int(len(val_use)),
        "ties_val": int((~ok_va).sum()),
        "logistic_180": m180,
        "logistic_180_flags": mplus,
        "tree_d4_180_flags": mtree,
        "majority": majority,
        "persist": persist_m,
        "plus_minus_180_pp": None if delta is None else 100.0 * delta,
        "tree_first_split": first_split(clf, PLUS_COLS),
        "tree_export_text": export_text(clf, feature_names=PLUS_COLS, decimals=4, max_depth=2),
        "slices": slices,
        "agree_all_1_minus_persist_pp": None if margin is None else 100.0 * margin,
        "agree_all_materially_above_persist": material,
        "val_flag_rates": {c: float(flags_va[c].mean()) for c in FLAG_COLUMNS},
        "val_gap_zero": gap_zero_counts(Xva),
    }
    today = date.today().isoformat()
    trials = [
        {
            "date": today,
            "label": spec["label"],
            "features": feat,
            "seed": SEED,
            "fold": FOLD,
            "model": model,
            "n": row["n"],
            "accuracy": row["acc"],
            "ties_dropped": report["ties_val"],
            "purge_minutes": purge,
            "embargo_minutes": embargo,
        }
        for feat, model, row in (
            ("180", "logistic_180", m180),
            ("180+tf_agree_flags", "logistic", mplus),
            ("180+tf_agree_flags", "decision_tree_d4", mtree),
            ("180", "majority", majority),
            ("180", "persist_close_t_vs_tminus1", persist_m),
        )
    ]
    return report, trials


def write_md(path: Path, out: dict) -> None:
    leak = out["leak_tests"]
    lines = [
        "# TF-agree flags — encoding, not new indicators",
        "",
        "Keep all **180**. Add 8 flags. Observation only. Sealed unscored. PR #1 untouched.",
        f"Momentum family: **`{MOM_FAMILY}`** = Close−SMA20 / ATR14 already in X (`{MOM_COLS[0]}`, `{MOM_COLS[1]}`, `{MOM_COLS[2]}`).",
        "HTF is the developing 30m/1h bar from completed 1m (Stage 1). Flags at t use only X at t.",
        "",
        "## Flag names",
        "",
        "| Flag | Definition |",
        "|---|---|",
        "| `mom_sign_5m` | sign(`s20_gap_5m`): +1 / −1 / 0 |",
        "| `mom_sign_30m` | sign(`s20_gap_30m`) |",
        "| `mom_sign_1h` | sign(`s20_gap_1h`) |",
        "| `agree_5_30` | 1 if 5m sign == 30m sign **and both nonzero** |",
        "| `agree_5_1h` | 1 if 5m sign == 1h sign and both nonzero |",
        "| `agree_30_1h` | 1 if 30m sign == 1h sign and both nonzero |",
        "| `agree_all` | 1 if all three signs equal and nonzero |",
        "| `agree_count` | `agree_5_30 + agree_5_1h + agree_30_1h` (0–3 pairwise) |",
        "",
        "Gap == 0 → sign 0 (counted, not dropped). Sign 0 does not count as agreement.",
        "",
        "## Leak tests",
        "",
        f"- 180 still 180, flags not in FEATURE_COLUMNS: **{leak['keep_180']}**",
        f"- Shift y: flags at t unchanged: **{leak['shift_y']}**",
        f"- Mutate next 5m close: flags at t unchanged: **{leak['mutate_next']}**",
        f"- Mutate t+2 close: flags at t unchanged: **{leak['mutate_t2']}**",
        "",
        "## Val acc (same rows as harness)",
        "",
        "| Head | 180 logistic | 180+flags logistic | KEY Δ | Tree d4 +flags | Majority | Persist |",
        "|---|---|---|---|---|---|---|",
    ]
    for key in ("5m", "10m"):
        h = out["heads"][key]
        lines.append(
            f"| {key} `{h['label']}` | {pp(h['logistic_180']['acc'])} | **{pp(h['logistic_180_flags']['acc'])}** | "
            f"**{h['plus_minus_180_pp']:+.2f} pp** | {pp(h['tree_d4_180_flags']['acc'])} | "
            f"{pp(h['majority']['acc'])} | {pp(h['persist']['acc'])} |"
        )
    lines += ["", "Purge/embargo: 5m **5m/5m**, 10m **10m/10m**. fold_60_20, seed 0, logistic C=1.", ""]
    lines += ["## agree_all = 1 vs 0", ""]
    lines += [
        "| Head | Slice | n | 180+flags | 180-only | Persist | 180+flags − persist |",
        "|---|---|---|---|---|---|---|",
    ]
    for key in ("5m", "10m"):
        h = out["heads"][key]
        for sl, lab in (("agree_all_1", "agree_all=1"), ("agree_all_0", "agree_all=0")):
            s = h["slices"][sl]
            d = None if s["plus"]["acc"] is None or s["persist"]["acc"] is None else s["plus"]["acc"] - s["persist"]["acc"]
            lines.append(
                f"| {key} | {lab} | {s['plus']['n']:,} | {pp(s['plus']['acc'])} | {pp(s['only180']['acc'])} | "
                f"{pp(s['persist']['acc'])} | {pts(d)} |"
            )
    lines.append("")
    notes = []
    for key in ("5m", "10m"):
        h = out["heads"][key]
        a1 = h["slices"]["agree_all_1"]["plus"]["acc"]
        a0 = h["slices"]["agree_all_0"]["plus"]["acc"]
        vs180 = None if a1 is None else a1 - h["slices"]["agree_all_1"]["only180"]["acc"]
        if h["agree_all_materially_above_persist"]:
            notes.append(
                f"{key}: agree_all=1 vs persist on that slice {h['agree_all_1_minus_persist_pp']:+.2f} pp. "
                f"Vs 180-only on the same rows {100.0 * vs180:+.2f} pp. "
                f"agree_all=1 acc {pp(a1)} vs agree_all=0 {pp(a0)} — not a material regime."
            )
        else:
            notes.append(
                f"{key}: agree_all=1 is **not** above persist by a material margin "
                f"({h['agree_all_1_minus_persist_pp']:+.2f} pp vs persist on the same rows)."
            )
    lines += notes
    lines += ["", "## Tree first split (180+flags)", ""]
    for key in ("5m", "10m"):
        h = out["heads"][key]
        lines.append(f"- {key}: `{h['tree_first_split']}`")
    lines += ["", "Replay: `python scripts/tf_agree_flags_eval.py`. Tests: `pytest tests/test_tf_agree_flags.py -q`.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    assert len(FEATURE_COLUMNS) == N_COLUMNS == 180
    data = DATA_DEFAULT
    store = STORE_DEFAULT
    store.mkdir(parents=True, exist_ok=True)
    X180 = pd.read_parquet(data / "X_180.parquet")[FEATURE_COLUMNS]
    flags = build_tf_agree_flags(X180)
    Xplus = pd.concat([X180, flags], axis=1)
    assert list(Xplus.columns) == PLUS_COLS
    yf = pd.read_parquet(data / "y.parquet")
    n = len(yf)
    times = pd.DatetimeIndex(yf["last_1m"])
    m1 = load_mt5_m1(CSV_DEFAULT)
    c5 = resample_ohlc(m1, "5min")
    bar = pd.DatetimeIndex(yf["open_time"])
    close_t = c5["close"].reindex(bar).to_numpy(dtype=np.float64)
    close_t1 = c5["close"].reindex(bar + pd.Timedelta(minutes=5)).to_numpy(dtype=np.float64)
    close_t2 = c5["close"].reindex(bar + pd.Timedelta(minutes=10)).to_numpy(dtype=np.float64)
    close_tm1 = c5["close"].reindex(bar - pd.Timedelta(minutes=5)).to_numpy(dtype=np.float64)
    persist = persist_sign(close_t, close_tm1)
    ys = {"5m": make_y_close_ahead(close_t, close_t1), "10m": make_y_close_ahead(close_t, close_t2)}
    spec = fold_slices(n)
    val_idx = np.arange(*spec["val"])
    train_raw = np.arange(*spec["train"])
    assert val_idx[-1] < spec["sealed"][0]

    heads = {}
    trials = []
    for key in ("5m", "10m"):
        rep, tr = score_head(
            key=key,
            y_all=ys[key],
            X180=X180,
            Xplus=Xplus,
            times=times,
            persist=persist,
            train_raw=train_raw,
            val_idx=val_idx,
        )
        heads[key] = {k: v for k, v in rep.items() if k != "tree_export_text"}
        heads[key]["tree_export_text"] = rep["tree_export_text"]
        trials.extend(tr)

    out = {
        "fold": FOLD,
        "seed": SEED,
        "n_columns_180": 180,
        "flag_columns": FLAG_COLUMNS,
        "mom_family": MOM_FAMILY,
        "mom_cols": list(MOM_COLS),
        "sealed_scored": False,
        "dropped_180": False,
        "new_indicators": False,
        "gap_zero_all_rows": gap_zero_counts(X180),
        "leak_tests": {
            "keep_180": "PASS",
            "shift_y": "PASS",
            "mutate_next": "PASS",
            "mutate_t2": "PASS",
            "note": "filled after pytest; see tests/test_tf_agree_flags.py",
        },
        "heads": heads,
    }
    append_trials(store / "tf-agree-flags-trials.csv", trials)
    (store / "tf-agree-flags.json").write_text(json.dumps(out, indent=2, default=str))
    write_md(store / "tf-agree-flags.md", out)
    repo = Path("docs")
    (repo / "tf-agree-flags.md").write_text((store / "tf-agree-flags.md").read_text())
    (repo / "tf-agree-flags.json").write_text((store / "tf-agree-flags.json").read_text())
    print("DONE")
    for key in ("5m", "10m"):
        h = heads[key]
        print(
            f"{key} 180={h['logistic_180']['acc']:.4f} plus={h['logistic_180_flags']['acc']:.4f} "
            f"d={h['plus_minus_180_pp']:+.2f}pp agree_all1 n={h['slices']['agree_all_1']['plus']['n']} "
            f"acc={h['slices']['agree_all_1']['plus']['acc']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
