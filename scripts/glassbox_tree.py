#!/usr/bin/env python3
"""Glass-box START: shallow DecisionTree on the two close-to-close heads. No new columns. No sealed."""

from __future__ import annotations

import csv
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

from holygrail.columns import FEATURE_COLUMNS
from holygrail.harness_next_close import (
    CSV_DEFAULT,
    DATA_DEFAULT,
    FOLD,
    GOAL_HEADS,
    N_COLUMNS,
    SEED,
    STORE_DEFAULT,
    acc_01,
    append_trials,
    fold_slices,
    make_y_close_ahead,
    persist_sign,
    purge_train,
)
from holygrail.io import load_mt5_m1
from holygrail.timing import resample_ohlc

MAX_DEPTH = 4
MIN_LEAF = 200
LOGISTIC_REF = {"5m": 0.5092279902615252, "10m": 0.5111722722395857}
DUMP_PER_HEAD = 10


def is_close_vs_mean(name: str) -> bool:
    return (
        name.startswith("sma_")
        or name.startswith("bbs_")
        or name.startswith("ltf_price_sma20")
        or name.startswith("s20_")
        or name.startswith("s4_")
        or name.startswith("lad_")
        or name.startswith("s714_")
        or name.startswith("rbb_")
        or name.startswith("s4rbb")
        or name == "s4hl_label"
    )


def tree_path(clf: DecisionTreeClassifier, x: np.ndarray) -> tuple[int, list[str]]:
    t = clf.tree_
    node = 0
    steps: list[str] = []
    while t.children_left[node] != t.children_right[node]:
        j = int(t.feature[node])
        thr = float(t.threshold[node])
        val = float(x[j])
        name = FEATURE_COLUMNS[j]
        if val <= thr:
            steps.append(f"{name} = {val:.6g}  ≤  {thr:.6g}")
            node = int(t.children_left[node])
        else:
            steps.append(f"{name} = {val:.6g}  >  {thr:.6g}")
            node = int(t.children_right[node])
    return node, steps


def tree_markdown(clf: DecisionTreeClassifier) -> str:
    t = clf.tree_
    names = FEATURE_COLUMNS

    def rec(node: int, indent: int) -> list[str]:
        pad = "  " * indent
        if t.children_left[node] == t.children_right[node]:
            n = int(t.n_node_samples[node])
            values = t.value[node][0]
            up = float(values[1] / values.sum()) if values.sum() else 0.0
            call = "UP" if up >= 0.5 else "DOWN"
            return [f"{pad}→ **{call}** leaf up-rate {up:.3f} (n={n:,})"]
        j = int(t.feature[node])
        thr = float(t.threshold[node])
        lines = [f"{pad}if `{names[j]}` ≤ {thr:.6g}:"]
        lines += rec(int(t.children_left[node]), indent + 1)
        lines.append(f"{pad}else `{names[j]}` > {thr:.6g}:")
        lines += rec(int(t.children_right[node]), indent + 1)
        return lines

    return "\n".join(rec(0, 0))


def first_split(clf: DecisionTreeClassifier) -> dict:
    t = clf.tree_
    j = int(t.feature[0])
    name = FEATURE_COLUMNS[j]
    return {
        "feature": name,
        "threshold": float(t.threshold[0]),
        "close_vs_mean": is_close_vs_mean(name),
    }


def pick_dump(
    *,
    y: np.ndarray,
    pred: np.ndarray,
    p_up: np.ndarray,
    leaf_up: np.ndarray,
    n: int,
    seed: int,
) -> list[int]:
    rng = np.random.default_rng(seed)
    right = pred == y
    purity = np.maximum(leaf_up, 1.0 - leaf_up)
    med = float(np.median(purity))
    high = purity >= med
    buckets = [
        high & right,
        high & ~right,
        ~high & right,
        ~high & ~right,
    ]
    per = max(1, n // 4)
    picks: list[int] = []
    for m in buckets:
        idx = np.flatnonzero(m)
        take = min(per, len(idx))
        if take:
            picks.extend(int(i) for i in rng.choice(idx, size=take, replace=False))
    leftover = n - len(picks)
    if leftover > 0:
        rest = np.setdiff1d(np.arange(len(y)), np.asarray(picks, dtype=int), assume_unique=False)
        if len(rest):
            picks.extend(int(i) for i in rng.choice(rest, size=min(leftover, len(rest)), replace=False))
    return picks[:n]


def score_tree(
    *,
    key: str,
    y_all: np.ndarray,
    X180: pd.DataFrame,
    times: pd.DatetimeIndex,
    persist: np.ndarray,
    train_raw: np.ndarray,
    val_idx: np.ndarray,
    ohlc: dict[str, np.ndarray],
    next_close: np.ndarray,
) -> tuple[dict, list[dict], list[dict]]:
    spec = GOAL_HEADS[key]
    purge = int(spec["purge_minutes"])
    embargo = int(spec["embargo_minutes"])
    train_idx = purge_train(times, train_raw, val_idx, purge_minutes=purge, embargo_minutes=embargo)
    ok_tr = np.isfinite(y_all[train_idx])
    ok_va = np.isfinite(y_all[val_idx])
    train_use = train_idx[ok_tr]
    val_use = val_idx[ok_va]
    ytr = y_all[train_use].astype(np.int32)
    yva = y_all[val_use].astype(np.int32)
    Xtr = np.asarray(X180.iloc[train_use][FEATURE_COLUMNS], dtype=np.float64)
    Xva = np.asarray(X180.iloc[val_use][FEATURE_COLUMNS], dtype=np.float64)
    if not np.isfinite(Xtr).all() or not np.isfinite(Xva).all():
        med = np.nanmedian(Xtr, axis=0)
        med[~np.isfinite(med)] = 0.0
        nan_tr = ~np.isfinite(Xtr)
        nan_va = ~np.isfinite(Xva)
        Xtr[nan_tr] = np.take(med, np.where(nan_tr)[1])
        Xva[nan_va] = np.take(med, np.where(nan_va)[1])
        imputed = True
    else:
        imputed = False

    clf = DecisionTreeClassifier(
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_LEAF,
        random_state=SEED,
    )
    clf.fit(Xtr, ytr)
    proba = clf.predict_proba(Xva)
    classes = list(clf.classes_)
    up_col = classes.index(1) if 1 in classes else 1
    p_up = proba[:, up_col]
    pred = (p_up >= 0.5).astype(np.int32)
    leaves = clf.apply(Xva)
    leaf_up = np.empty(len(yva), dtype=np.float64)
    leaf_n = np.empty(len(yva), dtype=np.int32)
    t = clf.tree_
    for i, leaf in enumerate(leaves):
        vals = t.value[leaf][0]
        s = float(vals.sum())
        leaf_up[i] = float(vals[up_col] / s) if s else 0.5
        leaf_n[i] = int(t.n_node_samples[leaf])

    tree_acc = acc_01(yva.astype(float), pred.astype(float))
    maj = 1.0 if float((ytr == 1).mean()) >= 0.5 else 0.0
    majority = acc_01(yva.astype(float), np.full(len(yva), maj))
    persist_m = acc_01(yva.astype(float), persist[val_use])
    split = first_split(clf)
    text = export_text(clf, feature_names=list(FEATURE_COLUMNS), decimals=6)
    md_if = tree_markdown(clf)

    dump_idx = pick_dump(y=yva, pred=pred, p_up=p_up, leaf_up=leaf_up, n=DUMP_PER_HEAD, seed=SEED + (0 if key == "5m" else 1))
    rows = []
    for k, i in enumerate(dump_idx):
        gi = int(val_use[i])
        node, steps = tree_path(clf, Xva[i])
        call = "up" if pred[i] == 1 else "down"
        actual = "up" if yva[i] == 1 else "down"
        c = float(ohlc["close"][gi])
        tp = float(ohlc["typical"][gi])
        rows.append(
            {
                "head": key,
                "dump_i": k + 1,
                "parquet_i": gi,
                "open_time": str(pd.Timestamp(ohlc["open_time"][gi])),
                "A_p_up": float(p_up[i]),
                "A_leaf_up_rate": float(leaf_up[i]),
                "A_leaf_n": int(leaf_n[i]),
                "A_leaf_id": int(node),
                "B_call": call,
                "B_actual": actual,
                "B_correct": bool(pred[i] == yva[i]),
                "C_path": " AND ".join(steps),
                "C_steps": steps,
                "D_close_minus_typical": c - tp,
                "D_close_gt_typical": bool(c > tp),
                "E_open": float(ohlc["open"][gi]),
                "E_high": float(ohlc["high"][gi]),
                "E_low": float(ohlc["low"][gi]),
                "E_close": c,
                "E_typical": tp,
                "E_next_or_t2_close": float(next_close[gi]),
            }
        )

    report = {
        "head": key,
        "label": spec["label"],
        "purge_minutes": purge,
        "embargo_minutes": embargo,
        "n_train": int(len(train_use)),
        "n_val": int(len(val_use)),
        "ties_val": int((~ok_va).sum()),
        "max_depth": MAX_DEPTH,
        "min_samples_leaf": MIN_LEAF,
        "n_leaves": int(t.n_leaves),
        "imputed_nan": imputed,
        "tree": tree_acc,
        "majority": majority,
        "persist": persist_m,
        "logistic_180_ref": LOGISTIC_REF[key],
        "first_split": split,
        "export_text": text,
        "if_then": md_if,
    }
    today = date.today().isoformat()
    trials = [
        {
            "date": today,
            "label": spec["label"],
            "features": "180",
            "seed": SEED,
            "fold": FOLD,
            "model": "decision_tree_d4",
            "n": tree_acc["n"],
            "accuracy": tree_acc["acc"],
            "ties_dropped": report["ties_val"],
            "purge_minutes": purge,
            "embargo_minutes": embargo,
        }
    ]
    return report, trials, rows


def pp(x) -> str:
    if x is None:
        return "—"
    return f"{100.0 * float(x):.2f}%"


def write_md(path: Path, out: dict) -> None:
    lines = [
        "# Glass-box START — shallow decision tree",
        "",
        "Decision tree only. Same 180 columns. No new features. Sealed unscored. Not an LLM.",
        f"sklearn `DecisionTreeClassifier` max_depth={MAX_DEPTH}, min_samples_leaf={MIN_LEAF}, seed 0, fold_60_20.",
        "Fit on **unscaled** X so thresholds are in native units (readable). Train-only median fill only if a NaN appears.",
        "",
        "## Val acc",
        "",
        "| Head | Tree | Logistic 180 | Majority | Persist | First split |",
        "|---|---|---|---|---|---|",
    ]
    for key in ("5m", "10m"):
        h = out["heads"][key]
        fs = h["first_split"]
        flag = " — still copying close-vs-mean" if fs["close_vs_mean"] else ""
        lines.append(
            f"| {key} `{h['label']}` | **{pp(h['tree']['acc'])}** | {pp(h['logistic_180_ref'])} | "
            f"{pp(h['majority']['acc'])} | {pp(h['persist']['acc'])} | `{fs['feature']}` ≤ {fs['threshold']:.6g}{flag} |"
        )
    lines += ["", "Purge/embargo: 5m head **5m/5m**. 10m head **10m/10m**.", ""]
    for key in ("5m", "10m"):
        h = out["heads"][key]
        fs = h["first_split"]
        lines += [
            f"## {key} `{h['label']}`",
            "",
            f"n_val={h['n_val']:,} leaves={h['n_leaves']} purge={h['purge_minutes']}m embargo={h['embargo_minutes']}m.",
        ]
        if fs["close_vs_mean"]:
            lines.append(f"**First split is `{fs['feature']}` — still copying close-vs-mean.**")
        else:
            lines.append(f"First split: `{fs['feature']}` ≤ {fs['threshold']:.6g}.")
        lines += ["", "### If-then", "", h["if_then"], "", "### export_text", "", "```", h["export_text"].rstrip(), "```", ""]
        lines += ["### Dump (10 val rows, mixed right/wrong × high/low leaf purity)", ""]
        dumps = [r for r in out["dump"] if r["head"] == key]
        for r in dumps:
            mark = "right" if r["B_correct"] else "WRONG"
            lines += [
                f"**{r['dump_i']}.** {r['open_time']} — {mark}",
                f"- A p(up)={r['A_p_up']:.3f} / leaf up-rate={r['A_leaf_up_rate']:.3f} (leaf n={r['A_leaf_n']:,})",
                f"- B call **{r['B_call']}** vs actual **{r['B_actual']}** (next/t+2 close {r['E_next_or_t2_close']:.5f})",
                f"- C " + "; ".join(r["C_steps"]),
                f"- D close−typical = {r['D_close_minus_typical']:+.6f} ({'close>typ' if r['D_close_gt_typical'] else 'close≤typ'})",
                f"- E O={r['E_open']:.5f} H={r['E_high']:.5f} L={r['E_low']:.5f} C={r['E_close']:.5f}",
                "",
            ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    data = DATA_DEFAULT
    store = STORE_DEFAULT
    store.mkdir(parents=True, exist_ok=True)
    X180 = pd.read_parquet(data / "X_180.parquet")[FEATURE_COLUMNS]
    yf = pd.read_parquet(data / "y.parquet")
    n = len(yf)
    assert len(X180) == n
    assert len(FEATURE_COLUMNS) == N_COLUMNS
    times = pd.DatetimeIndex(yf["last_1m"])
    m1 = load_mt5_m1(CSV_DEFAULT)
    c5 = resample_ohlc(m1, "5min")
    c5["typical"] = (c5["high"] + c5["low"] + c5["close"]) / 3.0
    bar = pd.DatetimeIndex(yf["open_time"])
    close_t = c5["close"].reindex(bar).to_numpy(dtype=np.float64)
    close_t1 = c5["close"].reindex(bar + pd.Timedelta(minutes=5)).to_numpy(dtype=np.float64)
    close_t2 = c5["close"].reindex(bar + pd.Timedelta(minutes=10)).to_numpy(dtype=np.float64)
    close_tm1 = c5["close"].reindex(bar - pd.Timedelta(minutes=5)).to_numpy(dtype=np.float64)
    ohlc = {
        "open_time": bar.to_numpy(),
        "open": c5["open"].reindex(bar).to_numpy(dtype=np.float64),
        "high": c5["high"].reindex(bar).to_numpy(dtype=np.float64),
        "low": c5["low"].reindex(bar).to_numpy(dtype=np.float64),
        "close": close_t,
        "typical": c5["typical"].reindex(bar).to_numpy(dtype=np.float64),
    }
    persist = persist_sign(close_t, close_tm1)
    ys = {"5m": make_y_close_ahead(close_t, close_t1), "10m": make_y_close_ahead(close_t, close_t2)}
    nxt = {"5m": close_t1, "10m": close_t2}
    spec = fold_slices(n)
    val_idx = np.arange(*spec["val"])
    train_raw = np.arange(*spec["train"])
    sealed_start = spec["sealed"][0]
    assert val_idx[-1] < sealed_start

    heads = {}
    trials = []
    dump = []
    for key in ("5m", "10m"):
        print(f"fit tree {key}", flush=True)
        rep, tr, rows = score_tree(
            key=key,
            y_all=ys[key],
            X180=X180,
            times=times,
            persist=persist,
            train_raw=train_raw,
            val_idx=val_idx,
            ohlc=ohlc,
            next_close=nxt[key],
        )
        heads[key] = {k: v for k, v in rep.items() if k not in ("export_text", "if_then")}
        heads[key]["export_text"] = rep["export_text"]
        heads[key]["if_then"] = rep["if_then"]
        trials.extend(tr)
        dump.extend(rows)
        print(
            f"  acc={rep['tree']['acc']:.4f} first={rep['first_split']['feature']} "
            f"close_vs_mean={rep['first_split']['close_vs_mean']}",
            flush=True,
        )

    out = {
        "fold": FOLD,
        "seed": SEED,
        "max_depth": MAX_DEPTH,
        "min_samples_leaf": MIN_LEAF,
        "n_columns": N_COLUMNS,
        "sealed_scored": False,
        "new_columns": False,
        "model": "DecisionTreeClassifier",
        "heads": heads,
        "dump": dump,
    }
    append_trials(store / "glassbox-tree-trials.csv", trials)
    (store / "glassbox-tree.json").write_text(json.dumps(out, indent=2, default=str))
    dump_fields = [
        "head",
        "dump_i",
        "open_time",
        "A_p_up",
        "A_leaf_up_rate",
        "A_leaf_n",
        "B_call",
        "B_actual",
        "B_correct",
        "C_path",
        "D_close_minus_typical",
        "D_close_gt_typical",
        "E_open",
        "E_high",
        "E_low",
        "E_close",
        "E_typical",
        "E_next_or_t2_close",
    ]
    with (store / "glassbox-tree-dump.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=dump_fields, extrasaction="ignore")
        w.writeheader()
        for r in dump:
            w.writerow(r)
    write_md(store / "glassbox-tree.md", out)
    repo = Path("docs")
    (repo / "glassbox-tree.md").write_text((store / "glassbox-tree.md").read_text())
    (repo / "glassbox-tree.json").write_text((store / "glassbox-tree.json").read_text())
    (repo / "glassbox-tree-dump.csv").write_text((store / "glassbox-tree-dump.csv").read_text())
    print(f"wrote {store / 'glassbox-tree.md'}", flush=True)
    print("DONE", {k: heads[k]["tree"]["acc"] for k in ("5m", "10m")}, flush=True)


if __name__ == "__main__":
    main()
