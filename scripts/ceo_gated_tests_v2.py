#!/usr/bin/env python3
"""Mark critique scoring fix. Gross vs cost R, regime-matched placebo, FIRE+30m, tight v2.

Paper only. Sealed never opened. No Holm claim. No new edge claim.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd

from holygrail.act_fire import (
    N_PLACEBO,
    SEED,
    SPREAD_PRICE,
    breath_launch,
    build_act,
    regime_vol,
    train_bins,
)
from holygrail.columns import FEATURE_COLUMNS
from holygrail.config import ATR_PERIOD
from holygrail.harness_next_close import (
    CSV_DEFAULT,
    DATA_DEFAULT,
    FOLD,
    STORE_DEFAULT,
    fold_slices,
    make_y_close_ahead,
    persist_sign,
    purge_train,
)
from holygrail.indicators import atr_wilder
from holygrail.io import load_mt5_m1
from holygrail.timing import resample_ohlc
from ceo_gated_tests import (
    HORIZONS,
    block_ids,
    ci95,
    pack_fire,
    placebo_parts,
    placebo_regime_stratified,
    pp,
    score_slice,
    slice_mask,
)

# Step A slices: overall + named regime rows. No Holm on this list.
A_SLICES = [
    {"id": "P1", "horizon": "5m", "tide": None, "regime": None, "breath": None},
    {"id": "P2", "horizon": "10m", "tide": None, "regime": None, "breath": None},
    {"id": "P5", "horizon": "5m", "tide": None, "regime": "low", "breath": None},
    {"id": "P6", "horizon": "5m", "tide": None, "regime": "mid", "breath": None},
    {"id": "P7", "horizon": "5m", "tide": None, "regime": "high", "breath": None},
    {"id": "P12", "horizon": "10m", "tide": None, "regime": "low", "breath": None},
    {"id": "P13", "horizon": "10m", "tide": None, "regime": "mid", "breath": None},
    {"id": "P14", "horizon": "10m", "tide": None, "regime": "high", "breath": None},
]

ATR_Q_GRID = [round(x, 2) for x in np.arange(0.50, 0.86, 0.05)]
TARGET_LO, TARGET_HI, TARGET_MID = 0.05, 0.10, 0.075


def fmt_r(x) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{float(x):+.4f} R"


def plc_summary(parts: dict) -> dict:
    return {
        "gross": float(np.nanmean(parts["gross"])),
        "cost": float(np.nanmean(parts["cost"])),
        "net": float(np.nanmean(parts["net"])),
        "net_ci95": list(ci95(parts["net"])),
        "gross_ci95": list(ci95(parts["gross"])),
    }


def attach_placebo(row: dict, pack, parts: dict) -> dict:
    s = plc_summary(parts)
    row["placebo_gross_R"] = s["gross"]
    row["placebo_cost_R"] = s["cost"]
    row["placebo_net_R"] = s["net"]
    row["placebo_net_R_ci95"] = s["net_ci95"]
    row["placebo_gross_R_ci95"] = s["gross_ci95"]
    if pack is not None:
        row["gross_minus_placebo"] = pack["mean_gross_R"] - s["gross"]
        row["net_minus_placebo"] = pack["mean_R"] - s["net"]
    return row


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def write_md(path: Path, out: dict) -> None:
    lines = [
        "# CEO gated tests v2 — scoring fix (paper only)",
        "",
        "**No new edge claimed. No Holm. Decision B from v1 still stands.**",
        "Sealed newest 20% never scored. No live orders. Observation only.",
        "",
        "Mark critique: net R mixed a shrinking spread/ATR cost into the regime table, and the placebo was not regime-matched.",
        "",
        "## Tested / NOT tested",
        "",
        "| | |",
        "|---|---|",
        "| **Tested** | EURUSD 5m; fold_60_20 val; horizons **5m and 10m** close-to-close (not 30m/60m *horizon*); FIRE v1 and FIRE+30m (`agree_5_30` AND `agree_5_1h`); gross R = signed move / ATR; cost R = 0.1 pip / ATR; net R = gross − cost; block bootstrap 12×5m; random-fire placebo **within ATR tertile** (same n, same tide mix in-bin); tight FIRE v2 (high ATR + launch|breath + 30m and 1h agree), ATR cutoff tuned on **train only** to ~5–10% train coverage. |",
        "| **NOT tested** | Sealed 20%; live orders; 30m/60m *horizons*; session/hour gates; launch-fade topology; Holm / second-fold confirmation of v2; other pairs; swap/slippage beyond 0.1 pip; TypeSafe/Jev; new indicators. |",
        "",
        "## Scoring identities",
        "",
        f"- Gross R = (side × Δclose) / ATR14. Cost R = `{SPREAD_PRICE}` / ATR14. Net R = gross − cost.",
        "- Stop still 1 ATR. Waiting is not a miss. Score FIRE bars only.",
        "- Placebo (regime slices): sample n_buy / n_sell **inside that ATR bin**, same tide mix.",
        "- Placebo (overall): stratified — same n_buy/n_sell **per ATR bin** as FIRE, then pooled.",
        "",
        "## FIRE+30m (coverage, not a new edge)",
        "",
        "`FIRE_BUY` v1: tide long AND `mom_sign_5m` long AND `agree_5_1h`.",
        "`FIRE_BUY` +30m: v1 AND `agree_5_30` (`mom_sign_30m` == `mom_sign_5m`, both nonzero).",
        "Never against 1h tide. `agree_5_30` ∧ `agree_5_1h` with matching 5m sign ⇒ `agree_all`.",
        "",
        "| Horizon | FIRE v1 n | v1 coverage | FIRE+30m n | +30m coverage | Δ coverage |",
        "|---|---|---|---|---|---|",
    ]
    for hz in HORIZONS:
        c = out["coverage"][hz]
        lines.append(
            f"| {hz} | {c['v1_n']:,} | {pp(c['v1_cov'])} | {c['v30_n']:,} | {pp(c['v30_cov'])} | "
            f"{100.0 * (c['v30_cov'] - c['v1_cov']):+.2f} pp |"
        )
    lines += [
        "",
        "## Step A — gross R vs cost R (FIRE v1)",
        "",
        "No Holm. Descriptive scoring fix only.",
        "",
        "| ID | n | Hit | Gross R | Gross 95% CI | Cost R | Net R | Net 95% CI | Regime-matched placebo net | Placebo gross |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in out["step_a"]:
        glo, ghi = row["gross_R_ci95"]
        nlo, nhi = row["R_ci95"]
        lines.append(
            f"| {row['id']} {row['horizon']} {row['label']} | {row['n']:,} | {pp(row['hit'])} | "
            f"{fmt_r(row['mean_gross_R'])} | [{glo:+.4f}, {ghi:+.4f}] | {fmt_r(row['mean_cost_R'])} | "
            f"{fmt_r(row['mean_R'])} | [{nlo:+.4f}, {nhi:+.4f}] | {fmt_r(row['placebo_net_R'])} | "
            f"{fmt_r(row['placebo_gross_R'])} |"
        )
    lines += [
        "",
        "### High ATR gross — is it flat before cost?",
        "",
        out["high_atr_gross_line"],
        "",
        "## Step A — FIRE+30m same slices (gross / cost / net, regime-matched placebo)",
        "",
        "| ID | n | Coverage | Gross R | Cost R | Net R | Net 95% CI | Regime-matched placebo net |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in out["step_a_30"]:
        nlo, nhi = row["R_ci95"]
        lines.append(
            f"| {row['id']} {row['horizon']} {row['label']} | {row['n']:,} | {pp(row['coverage'])} | "
            f"{fmt_r(row['mean_gross_R'])} | {fmt_r(row['mean_cost_R'])} | {fmt_r(row['mean_R'])} | "
            f"[{nlo:+.4f}, {nhi:+.4f}] | {fmt_r(row['placebo_net_R'])} |"
        )
    t = out["tight"]
    lines += [
        "",
        "## Step B — tight FIRE v2 (no Holm, not an edge)",
        "",
        "Definition (known at t): **high ATR** (train-tuned cutoff) AND (**launch OR breath**) AND `agree_5_30` AND `agree_5_1h` AND 5m sign with 1h tide. Else WAIT.",
        f"- Train ATR high cutoff: quantile **{t['atr_q_level']}** → ATR > **{t['atr_cut']:.6f}** (tertile was q=0.667).",
        f"- Launch |s20_gap_5m| q66 (unchanged, train): **{t['s20_q66']:.4f}**. Breath = `rsi_pullback_state` ≠ 0.",
        f"- Train coverage of this mask: **{pp(t['train_coverage'])}** (target 5–10%). Applied to val; not retuned.",
        "",
        "| Horizon | n | Coverage | Gross R | Gross 95% CI | Cost R | Net R | Net 95% CI | High-ATR regime-matched placebo net | Placebo gross |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for hz in HORIZONS:
        r = t[hz]
        glo, ghi = r["gross_R_ci95"]
        nlo, nhi = r["R_ci95"]
        lines.append(
            f"| {hz} | {r['n']:,} | {pp(r['coverage'])} | {fmt_r(r['mean_gross_R'])} | "
            f"[{glo:+.4f}, {ghi:+.4f}] | {fmt_r(r['mean_cost_R'])} | {fmt_r(r['mean_R'])} | "
            f"[{nlo:+.4f}, {nhi:+.4f}] | {fmt_r(r['placebo_net_R'])} | {fmt_r(r['placebo_gross_R'])} |"
        )
    lines += [
        "",
        "## Pin",
        "",
        "- tested / NOT tested: **yes**",
        "- CIs: **yes**",
        "- coverage: **yes**",
        "- regime-matched placebo: **yes**",
        "- Holm this turn: **no (explicit)**",
        "- sealed scored: **False**",
        "- new edge claimed: **no**",
        "",
        "Replay: `python scripts/ceo_gated_tests_v2.py`. Leak: `pytest tests/test_act_fire.py -q`.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def tune_atr_q(atr_tr: np.ndarray, fire30_tr: np.ndarray, breath_tr: np.ndarray) -> tuple[float, float, float]:
    """Pick ATR quantile on TRAIN so tight mask coverage is in [5%, 10%] if possible."""
    a = atr_tr[np.isfinite(atr_tr) & (atr_tr > 0)]
    best_q, best_cut, best_cov, best_dist = 2 / 3, float("nan"), float("nan"), 1e9
    in_band = []
    n_train = len(atr_tr)
    for q in ATR_Q_GRID:
        cut = float(np.quantile(a, q))
        m = fire30_tr & (atr_tr > cut) & np.isin(breath_tr, ["launch", "breath"])
        cov = float(m.mean()) if n_train else 0.0
        dist = 0.0 if TARGET_LO <= cov <= TARGET_HI else min(abs(cov - TARGET_LO), abs(cov - TARGET_HI))
        if TARGET_LO <= cov <= TARGET_HI:
            in_band.append((abs(cov - TARGET_MID), q, cut, cov))
        if dist < best_dist or (dist == best_dist and abs(cov - TARGET_MID) < abs(best_cov - TARGET_MID if np.isfinite(best_cov) else 1e9)):
            best_q, best_cut, best_cov, best_dist = q, cut, cov, dist
    if in_band:
        in_band.sort()
        _, q, cut, cov = in_band[0]
        return q, cut, cov
    return best_q, best_cut, best_cov


def score_named(
    *,
    spec,
    fire,
    tide,
    regime,
    breath,
    side,
    move,
    atr,
    y,
    persist,
    maj,
    blocks,
    n_val,
    rng,
) -> dict:
    m = slice_mask(fire, tide, regime, breath, spec)
    pack = pack_fire(mask=m, side=side, move=move, atr=atr, y=y, persist=persist, maj=maj)
    label = " ".join(x for x in (spec.get("tide"), spec.get("regime"), spec.get("breath")) if x) or "all FIRE"
    if pack is None:
        return {
            "id": spec["id"],
            "horizon": spec["horizon"],
            "label": label,
            "n": 0,
            "coverage": 0.0,
            "hit": None,
            "mean_R": None,
            "mean_gross_R": None,
            "mean_cost_R": None,
            "R_ci95": [float("nan"), float("nan")],
            "gross_R_ci95": [float("nan"), float("nan")],
            "placebo_net_R": None,
            "placebo_gross_R": None,
        }
    row = score_slice(pack, blocks, rng)
    row.update(
        {
            "id": spec["id"],
            "horizon": spec["horizon"],
            "label": label,
            "coverage": pack["n"] / n_val,
        }
    )
    rg = spec.get("regime")
    nb = int((m & (side == 1) & np.isfinite(y)).sum())
    ns = int((m & (side == -1) & np.isfinite(y)).sum())
    if rg is None:
        parts = placebo_regime_stratified(
            tide=tide,
            regime=regime,
            fire=m,
            side=side,
            move=move,
            atr=atr,
            y=y,
            rng=rng,
            n_draw=N_PLACEBO,
        )
    else:
        parts = placebo_parts(
            tide=tide,
            eligible=(regime == rg),
            n_buy=nb,
            n_sell=ns,
            move=move,
            atr=atr,
            y=y,
            rng=rng,
            n_draw=N_PLACEBO,
        )
    return attach_placebo(row, pack, parts)


def main() -> None:
    rng = np.random.default_rng(SEED)
    store = STORE_DEFAULT
    store.mkdir(parents=True, exist_ok=True)
    X180 = pd.read_parquet(DATA_DEFAULT / "X_180.parquet")[FEATURE_COLUMNS]
    yf = pd.read_parquet(DATA_DEFAULT / "y.parquet")
    n = len(yf)
    times = pd.DatetimeIndex(yf["last_1m"])
    act = build_act(X180)
    m1 = load_mt5_m1(CSV_DEFAULT)
    c5 = resample_ohlc(m1, "5min")
    atr_s = pd.Series(
        atr_wilder(c5["high"].to_numpy(), c5["low"].to_numpy(), c5["close"].to_numpy(), ATR_PERIOD),
        index=c5.index,
    )
    bar = pd.DatetimeIndex(yf["open_time"])
    atr = atr_s.reindex(bar).to_numpy(dtype=np.float64)
    close_t = c5["close"].reindex(bar).to_numpy(dtype=np.float64)
    close_t1 = c5["close"].reindex(bar + pd.Timedelta(minutes=5)).to_numpy(dtype=np.float64)
    close_t2 = c5["close"].reindex(bar + pd.Timedelta(minutes=10)).to_numpy(dtype=np.float64)
    close_tm1 = c5["close"].reindex(bar - pd.Timedelta(minutes=5)).to_numpy(dtype=np.float64)
    persist = persist_sign(close_t, close_tm1)
    moves = {"5m": close_t1 - close_t, "10m": close_t2 - close_t}
    ys = {"5m": make_y_close_ahead(close_t, close_t1), "10m": make_y_close_ahead(close_t, close_t2)}
    spec_fold = fold_slices(n)
    val_idx = np.arange(*spec_fold["val"])
    train_raw = np.arange(*spec_fold["train"])
    assert val_idx[-1] < spec_fold["sealed"][0]
    train5 = purge_train(times, train_raw, val_idx, purge_minutes=5, embargo_minutes=5)
    train10 = purge_train(times, train_raw, val_idx, purge_minutes=10, embargo_minutes=10)

    abs_s20 = np.abs(X180["s20_gap_5m"].to_numpy(dtype=np.float64))
    pull = X180["rsi_pullback_state"].to_numpy(dtype=np.float64)
    tide = act["tide"].to_numpy()
    side = act["side"].to_numpy()
    fire = act["fire"].to_numpy() == 1.0
    fire30 = act["fire_30"].to_numpy() == 1.0

    coverage = {}
    ctx = {}
    for hz in HORIZONS:
        train_idx = train5 if hz == "5m" else train10
        train_use = train_idx[np.isfinite(ys[hz][train_idx])]
        val_use = val_idx[np.isfinite(ys[hz][val_idx])]
        bins = train_bins(atr, abs_s20, train_use)
        n_val = int(len(val_use))
        ctx[hz] = {
            "train_use": train_use,
            "val_use": val_use,
            "bins": bins,
            "n_val": n_val,
            "maj": 1.0 if float((ys[hz][train_use] == 1.0).mean()) >= 0.5 else 0.0,
            "reg_va": regime_vol(atr[val_use], bins["atr_q"]),
            "br_va": breath_launch(pull[val_use], abs_s20[val_use], bins["s20_q66"]),
            "br_tr": breath_launch(pull[train_use], abs_s20[train_use], bins["s20_q66"]),
        }
        coverage[hz] = {
            "v1_n": int(fire[val_use].sum()),
            "v1_cov": float(fire[val_use].mean()),
            "v30_n": int(fire30[val_use].sum()),
            "v30_cov": float(fire30[val_use].mean()),
        }

    step_a = []
    step_a_30 = []
    for spec in A_SLICES:
        hz = spec["horizon"]
        c = ctx[hz]
        vu = c["val_use"]
        common = dict(
            tide=tide[vu],
            regime=c["reg_va"],
            breath=c["br_va"],
            side=side[vu],
            move=moves[hz][vu],
            atr=atr[vu],
            y=ys[hz][vu],
            persist=persist[vu],
            maj=c["maj"],
            blocks=block_ids(c["n_val"]),
            n_val=c["n_val"],
            rng=rng,
        )
        step_a.append(score_named(spec=spec, fire=fire[vu], **common))
        row30 = score_named(spec=spec, fire=fire30[vu], **common)
        row30["id"] = spec["id"] + "+30m"
        step_a_30.append(row30)

    p7 = next(r for r in step_a if r["id"] == "P7")
    p5 = next(r for r in step_a if r["id"] == "P5")
    p6 = next(r for r in step_a if r["id"] == "P6")
    glo, ghi = p7["gross_R_ci95"]
    high_flat = bool(glo <= 0 <= ghi)
    high_atr_gross_line = (
        f"P7 5m high ATR (FIRE v1): gross R {fmt_r(p7['mean_gross_R'])} 95% CI [{glo:+.4f}, {ghi:+.4f}] "
        f"vs low P5 gross {fmt_r(p5['mean_gross_R'])} / mid P6 {fmt_r(p6['mean_gross_R'])}. "
        f"Cost R high {fmt_r(p7['mean_cost_R'])} vs low {fmt_r(p5['mean_cost_R'])} "
        f"(low-ATR pays more spread per R). Gross in high ATR "
        + ("**includes 0** (flat before cost)." if high_flat else "does not include 0.")
        + f" Regime-matched placebo gross {fmt_r(p7['placebo_gross_R'])}. **Not an edge.**"
    )

    # Tight v2: tune ATR cutoff on 5m train (same cut applied to 10m).
    c5c = ctx["5m"]
    tu = c5c["train_use"]
    q_lvl, atr_cut, train_cov = tune_atr_q(atr[tu], fire30[tu], c5c["br_tr"])

    tight = {
        "atr_q_level": q_lvl,
        "atr_cut": atr_cut,
        "s20_q66": float(c5c["bins"]["s20_q66"]),
        "train_coverage": train_cov,
    }
    for hz in HORIZONS:
        c = ctx[hz]
        vu = c["val_use"]
        high = atr[vu] > atr_cut
        lb = np.isin(c["br_va"], ["launch", "breath"])
        mask = fire30[vu] & high & lb
        pack = pack_fire(
            mask=mask,
            side=side[vu],
            move=moves[hz][vu],
            atr=atr[vu],
            y=ys[hz][vu],
            persist=persist[vu],
            maj=c["maj"],
        )
        if pack is None:
            tight[hz] = {"n": 0, "coverage": 0.0, "mean_R": None, "R_ci95": [float("nan"), float("nan")]}
            continue
        row = score_slice(pack, block_ids(c["n_val"]), rng)
        row["coverage"] = pack["n"] / c["n_val"]
        nb = int((mask & (side[vu] == 1) & np.isfinite(ys[hz][vu])).sum())
        ns = int((mask & (side[vu] == -1) & np.isfinite(ys[hz][vu])).sum())
        parts = placebo_parts(
            tide=tide[vu],
            eligible=high,  # high-ATR bin using the tuned cutoff
            n_buy=nb,
            n_sell=ns,
            move=moves[hz][vu],
            atr=atr[vu],
            y=ys[hz][vu],
            rng=rng,
            n_draw=N_PLACEBO,
        )
        tight[hz] = attach_placebo(row, pack, parts)

    out = {
        "decision": "B_stands",
        "new_edge_claimed": False,
        "holm": False,
        "sealed_scored": False,
        "live_orders": False,
        "fold": FOLD,
        "seed": SEED,
        "spread_price": SPREAD_PRICE,
        "coverage": coverage,
        "step_a": step_a,
        "step_a_30": step_a_30,
        "high_atr_gross_line": high_atr_gross_line,
        "high_atr_gross_ci_includes_0": high_flat,
        "tight": tight,
    }
    write_md(store / "ceo-gated-tests-v2.md", out)
    (store / "ceo-gated-tests-v2.json").write_text(json.dumps(jsonable(out), indent=2))
    Path("docs").mkdir(parents=True, exist_ok=True)
    Path("docs/ceo-gated-tests-v2.md").write_text((store / "ceo-gated-tests-v2.md").read_text())
    Path("docs/ceo-gated-tests-v2.json").write_text((store / "ceo-gated-tests-v2.json").read_text())

    # Pointer on v1 report (append once).
    ptr = (
        "\n## v2 scoring fix (Mark critique)\n\n"
        "Gross vs cost R, regime-matched placebo, FIRE+30m, tight FIRE v2: "
        "`docs/ceo-gated-tests-v2.md`. **No new edge. No Holm. Decision B stands.** "
        "Sealed still sealed.\n"
    )
    for p in (Path("docs/ceo-gated-tests.md"), store / "ceo-gated-tests.md"):
        txt = p.read_text()
        if "ceo-gated-tests-v2.md" not in txt:
            p.write_text(txt.rstrip() + "\n" + ptr)

    print("HIGH_FLAT", high_flat)
    print(high_atr_gross_line)
    for hz in HORIZONS:
        r = tight[hz]
        print(
            f"TIGHT {hz} n={r.get('n')} cov={r.get('coverage')} gross={r.get('mean_gross_R')} "
            f"net={r.get('mean_R')} plc_net={r.get('placebo_net_R')}"
        )
        print(f"COV {hz}", coverage[hz])


if __name__ == "__main__":
    main()
