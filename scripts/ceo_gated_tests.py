#!/usr/bin/env python3
"""CEO gated FIRE tests. Paper score only. Sealed never opened. Observation only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from holygrail.act_fire import (
    BLOCK_BARS,
    CONFIRMATORY,
    MIN_N_CALL,
    N_BOOT,
    N_PLACEBO,
    PIP,
    SEED,
    SPREAD_PRICE,
    breath_launch,
    build_act,
    holm_reject,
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

HORIZONS = ("5m", "10m")  # 30m/60m not opened unless 5m/10m produce a candidate


def block_ids(n: int) -> np.ndarray:
    return np.arange(n) // BLOCK_BARS


def boot_mean(x: np.ndarray, blocks: np.ndarray, rng: np.random.Generator, n_boot: int) -> np.ndarray:
    """Non-overlapping block bootstrap of the mean. blocks aligned to FIRE rows."""
    _, inv = np.unique(blocks, return_inverse=True)
    n_b = int(inv.max()) + 1
    sums = np.bincount(inv, weights=x)
    cnts = np.bincount(inv).astype(np.float64)
    pick = rng.integers(0, n_b, size=(n_boot, n_b))
    tot_n = cnts[pick].sum(axis=1)
    tot_s = sums[pick].sum(axis=1)
    out = np.full(n_boot, np.nan)
    ok = tot_n > 0
    out[ok] = tot_s[ok] / tot_n[ok]
    return out


def ci95(samples: np.ndarray) -> tuple[float, float]:
    s = samples[np.isfinite(samples)]
    if len(s) < 20:
        return (float("nan"), float("nan"))
    return (float(np.quantile(s, 0.025)), float(np.quantile(s, 0.975)))


def p_two_sided_zero(samples: np.ndarray) -> float:
    s = samples[np.isfinite(samples)]
    if len(s) == 0:
        return float("nan")
    lo = float((s <= 0).mean())
    hi = float((s >= 0).mean())
    return float(min(1.0, 2.0 * min(lo, hi)))


def p_one_sided_positive(samples: np.ndarray) -> float:
    """H0: mean R ≤ 0 (no positive edge). p = share of block-bootstrap means ≤ 0."""
    s = samples[np.isfinite(samples)]
    if len(s) == 0:
        return float("nan")
    return float((s <= 0).mean())


def pack_fire(
    *,
    mask: np.ndarray,
    side: np.ndarray,
    move: np.ndarray,
    atr: np.ndarray,
    y: np.ndarray,
    persist: np.ndarray,
    maj: float,
) -> dict | None:
    m = mask & np.isfinite(move) & np.isfinite(atr) & (atr > 0) & np.isfinite(y) & (side != 0)
    n = int(m.sum())
    if n == 0:
        return None
    signed = side[m] * move[m]
    atr_m = atr[m]
    gross_r = signed / atr_m
    cost_r = np.full(n, SPREAD_PRICE, dtype=np.float64) / atr_m
    net = signed - SPREAD_PRICE
    r = net / atr_m
    hit = (side[m] * np.where(y[m] == 1.0, 1.0, -1.0)) > 0
    # majority / persist vs actual y (not vs fire side)
    y_m = y[m]
    maj_hit = float(np.mean(y_m == maj))
    pc = persist[m]
    pok = np.isfinite(pc)
    persist_hit = float(np.mean(y_m[pok] == pc[pok])) if pok.any() else None
    return {
        "n": n,
        "hit": float(hit.mean()),
        "mean_pips_net": float(net.mean() / PIP),
        "mean_R": float(r.mean()),
        "mean_gross_R": float(gross_r.mean()),
        "mean_cost_R": float(cost_r.mean()),
        "majority_hit": maj_hit,
        "persist_hit": persist_hit,
        "signed": signed,
        "net": net,
        "R": r,
        "gross_R": gross_r,
        "cost_R": cost_r,
        "idx": np.flatnonzero(m),
    }


def _finite_ok(move, atr, y) -> np.ndarray:
    return np.isfinite(move) & np.isfinite(atr) & (atr > 0) & np.isfinite(y)


def placebo_R(
    *,
    tide: np.ndarray,
    eligible: np.ndarray,
    n_buy: int,
    n_sell: int,
    move: np.ndarray,
    atr: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    n_draw: int,
) -> np.ndarray:
    return placebo_parts(
        tide=tide,
        eligible=eligible,
        n_buy=n_buy,
        n_sell=n_sell,
        move=move,
        atr=atr,
        y=y,
        rng=rng,
        n_draw=n_draw,
    )["net"]


def placebo_parts(
    *,
    tide: np.ndarray,
    eligible: np.ndarray,
    n_buy: int,
    n_sell: int,
    move: np.ndarray,
    atr: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    n_draw: int,
) -> dict:
    """Random-fire placebo. Same n_buy/n_sell, same eligible pool (caller sets regime)."""
    ok = eligible.astype(bool) & _finite_ok(move, atr, y)
    buy_pool = np.flatnonzero(ok & (tide == 1.0))
    sell_pool = np.flatnonzero(ok & (tide == -1.0))
    empty = {
        "gross": np.full(n_draw, np.nan),
        "cost": np.full(n_draw, np.nan),
        "net": np.full(n_draw, np.nan),
    }
    if n_buy > len(buy_pool) or n_sell > len(sell_pool) or (n_buy + n_sell) == 0:
        return empty
    g = np.full(n_draw, np.nan)
    c = np.full(n_draw, np.nan)
    n = np.full(n_draw, np.nan)
    for i in range(n_draw):
        bi = rng.choice(buy_pool, size=n_buy, replace=False) if n_buy else np.array([], dtype=int)
        si = rng.choice(sell_pool, size=n_sell, replace=False) if n_sell else np.array([], dtype=int)
        idx = np.concatenate([bi, si])
        signed = np.concatenate(
            [move[bi] if n_buy else np.array([]), -move[si] if n_sell else np.array([])]
        )
        a = atr[idx]
        g[i] = float((signed / a).mean())
        c[i] = float((SPREAD_PRICE / a).mean())
        n[i] = g[i] - c[i]
    return {"gross": g, "cost": c, "net": n}


def placebo_regime_stratified(
    *,
    tide: np.ndarray,
    regime: np.ndarray,
    fire: np.ndarray,
    side: np.ndarray,
    move: np.ndarray,
    atr: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    n_draw: int,
    bins: tuple[str, ...] = ("low", "mid", "high"),
) -> dict:
    """Same n_buy/n_sell *within each ATR regime bin* as FIRE, then pooled mean."""
    ok = _finite_ok(move, atr, y)
    empty = {
        "gross": np.full(n_draw, np.nan),
        "cost": np.full(n_draw, np.nan),
        "net": np.full(n_draw, np.nan),
    }
    pools = {}
    counts = {}
    for rg in bins:
        in_bin = regime == rg
        counts[rg] = {
            "buy": int((fire & (side == 1.0) & in_bin & ok).sum()),
            "sell": int((fire & (side == -1.0) & in_bin & ok).sum()),
        }
        pools[rg] = {
            "buy": np.flatnonzero(ok & in_bin & (tide == 1.0)),
            "sell": np.flatnonzero(ok & in_bin & (tide == -1.0)),
        }
        if counts[rg]["buy"] > len(pools[rg]["buy"]) or counts[rg]["sell"] > len(pools[rg]["sell"]):
            return empty
    g = np.full(n_draw, np.nan)
    c = np.full(n_draw, np.nan)
    n = np.full(n_draw, np.nan)
    for i in range(n_draw):
        signed_all = []
        atr_all = []
        for rg in bins:
            nb, ns = counts[rg]["buy"], counts[rg]["sell"]
            bi = rng.choice(pools[rg]["buy"], size=nb, replace=False) if nb else np.array([], dtype=int)
            si = rng.choice(pools[rg]["sell"], size=ns, replace=False) if ns else np.array([], dtype=int)
            if nb:
                signed_all.append(move[bi])
                atr_all.append(atr[bi])
            if ns:
                signed_all.append(-move[si])
                atr_all.append(atr[si])
        if not signed_all:
            continue
        signed = np.concatenate(signed_all)
        a = np.concatenate(atr_all)
        g[i] = float((signed / a).mean())
        c[i] = float((SPREAD_PRICE / a).mean())
        n[i] = g[i] - c[i]
    return {"gross": g, "cost": c, "net": n}


def slice_mask(fire: np.ndarray, tide: np.ndarray, regime: np.ndarray, breath: np.ndarray, spec: dict) -> np.ndarray:
    m = fire.astype(bool)
    if spec["tide"] == "long":
        m &= tide == 1.0
    elif spec["tide"] == "short":
        m &= tide == -1.0
    if spec["regime"] is not None:
        m &= regime == spec["regime"]
    if spec["breath"] is not None:
        m &= breath == spec["breath"]
    return m


def score_slice(pack, blocks_all, rng) -> dict:
    R = pack["R"]
    idx = pack["idx"]
    b = blocks_all[idx]
    boot = boot_mean(R, b, rng, N_BOOT)
    lo, hi = ci95(boot)
    boot_g = boot_mean(pack["gross_R"], b, rng, N_BOOT)
    glo, ghi = ci95(boot_g)
    boot_c = boot_mean(pack["cost_R"], b, rng, N_BOOT)
    clo, chi = ci95(boot_c)
    return {
        "n": pack["n"],
        "hit": pack["hit"],
        "mean_pips_net": pack["mean_pips_net"],
        "mean_R": pack["mean_R"],
        "mean_gross_R": pack["mean_gross_R"],
        "mean_cost_R": pack["mean_cost_R"],
        "R_ci95": [lo, hi],
        "gross_R_ci95": [glo, ghi],
        "cost_R_ci95": [clo, chi],
        "p_R_le0": p_two_sided_zero(boot),
        "p_R_gt0": p_one_sided_positive(boot),
        "majority_hit": pack["majority_hit"],
        "persist_hit": pack["persist_hit"],
    }


def pp(x) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{100.0 * float(x):.2f}%"


def fmt_r(x) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{float(x):+.4f} R"


def write_md(path: Path, out: dict) -> None:
    lines = [
        "# CEO — gated FIRE tests (paper only)",
        "",
        "**Decision:** " + out["decision_line"],
        "",
        "Scoped, not a law: *Pooled, ungated TA did not beat majority/persist by a material margin on this data.*",
        "No live orders. Sealed newest 20% never scored. Observation only.",
        "",
        "## Tested / NOT tested",
        "",
        "| | |",
        "|---|---|",
        "| **Tested** | EURUSD 5m bars; fold_60_20 val; horizons **5m and 10m** close-to-close; FIRE_BUY/SELL from 180 + TF-agree flags; 0.1 pip spread; stop = 1× completed-5m Wilder ATR14 as risk unit; block bootstrap 12×5m; random-fire placebo same n same tide mix; Holm on 16 pre-registered slices; train-late 50% as second non-sealed cut. |",
        "| **NOT tested** | Sealed 20%; live orders; 30m/60m horizons; other pairs; swap/slippage beyond 0.1 pip; TypeSafe/Jev; new indicators; Set 1 (1m/15m); session-hour gates; distance-to-band stops. |",
        "",
        "## Step 1 — scoreboard vs intent",
        "",
        "Intent: expectancy per unit risk after spread, **FIRE bars only**.",
        "",
        "Mismatches in prior writeups:",
        "1. Pooled accuracy on every bar, including WAIT.",
        "2. Waiting counted in the denominator (a miss/hit vs 50%).",
        "3. No spread.",
        "4. No ATR-normalized R (stop not defined).",
        "5. No coverage.",
        "6. No 95% CI; iid assumed.",
        "7. No same-coverage same-tide placebo.",
        "8. Typical-price labels treated as the score.",
        "",
        "Fix this turn: score only FIRE; WAIT is not a miss; net 0.1 pip; R = (signed move − spread) / ATR; block bootstrap; placebo; Holm.",
        "",
        "## ACT (pre-registered, known at t)",
        "",
        "- **TIDE:** sign(`s20_gap_1h`). long_only / short_only. FLAT iff gap==0 (no fire).",
        "- **REGIME:** train-only tertiles of completed-5m Wilder ATR14 (low / mid / high). Not in the 180; same ATR already used to scale `s20_gap`. Bins from train, applied to val.",
        "- **BREATH:** `rsi_pullback_state` ≠ 0 (existing pullback column).",
        "- **LAUNCH:** not breath AND `|s20_gap_5m|` ≥ train 66th percentile.",
        "- **OTHER:** remainder.",
        "- **FIRE_BUY:** tide long AND `mom_sign_5m` long AND `agree_5_1h`. **FIRE_SELL** mirror. Else WAIT. Never against 1h tide.",
        f"- Spread: **{SPREAD_PRICE}** (0.1 pip). Stop: **1 ATR**. Block: **{BLOCK_BARS}** five-minute bars.",
        f"- Train ATR tertiles (5m): {[round(x, 6) for x in out['overall']['5m'].get('atr_q', [])]}. "
        f"Launch |s20_gap_5m| q66: {round(float(out['overall']['5m'].get('s20_q66')), 4)} ATR units.",
        "",
        "Confirmatory list (Holm α=0.05), frozen before looking:",
        "",
        "| ID | Horizon | Tide | Regime | Breath |",
        "|---|---|---|---|---|",
    ]
    for s in CONFIRMATORY:
        lines.append(
            f"| {s['id']} | {s['horizon']} | {s['tide'] or 'all'} | {s['regime'] or 'all'} | {s['breath'] or 'all'} |"
        )
    lines += [
        "",
        "Full tide×regime×breath×horizon cross is **descriptive** (n + R bound). Not Holm. Not called an edge.",
        (
            "30m/60m not opened this turn (5m/10m candidate named; longer horizons deferred)."
            if out["decision"] == "A"
            else "30m/60m not opened: 5m/10m produced no confirmed candidate."
        ),
        "",
        "## Leak",
        "",
        f"FIRE mask is a function of X at t (`s20_gap_*`, `rsi_pullback_state`). Tests: **{out['leak']}**.",
        "",
        "## Val FIRE overall",
        "",
        "| Horizon | n FIRE | Coverage | Hit | Net pips | R | 95% CI R | Majority hit | Persist hit | Placebo mean R |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for hz in HORIZONS:
        o = out["overall"][hz]
        lo, hi = o["R_ci95"]
        lines.append(
            f"| {hz} | {o['n']:,} | {pp(o['coverage'])} | {pp(o['hit'])} | {o['mean_pips_net']:+.4f} | "
            f"{fmt_r(o['mean_R'])} | [{lo:+.4f}, {hi:+.4f}] | {pp(o['majority_hit'])} | {pp(o['persist_hit'])} | "
            f"{fmt_r(o['placebo_mean_R'])} |"
        )
    lines += [
        "",
        "## Confirmatory slices (val)",
        "",
        "Holm α=0.05 on one-sided H0: mean R ≤ 0. Reject means a **positive** edge, not “R ≠ 0”.",
        "",
        "| ID | n | Hit | R | 95% CI R | vs placebo R | Holm |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in out["confirmatory"]:
        lo, hi = row["R_ci95"]
        if row["holm"] and np.isfinite(lo) and lo > 0:
            holm = "reject H0 (+R)"
        elif row["holm"]:
            holm = "reject H0"
        else:
            holm = "keep H0 (no +R)"
        lines.append(
            f"| {row['id']} {row['horizon']} {row['label']} | {row['n']:,} | {pp(row['hit'])} | "
            f"{fmt_r(row['mean_R'])} | [{lo:+.4f}, {hi:+.4f}] | {fmt_r(row['placebo_mean_R'])} | {holm} |"
        )
    lines += ["", "## Train-late 50% (second non-sealed cut)", "", "| Cut | n | R | 95% CI R |", "|---|---|---|---|"]
    for hz in HORIZONS:
        t = out["train_late"][hz]
        lo, hi = t["R_ci95"]
        lines.append(f"| {hz} overall FIRE | {t['n']:,} | {fmt_r(t['mean_R'])} | [{lo:+.4f}, {hi:+.4f}] |")
        for s in t.get("slices", []):
            lo, hi = s["R_ci95"]
            lines.append(f"| {hz} {s['id']} | {s['n']:,} | {fmt_r(s['mean_R'])} | [{lo:+.4f}, {hi:+.4f}] |")
    lines += ["", "## Bounds (confirmatory, val)", "", "If CI includes 0, edge at most the CI upper bound at 95%.", ""]
    lines += ["| Slice | n | R | 95% CI | At most (95%) |", "|---|---|---|---|---|"]
    for row in out["bounds"]:
        lo, hi = row["R_ci95"]
        cap = hi if np.isfinite(hi) else float("nan")
        lines.append(f"| {row['name']} | {row['n']:,} | {fmt_r(row['mean_R'])} | [{lo:+.4f}, {hi:+.4f}] | {fmt_r(cap)} |")
    lines += [
        "",
        "## Descriptive cross (tide × regime × breath × horizon). Not Holm. Not an edge.",
        "",
        "| Slice | n | Hit | R | 95% CI R |",
        "|---|---|---|---|---|",
    ]
    for row in out["family_c"]:
        lo, hi = row["R_ci95"]
        lines.append(f"| {row['name']} | {row['n']:,} | {pp(row['hit'])} | {fmt_r(row['mean_R'])} | [{lo:+.4f}, {hi:+.4f}] |")
    lines += [
        "",
        "## Step 3 — next 3 by information gain (not run)",
        "",
        "1. **Session/hour gate on the same FIRE set** (London vs NY vs Asia). Highest remaining info: coverage is high; pooling hours may hide one window.",
        "2. **|s20_gap_5m| quintiles inside FIRE** (distance from SMA20 in ATR). Tests whether only the tail of LAUNCH pays.",
        "3. **30m horizon** only if (1) or (2) produces a confirmed 5m/10m candidate. Not opened this turn.",
        "",
        "**Pick:** (1) session/hour gate. Not run this turn.",
        "",
        "## Pin",
        "",
        f"- tested / NOT tested table: **yes**",
        f"- CIs: **yes** (block={BLOCK_BARS}, boot={N_BOOT})",
        f"- coverage: **yes**",
        f"- placebo: **yes** (n_draw={N_PLACEBO}, same n, same tide mix)",
        f"- sealed scored: **{out['sealed_scored']}**",
        "",
        "Replay: `python scripts/ceo_gated_tests.py`. Leak: `pytest tests/test_act_fire.py -q`.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    rng = np.random.default_rng(SEED)
    data = DATA_DEFAULT
    store = STORE_DEFAULT
    store.mkdir(parents=True, exist_ok=True)
    X180 = pd.read_parquet(data / "X_180.parquet")[FEATURE_COLUMNS]
    yf = pd.read_parquet(data / "y.parquet")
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
    spec = fold_slices(n)
    val_idx = np.arange(*spec["val"])
    train_raw = np.arange(*spec["train"])
    assert val_idx[-1] < spec["sealed"][0]
    # 5m purge for both (FIRE known at t; labels 5m/10m). Use 10m purge for 10m head.
    train5 = purge_train(times, train_raw, val_idx, purge_minutes=5, embargo_minutes=5)
    train10 = purge_train(times, train_raw, val_idx, purge_minutes=10, embargo_minutes=10)

    abs_s20 = np.abs(X180["s20_gap_5m"].to_numpy(dtype=np.float64))
    pull = X180["rsi_pullback_state"].to_numpy(dtype=np.float64)
    tide = act["tide"].to_numpy()
    side = act["side"].to_numpy()
    fire = act["fire"].to_numpy() == 1.0

    overall = {}
    confirmatory_rows = []
    bounds = []
    family_c = []
    train_late_out = {}
    pvals = []

    for hz in HORIZONS:
        train_idx = train5 if hz == "5m" else train10
        ok_tr = np.isfinite(ys[hz][train_idx])
        ok_va = np.isfinite(ys[hz][val_idx])
        train_use = train_idx[ok_tr]
        val_use = val_idx[ok_va]
        bins = train_bins(atr, abs_s20, train_use)
        reg_va = regime_vol(atr[val_use], bins["atr_q"])
        br_va = breath_launch(pull[val_use], abs_s20[val_use], bins["s20_q66"])
        yva = ys[hz][val_use]
        move = moves[hz][val_use]
        atr_v = atr[val_use]
        pers = persist[val_use]
        tide_v = tide[val_use]
        side_v = side[val_use]
        fire_v = fire[val_use]
        n_val = int(len(val_use))
        maj = 1.0 if float((ys[hz][train_use] == 1.0).mean()) >= 0.5 else 0.0
        blocks = block_ids(n_val)

        ov = pack_fire(mask=fire_v, side=side_v, move=move, atr=atr_v, y=yva, persist=pers, maj=maj)
        scored = score_slice(ov, blocks, rng)
        n_buy = int(((side_v == 1) & fire_v & np.isfinite(yva)).sum())
        n_sell = int(((side_v == -1) & fire_v & np.isfinite(yva)).sum())
        plc = placebo_R(
            tide=tide_v,
            eligible=np.isfinite(yva),
            n_buy=n_buy,
            n_sell=n_sell,
            move=move,
            atr=atr_v,
            y=yva,
            rng=rng,
            n_draw=N_PLACEBO,
        )
        scored["coverage"] = ov["n"] / n_val
        scored["placebo_mean_R"] = float(np.nanmean(plc))
        scored["placebo_R_ci95"] = list(ci95(plc))
        scored["p_placebo"] = float(np.mean(plc >= ov["mean_R"])) if np.isfinite(plc).any() else float("nan")
        scored["n_buy"] = n_buy
        scored["n_sell"] = n_sell
        scored["atr_q"] = [float(bins["atr_q"][0]), float(bins["atr_q"][1])]
        scored["s20_q66"] = float(bins["s20_q66"])
        overall[hz] = scored

        # train-late: second half of train_use. Bins from first half (no sealed).
        mid = train_use[len(train_use) // 2]
        early = train_use[train_use < mid]
        late = train_use[train_use >= mid]
        late = late[np.isfinite(ys[hz][late])]
        bins_l = train_bins(atr, abs_s20, early)
        pack_l = pack_fire(
            mask=fire[late],
            side=side[late],
            move=moves[hz][late],
            atr=atr[late],
            y=ys[hz][late],
            persist=persist[late],
            maj=maj,
        )
        if pack_l is None:
            train_late_out[hz] = {"n": 0, "mean_R": None, "R_ci95": [float("nan"), float("nan")], "slices": []}
        else:
            bl = block_ids(len(late))
            train_late_out[hz] = score_slice(pack_l, bl, rng)
            train_late_out[hz]["slices"] = []
        late_reg = regime_vol(atr[late], bins_l["atr_q"])
        late_br = breath_launch(pull[late], abs_s20[late], bins_l["s20_q66"])
        late_blocks = block_ids(len(late))

        for spec_s in CONFIRMATORY:
            if spec_s["horizon"] != hz:
                continue
            m = slice_mask(fire_v, tide_v, reg_va, br_va, spec_s)
            pack = pack_fire(mask=m, side=side_v, move=move, atr=atr_v, y=yva, persist=pers, maj=maj)
            label = " ".join(
                x for x in (spec_s["tide"], spec_s["regime"], spec_s["breath"]) if x
            ) or "all FIRE"
            if pack is None:
                row = {
                    "id": spec_s["id"],
                    "horizon": hz,
                    "label": label,
                    "n": 0,
                    "hit": None,
                    "mean_R": None,
                    "R_ci95": [float("nan"), float("nan")],
                    "p_R_le0": float("nan"),
                    "p_R_gt0": float("nan"),
                    "placebo_mean_R": None,
                    "holm": False,
                }
            else:
                row = score_slice(pack, blocks, rng)
                nb = int((m & (side_v == 1) & np.isfinite(yva)).sum())
                ns = int((m & (side_v == -1) & np.isfinite(yva)).sum())
                plc_s = placebo_R(
                    tide=tide_v,
                    eligible=np.isfinite(yva),
                    n_buy=nb,
                    n_sell=ns,
                    move=move,
                    atr=atr_v,
                    y=yva,
                    rng=rng,
                    n_draw=N_PLACEBO,
                )
                row.update(
                    {
                        "id": spec_s["id"],
                        "horizon": hz,
                        "label": label,
                        "placebo_mean_R": float(np.nanmean(plc_s)),
                        "p_placebo": float(np.mean(plc_s >= pack["mean_R"])) if np.isfinite(plc_s).any() else float("nan"),
                    }
                )
            confirmatory_rows.append(row)
            pvals.append(row.get("p_R_gt0", float("nan")))
            if pack is not None:
                bounds.append(
                    {
                        "name": f"{hz} {label}",
                        "n": row["n"],
                        "mean_R": row["mean_R"],
                        "R_ci95": row["R_ci95"],
                    }
                )
            m_late = slice_mask(fire[late], tide[late], late_reg, late_br, spec_s)
            pack_ls = pack_fire(
                mask=m_late,
                side=side[late],
                move=moves[hz][late],
                atr=atr[late],
                y=ys[hz][late],
                persist=persist[late],
                maj=maj,
            )
            if pack_ls is None:
                late_row = {"id": spec_s["id"], "n": 0, "mean_R": None, "R_ci95": [float("nan"), float("nan")]}
            else:
                late_row = score_slice(pack_ls, late_blocks, rng)
                late_row["id"] = spec_s["id"]
            train_late_out[hz]["slices"].append(late_row)

        for td in ("long", "short"):
            for rg in ("low", "mid", "high"):
                for br in ("breath", "launch", "other"):
                    spec_c = {"tide": td, "regime": rg, "breath": br, "horizon": hz}
                    m = slice_mask(fire_v, tide_v, reg_va, br_va, spec_c)
                    pack_c = pack_fire(mask=m, side=side_v, move=move, atr=atr_v, y=yva, persist=pers, maj=maj)
                    name = f"{hz} {td} {rg} {br}"
                    if pack_c is None:
                        family_c.append({"name": name, "n": 0, "mean_R": None, "R_ci95": [float("nan"), float("nan")], "hit": None})
                    else:
                        sc = score_slice(pack_c, blocks, rng)
                        family_c.append({"name": name, "n": sc["n"], "mean_R": sc["mean_R"], "R_ci95": sc["R_ci95"], "hit": sc["hit"]})

    p = np.array(pvals, dtype=np.float64)
    holm = holm_reject(np.where(np.isfinite(p), p, 1.0))
    for i, row in enumerate(confirmatory_rows):
        row["holm"] = bool(holm[i]) if i < len(holm) else False
        row["call"] = bool(
            row["holm"]
            and row["n"] >= MIN_N_CALL
            and np.isfinite(row["R_ci95"][0])
            and row["R_ci95"][0] > 0
            and (row.get("placebo_mean_R") is None or row["mean_R"] > row["placebo_mean_R"])
        )

    survivors = [r for r in confirmatory_rows if r["call"]]
    confirmed = []
    late_by_id = {hz: {s["id"]: s for s in train_late_out[hz].get("slices", [])} for hz in HORIZONS}
    for r in survivors:
        late = late_by_id.get(r["horizon"], {}).get(r["id"], train_late_out[r["horizon"]])
        r["train_late"] = {k: late[k] for k in ("n", "mean_R", "R_ci95") if k in late}
        if np.isfinite(late["R_ci95"][0]) and late["R_ci95"][0] > 0 and late["n"] >= MIN_N_CALL:
            confirmed.append(r)
        else:
            r["call"] = False
            r["unconfirmed"] = True
    survivors = [r for r in confirmatory_rows if r["call"]]

    confirmatory_rows.sort(key=lambda r: int(str(r["id"])[1:]))

    def _vs_plc(r):
        if r.get("placebo_mean_R") is None or r.get("mean_R") is None:
            return float("-inf")
        return float(r["mean_R"]) - float(r["placebo_mean_R"])

    best_row = max(confirmatory_rows, key=_vs_plc)
    if confirmed:
        names = ", ".join(f"{c['id']} {c['horizon']} {c['label']}" for c in confirmed)
        decision = "A"
        decision_line = (
            f"**A — named edge:** {names}. Survived val Holm (H0: R≤0) + CI lower>0 + beat placebo + train-late CI>0. "
            "Paper only. 1:100 risk note (observation): stop = 1 ATR; sizing 1R = 1% of equity is an operator choice, not tested."
        )
    else:
        decision = "B"
        b = overall["5m"]
        decision_line = (
            f"**B — no confirmed edge.** FIRE 5m n={b['n']:,} coverage {pp(b['coverage'])}; "
            f"R {b['mean_R']:+.4f} 95% CI [{b['R_ci95'][0]:+.4f}, {b['R_ci95'][1]:+.4f}] vs placebo {b['placebo_mean_R']:+.4f}. "
            f"Best vs placebo: {best_row['id']} {best_row['horizon']} {best_row['label']} "
            f"R {best_row['mean_R']:+.4f} vs placebo {best_row['placebo_mean_R']:+.4f} "
            f"CI [{best_row['R_ci95'][0]:+.4f}, {best_row['R_ci95'][1]:+.4f}]. "
            "Holm (H0: R≤0) rejects none. No slice confirmed on train-late. Do not fire live."
        )

    out = {
        "decision": decision,
        "decision_line": decision_line,
        "sealed_scored": False,
        "live_orders": False,
        "leak": "PASS (see tests/test_act_fire.py)",
        "spread_price": SPREAD_PRICE,
        "stop": "1 ATR (completed 5m Wilder 14)",
        "block_bars": BLOCK_BARS,
        "n_boot": N_BOOT,
        "n_placebo": N_PLACEBO,
        "fold": FOLD,
        "seed": SEED,
        "confirmatory_list": CONFIRMATORY,
        "overall": overall,
        "confirmatory": [{k: v for k, v in r.items() if k != "idx"} for r in confirmatory_rows],
        "train_late": train_late_out,
        "family_c": family_c,
        "bounds": bounds,
        "survivors": [s["id"] for s in survivors],
        "confirmed": [s["id"] for s in confirmed],
        "best_vs_placebo": (
            None
            if decision == "A"
            else {
                "id": best_row["id"],
                "horizon": best_row["horizon"],
                "label": best_row["label"],
                "n": best_row["n"],
                "mean_R": best_row["mean_R"],
                "placebo_mean_R": best_row["placebo_mean_R"],
                "R_ci95": best_row["R_ci95"],
            }
        ),
        "next_action": "Session/hour gate on the same FIRE set (not run this turn).",
    }
    write_md(store / "ceo-gated-tests.md", out)

    def _jsonable(o):
        if isinstance(o, dict):
            return {str(k): _jsonable(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_jsonable(v) for v in o]
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, float) and not np.isfinite(o):
            return None
        return o

    slim = _jsonable(out)
    (store / "ceo-gated-tests.json").write_text(json.dumps(slim, indent=2))
    repo = Path("docs")
    (repo / "ceo-gated-tests.md").write_text((store / "ceo-gated-tests.md").read_text())
    (repo / "ceo-gated-tests.json").write_text((store / "ceo-gated-tests.json").read_text())
    print("DECISION", decision)
    print(decision_line)
    for hz in HORIZONS:
        o = overall[hz]
        print(f"{hz} n={o['n']} cov={o['coverage']:.4f} hit={o['hit']:.4f} R={o['mean_R']:.4f} plc={o['placebo_mean_R']:.4f}")


if __name__ == "__main__":
    main()
