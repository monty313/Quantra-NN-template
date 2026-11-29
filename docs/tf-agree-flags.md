# TF-agree flags — encoding, not new indicators

Keep all **180**. Add 8 flags. Observation only. Sealed unscored. PR #1 untouched.
Momentum family: **`s20_gap`** = Close−SMA20 / ATR14 already in X (`s20_gap_5m`, `s20_gap_30m`, `s20_gap_1h`).
HTF is the developing 30m/1h bar from completed 1m (Stage 1). Flags at t use only X at t.

## Flag names

| Flag | Definition |
|---|---|
| `mom_sign_5m` | sign(`s20_gap_5m`): +1 / −1 / 0 |
| `mom_sign_30m` | sign(`s20_gap_30m`) |
| `mom_sign_1h` | sign(`s20_gap_1h`) |
| `agree_5_30` | 1 if 5m sign == 30m sign **and both nonzero** |
| `agree_5_1h` | 1 if 5m sign == 1h sign and both nonzero |
| `agree_30_1h` | 1 if 30m sign == 1h sign and both nonzero |
| `agree_all` | 1 if all three signs equal and nonzero |
| `agree_count` | `agree_5_30 + agree_5_1h + agree_30_1h` (0–3 pairwise) |

Gap == 0 → sign 0 (counted, not dropped). Sign 0 does not count as agreement.

## Leak tests

- 180 still 180, flags not in FEATURE_COLUMNS: **PASS**
- Shift y: flags at t unchanged: **PASS**
- Mutate next 5m close: flags at t unchanged: **PASS**
- Mutate t+2 close: flags at t unchanged: **PASS**

## Val acc (same rows as harness)

| Head | 180 logistic | 180+flags logistic | KEY Δ | Tree d4 +flags | Majority | Persist |
|---|---|---|---|---|---|---|
| 5m `y_5m_nextclose_vs_close` | 50.92% | **50.90%** | **-0.03 pp** | 50.70% | 50.31% | 49.77% |
| 10m `y_5m_close2_vs_close` | 51.12% | **51.04%** | **-0.08 pp** | 50.92% | 50.70% | 49.69% |

Purge/embargo: 5m **5m/5m**, 10m **10m/10m**. fold_60_20, seed 0, logistic C=1.

## agree_all = 1 vs 0

| Head | Slice | n | 180+flags | 180-only | Persist | 180+flags − persist |
|---|---|---|---|---|---|---|
| 5m | agree_all=1 | 35,762 | 50.84% | 50.81% | 49.93% | +0.90 pp |
| 5m | agree_all=0 | 27,903 | 50.98% | 51.07% | 49.56% | +1.41 pp |
| 10m | agree_all=1 | 36,029 | 51.30% | 51.37% | 49.69% | +1.61 pp |
| 10m | agree_all=0 | 28,282 | 50.71% | 50.80% | 49.69% | +1.02 pp |

5m: agree_all=1 is **not** above persist by a material margin (+0.90 pp vs persist on the same rows).
10m: agree_all=1 vs persist on that slice +1.61 pp. Vs 180-only on the same rows -0.07 pp. agree_all=1 acc 51.30% vs agree_all=0 50.71% — not a material regime.

## Tree first split (180+flags)

- 5m: `lad_g1_5m`
- 10m: `s4_lo_gap_30m`

Replay: `python scripts/tf_agree_flags_eval.py`. Tests: `pytest tests/test_tf_agree_flags.py -q`.

