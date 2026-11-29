# CEO gated tests v2 — scoring fix (paper only)

**No new edge claimed. No Holm. Decision B from v1 still stands.**
Sealed newest 20% never scored. No live orders. Observation only.

Mark critique: net R mixed a shrinking spread/ATR cost into the regime table, and the placebo was not regime-matched.

## Tested / NOT tested

| | |
|---|---|
| **Tested** | EURUSD 5m; fold_60_20 val; horizons **5m and 10m** close-to-close (not 30m/60m *horizon*); FIRE v1 and FIRE+30m (`agree_5_30` AND `agree_5_1h`); gross R = signed move / ATR; cost R = 0.1 pip / ATR; net R = gross − cost; block bootstrap 12×5m; random-fire placebo **within ATR tertile** (same n, same tide mix in-bin); tight FIRE v2 (high ATR + launch|breath + 30m and 1h agree), ATR cutoff tuned on **train only** to ~5–10% train coverage. |
| **NOT tested** | Sealed 20%; live orders; 30m/60m *horizons*; session/hour gates; launch-fade topology; Holm / second-fold confirmation of v2; other pairs; swap/slippage beyond 0.1 pip; TypeSafe/Jev; new indicators. |

## Scoring identities

- Gross R = (side × Δclose) / ATR14. Cost R = `1e-05` / ATR14. Net R = gross − cost.
- Stop still 1 ATR. Waiting is not a miss. Score FIRE bars only.
- Placebo (regime slices): sample n_buy / n_sell **inside that ATR bin**, same tide mix.
- Placebo (overall): stratified — same n_buy/n_sell **per ATR bin** as FIRE, then pooled.

## FIRE+30m (coverage, not a new edge)

`FIRE_BUY` v1: tide long AND `mom_sign_5m` long AND `agree_5_1h`.
`FIRE_BUY` +30m: v1 AND `agree_5_30` (`mom_sign_30m` == `mom_sign_5m`, both nonzero).
Never against 1h tide. `agree_5_30` ∧ `agree_5_1h` with matching 5m sign ⇒ `agree_all`.

| Horizon | FIRE v1 n | v1 coverage | FIRE+30m n | +30m coverage | Δ coverage |
|---|---|---|---|---|---|
| 5m | 39,291 | 61.72% | 35,762 | 56.17% | -5.54 pp |
| 10m | 39,603 | 61.58% | 36,029 | 56.02% | -5.56 pp |

## Step A — gross R vs cost R (FIRE v1)

No Holm. Descriptive scoring fix only.

| ID | n | Hit | Gross R | Gross 95% CI | Cost R | Net R | Net 95% CI | Regime-matched placebo net | Placebo gross |
|---|---|---|---|---|---|---|---|---|---|
| P1 5m all FIRE | 39,291 | 48.94% | -0.0109 R | [-0.0189, -0.0037] | +0.0369 R | -0.0477 R | [-0.0560, -0.0405] | -0.0409 R | -0.0037 R |
| P2 10m all FIRE | 39,603 | 48.51% | -0.0204 R | [-0.0353, -0.0071] | +0.0370 R | -0.0574 R | [-0.0714, -0.0436] | -0.0462 R | -0.0089 R |
| P5 5m low | 17,012 | 48.64% | -0.0236 R | [-0.0376, -0.0091] | +0.0553 R | -0.0789 R | [-0.0907, -0.0647] | -0.0623 R | -0.0064 R |
| P6 5m mid | 11,969 | 49.07% | -0.0068 R | [-0.0213, +0.0080] | +0.0286 R | -0.0354 R | [-0.0493, -0.0213] | -0.0328 R | -0.0042 R |
| P7 5m high | 10,310 | 49.29% | +0.0054 R | [-0.0091, +0.0182] | +0.0160 R | -0.0106 R | [-0.0249, +0.0016] | -0.0141 R | +0.0020 R |
| P12 10m low | 17,212 | 48.53% | -0.0403 R | [-0.0629, -0.0158] | +0.0555 R | -0.0958 R | [-0.1186, -0.0743] | -0.0711 R | -0.0149 R |
| P13 10m mid | 12,020 | 48.31% | -0.0171 R | [-0.0392, +0.0091] | +0.0286 R | -0.0457 R | [-0.0702, -0.0198] | -0.0397 R | -0.0110 R |
| P14 10m high | 10,371 | 48.69% | +0.0087 R | [-0.0120, +0.0372] | +0.0160 R | -0.0073 R | [-0.0320, +0.0147] | -0.0125 R | +0.0036 R |

### High ATR gross — is it flat before cost?

P7 5m high ATR (FIRE v1): gross R +0.0054 R 95% CI [-0.0091, +0.0182] vs low P5 gross -0.0236 R / mid P6 -0.0068 R. Cost R high +0.0160 R vs low +0.0553 R (low-ATR pays more spread per R). Gross in high ATR **includes 0** (flat before cost). Regime-matched placebo gross +0.0020 R. **Not an edge.**

## Step A — FIRE+30m same slices (gross / cost / net, regime-matched placebo)

| ID | n | Coverage | Gross R | Cost R | Net R | Net 95% CI | Regime-matched placebo net |
|---|---|---|---|---|---|---|---|
| P1+30m 5m all FIRE | 35,762 | 56.17% | -0.0122 R | +0.0361 R | -0.0483 R | [-0.0566, -0.0394] | -0.0401 R |
| P2+30m 10m all FIRE | 36,029 | 56.02% | -0.0214 R | +0.0363 R | -0.0576 R | [-0.0706, -0.0424] | -0.0460 R |
| P5+30m 5m low | 14,984 | 23.54% | -0.0270 R | +0.0548 R | -0.0818 R | [-0.0953, -0.0695] | -0.0624 R |
| P6+30m 5m mid | 11,040 | 17.34% | -0.0066 R | +0.0286 R | -0.0352 R | [-0.0497, -0.0214] | -0.0326 R |
| P7+30m 5m high | 9,738 | 15.30% | +0.0043 R | +0.0160 R | -0.0116 R | [-0.0259, +0.0027] | -0.0144 R |
| P12+30m 10m low | 15,149 | 23.56% | -0.0434 R | +0.0550 R | -0.0984 R | [-0.1259, -0.0723] | -0.0723 R |
| P13+30m 10m mid | 11,089 | 17.24% | -0.0155 R | +0.0286 R | -0.0441 R | [-0.0736, -0.0206] | -0.0391 R |
| P14+30m 10m high | 9,791 | 15.22% | +0.0062 R | +0.0160 R | -0.0098 R | [-0.0370, +0.0185] | -0.0131 R |

## Step B — tight FIRE v2 (no Holm, not an edge)

Definition (known at t): **high ATR** (train-tuned cutoff) AND (**launch OR breath**) AND `agree_5_30` AND `agree_5_1h` AND 5m sign with 1h tide. Else WAIT.
- Train ATR high cutoff: quantile **0.75** → ATR > **0.000514** (tertile was q=0.667).
- Launch |s20_gap_5m| q66 (unchanged, train): **1.4581**. Breath = `rsi_pullback_state` ≠ 0.
- Train coverage of this mask: **7.84%** (target 5–10%). Applied to val; not retuned.

| Horizon | n | Coverage | Gross R | Gross 95% CI | Cost R | Net R | Net 95% CI | High-ATR regime-matched placebo net | Placebo gross |
|---|---|---|---|---|---|---|---|---|---|
| 5m | 3,687 | 5.79% | +0.0010 R | [-0.0254, +0.0232] | +0.0142 R | -0.0132 R | [-0.0376, +0.0083] | -0.0134 R | +0.0010 R |
| 10m | 3,685 | 5.73% | +0.0120 R | [-0.0278, +0.0540] | +0.0142 R | -0.0023 R | [-0.0469, +0.0370] | -0.0102 R | +0.0041 R |

## Pin

- tested / NOT tested: **yes**
- CIs: **yes**
- coverage: **yes**
- regime-matched placebo: **yes**
- Holm this turn: **no (explicit)**
- sealed scored: **False**
- new edge claimed: **no**

Replay: `python scripts/ceo_gated_tests_v2.py`. Leak: `pytest tests/test_act_fire.py -q`.

