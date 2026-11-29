# CEO — gated FIRE tests (paper only)

**Decision:** **B — no confirmed edge.** FIRE 5m n=39,291 coverage 61.72%; R -0.0477 95% CI [-0.0560, -0.0405] vs placebo -0.0417. Best vs placebo: P14 10m high R -0.0073 vs placebo -0.0478 CI [-0.0306, +0.0194]. Holm (H0: R≤0) rejects none. No slice confirmed on train-late. Do not fire live.

Scoped, not a law: *Pooled, ungated TA did not beat majority/persist by a material margin on this data.*
No live orders. Sealed newest 20% never scored. Observation only.

## Tested / NOT tested

| | |
|---|---|
| **Tested** | EURUSD 5m bars; fold_60_20 val; horizons **5m and 10m** close-to-close; FIRE_BUY/SELL from 180 + TF-agree flags; 0.1 pip spread; stop = 1× completed-5m Wilder ATR14 as risk unit; block bootstrap 12×5m; random-fire placebo same n same tide mix; Holm on 16 pre-registered slices; train-late 50% as second non-sealed cut. |
| **NOT tested** | Sealed 20%; live orders; 30m/60m horizons; other pairs; swap/slippage beyond 0.1 pip; TypeSafe/Jev; new indicators; Set 1 (1m/15m); session-hour gates; distance-to-band stops. |

## Step 1 — scoreboard vs intent

Intent: expectancy per unit risk after spread, **FIRE bars only**.

Mismatches in prior writeups:
1. Pooled accuracy on every bar, including WAIT.
2. Waiting counted in the denominator (a miss/hit vs 50%).
3. No spread.
4. No ATR-normalized R (stop not defined).
5. No coverage.
6. No 95% CI; iid assumed.
7. No same-coverage same-tide placebo.
8. Typical-price labels treated as the score.

Fix this turn: score only FIRE; WAIT is not a miss; net 0.1 pip; R = (signed move − spread) / ATR; block bootstrap; placebo; Holm.

## ACT (pre-registered, known at t)

- **TIDE:** sign(`s20_gap_1h`). long_only / short_only. FLAT iff gap==0 (no fire).
- **REGIME:** train-only tertiles of completed-5m Wilder ATR14 (low / mid / high). Not in the 180; same ATR already used to scale `s20_gap`. Bins from train, applied to val.
- **BREATH:** `rsi_pullback_state` ≠ 0 (existing pullback column).
- **LAUNCH:** not breath AND `|s20_gap_5m|` ≥ train 66th percentile.
- **OTHER:** remainder.
- **FIRE_BUY:** tide long AND `mom_sign_5m` long AND `agree_5_1h`. **FIRE_SELL** mirror. Else WAIT. Never against 1h tide.
- Spread: **1e-05** (0.1 pip). Stop: **1 ATR**. Block: **12** five-minute bars.
- Train ATR tertiles (5m): [0.000279, 0.000452]. Launch |s20_gap_5m| q66: 1.4581 ATR units.

Confirmatory list (Holm α=0.05), frozen before looking:

| ID | Horizon | Tide | Regime | Breath |
|---|---|---|---|---|
| P1 | 5m | all | all | all |
| P2 | 10m | all | all | all |
| P3 | 5m | long | all | all |
| P4 | 5m | short | all | all |
| P5 | 5m | all | low | all |
| P6 | 5m | all | mid | all |
| P7 | 5m | all | high | all |
| P8 | 5m | all | all | breath |
| P9 | 5m | all | all | launch |
| P10 | 10m | long | all | all |
| P11 | 10m | short | all | all |
| P12 | 10m | all | low | all |
| P13 | 10m | all | mid | all |
| P14 | 10m | all | high | all |
| P15 | 10m | all | all | breath |
| P16 | 10m | all | all | launch |

Full tide×regime×breath×horizon cross is **descriptive** (n + R bound). Not Holm. Not called an edge.
30m/60m not opened: 5m/10m produced no confirmed candidate.

## Leak

FIRE mask is a function of X at t (`s20_gap_*`, `rsi_pullback_state`). Tests: **PASS (see tests/test_act_fire.py)**.

## Val FIRE overall

| Horizon | n FIRE | Coverage | Hit | Net pips | R | 95% CI R | Majority hit | Persist hit | Placebo mean R |
|---|---|---|---|---|---|---|---|---|---|
| 5m | 39,291 | 61.72% | 48.94% | -0.1228 | -0.0477 R | [-0.0560, -0.0405] | 50.30% | 49.88% | -0.0417 R |
| 10m | 39,603 | 61.58% | 48.51% | -0.1463 | -0.0574 R | [-0.0719, -0.0434] | 50.77% | 49.64% | -0.0477 R |

## Confirmatory slices (val)

Holm α=0.05 on one-sided H0: mean R ≤ 0. Reject means a **positive** edge, not “R ≠ 0”.

| ID | n | Hit | R | 95% CI R | vs placebo R | Holm |
|---|---|---|---|---|---|---|
| P1 5m all FIRE | 39,291 | 48.94% | -0.0477 R | [-0.0553, -0.0401] | -0.0417 R | keep H0 (no +R) |
| P2 10m all FIRE | 39,603 | 48.51% | -0.0574 R | [-0.0727, -0.0464] | -0.0481 R | keep H0 (no +R) |
| P3 5m long | 19,775 | 49.25% | -0.0498 R | [-0.0610, -0.0384] | -0.0450 R | keep H0 (no +R) |
| P4 5m short | 19,516 | 48.63% | -0.0456 R | [-0.0565, -0.0353] | -0.0385 R | keep H0 (no +R) |
| P5 5m low | 17,012 | 48.64% | -0.0789 R | [-0.0897, -0.0655] | -0.0418 R | keep H0 (no +R) |
| P6 5m mid | 11,969 | 49.07% | -0.0354 R | [-0.0492, -0.0219] | -0.0419 R | keep H0 (no +R) |
| P7 5m high | 10,310 | 49.29% | -0.0106 R | [-0.0238, +0.0029] | -0.0419 R | keep H0 (no +R) |
| P8 5m breath | 849 | 48.88% | -0.0721 R | [-0.1305, -0.0123] | -0.0413 R | keep H0 (no +R) |
| P9 5m launch | 16,082 | 48.46% | -0.0496 R | [-0.0636, -0.0372] | -0.0419 R | keep H0 (no +R) |
| P10 10m long | 19,949 | 49.28% | -0.0640 R | [-0.0850, -0.0444] | -0.0529 R | keep H0 (no +R) |
| P11 10m short | 19,654 | 47.72% | -0.0508 R | [-0.0705, -0.0294] | -0.0431 R | keep H0 (no +R) |
| P12 10m low | 17,212 | 48.53% | -0.0958 R | [-0.1172, -0.0744] | -0.0489 R | keep H0 (no +R) |
| P13 10m mid | 12,020 | 48.31% | -0.0457 R | [-0.0697, -0.0216] | -0.0476 R | keep H0 (no +R) |
| P14 10m high | 10,371 | 48.69% | -0.0073 R | [-0.0306, +0.0194] | -0.0478 R | keep H0 (no +R) |
| P15 10m breath | 843 | 50.53% | -0.0662 R | [-0.1563, +0.0187] | -0.0450 R | keep H0 (no +R) |
| P16 10m launch | 16,195 | 47.66% | -0.0671 R | [-0.0908, -0.0429] | -0.0467 R | keep H0 (no +R) |

## Train-late 50% (second non-sealed cut)

| Cut | n | R | 95% CI R |
|---|---|---|---|
| 5m overall FIRE | 60,442 | -0.0420 R | [-0.0481, -0.0355] |
| 5m P1 | 60,442 | -0.0420 R | [-0.0473, -0.0362] |
| 5m P3 | 31,687 | -0.0436 R | [-0.0513, -0.0360] |
| 5m P4 | 28,755 | -0.0403 R | [-0.0492, -0.0312] |
| 5m P5 | 15,976 | -0.0690 R | [-0.0806, -0.0565] |
| 5m P6 | 19,152 | -0.0446 R | [-0.0555, -0.0344] |
| 5m P7 | 25,314 | -0.0229 R | [-0.0305, -0.0142] |
| 5m P8 | 1,253 | -0.0126 R | [-0.0475, +0.0227] |
| 5m P9 | 24,004 | -0.0485 R | [-0.0576, -0.0390] |
| 10m overall FIRE | 60,963 | -0.0511 R | [-0.0624, -0.0401] |
| 10m P2 | 60,963 | -0.0511 R | [-0.0612, -0.0407] |
| 10m P10 | 31,970 | -0.0532 R | [-0.0697, -0.0385] |
| 10m P11 | 28,993 | -0.0487 R | [-0.0647, -0.0334] |
| 10m P12 | 16,098 | -0.0749 R | [-0.0946, -0.0514] |
| 10m P13 | 19,393 | -0.0583 R | [-0.0777, -0.0391] |
| 10m P14 | 25,472 | -0.0306 R | [-0.0466, -0.0158] |
| 10m P15 | 1,261 | -0.0462 R | [-0.1033, +0.0190] |
| 10m P16 | 24,186 | -0.0604 R | [-0.0779, -0.0433] |

## Bounds (confirmatory, val)

If CI includes 0, edge at most the CI upper bound at 95%.

| Slice | n | R | 95% CI | At most (95%) |
|---|---|---|---|---|
| 5m all FIRE | 39,291 | -0.0477 R | [-0.0553, -0.0401] | -0.0401 R |
| 5m long | 19,775 | -0.0498 R | [-0.0610, -0.0384] | -0.0384 R |
| 5m short | 19,516 | -0.0456 R | [-0.0565, -0.0353] | -0.0353 R |
| 5m low | 17,012 | -0.0789 R | [-0.0897, -0.0655] | -0.0655 R |
| 5m mid | 11,969 | -0.0354 R | [-0.0492, -0.0219] | -0.0219 R |
| 5m high | 10,310 | -0.0106 R | [-0.0238, +0.0029] | +0.0029 R |
| 5m breath | 849 | -0.0721 R | [-0.1305, -0.0123] | -0.0123 R |
| 5m launch | 16,082 | -0.0496 R | [-0.0636, -0.0372] | -0.0372 R |
| 10m all FIRE | 39,603 | -0.0574 R | [-0.0727, -0.0464] | -0.0464 R |
| 10m long | 19,949 | -0.0640 R | [-0.0850, -0.0444] | -0.0444 R |
| 10m short | 19,654 | -0.0508 R | [-0.0705, -0.0294] | -0.0294 R |
| 10m low | 17,212 | -0.0958 R | [-0.1172, -0.0744] | -0.0744 R |
| 10m mid | 12,020 | -0.0457 R | [-0.0697, -0.0216] | -0.0216 R |
| 10m high | 10,371 | -0.0073 R | [-0.0306, +0.0194] | +0.0194 R |
| 10m breath | 843 | -0.0662 R | [-0.1563, +0.0187] | +0.0187 R |
| 10m launch | 16,195 | -0.0671 R | [-0.0908, -0.0429] | -0.0429 R |

## Descriptive cross (tide × regime × breath × horizon). Not Holm. Not an edge.

| Slice | n | Hit | R | 95% CI R |
|---|---|---|---|---|
| 5m long low breath | 188 | 46.28% | -0.1831 R | [-0.3158, -0.0491] |
| 5m long low launch | 3,168 | 47.79% | -0.0883 R | [-0.1260, -0.0531] |
| 5m long low other | 5,285 | 49.33% | -0.0911 R | [-0.1135, -0.0679] |
| 5m long mid breath | 125 | 48.00% | -0.0844 R | [-0.2721, +0.0908] |
| 5m long mid launch | 2,563 | 48.11% | -0.0572 R | [-0.0862, -0.0266] |
| 5m long mid other | 3,467 | 51.40% | -0.0007 R | [-0.0246, +0.0268] |
| 5m long high breath | 92 | 41.30% | -0.1212 R | [-0.3667, +0.1098] |
| 5m long high launch | 2,463 | 49.82% | +0.0077 R | [-0.0193, +0.0360] |
| 5m long high other | 2,424 | 49.13% | -0.0158 R | [-0.0407, +0.0079] |
| 5m short low breath | 184 | 52.17% | -0.0038 R | [-0.1296, +0.1102] |
| 5m short low launch | 3,316 | 48.91% | -0.0702 R | [-0.1005, -0.0461] |
| 5m short low other | 4,871 | 48.22% | -0.0642 R | [-0.0854, -0.0374] |
| 5m short mid breath | 151 | 49.01% | -0.0652 R | [-0.1686, +0.0494] |
| 5m short mid launch | 2,168 | 48.34% | -0.0425 R | [-0.0777, -0.0081] |
| 5m short mid other | 3,495 | 47.95% | -0.0465 R | [-0.0706, -0.0217] |
| 5m short high breath | 109 | 55.05% | +0.0499 R | [-0.0737, +0.1770] |
| 5m short high launch | 2,404 | 47.84% | -0.0270 R | [-0.0560, +0.0035] |
| 5m short high other | 2,818 | 50.25% | -0.0070 R | [-0.0313, +0.0170] |
| 10m long low breath | 187 | 47.59% | -0.2703 R | [-0.4778, -0.0695] |
| 10m long low launch | 3,182 | 47.20% | -0.1379 R | [-0.1999, -0.0687] |
| 10m long low other | 5,367 | 49.54% | -0.1105 R | [-0.1522, -0.0663] |
| 10m long mid breath | 123 | 51.22% | -0.0910 R | [-0.4083, +0.1626] |
| 10m long mid launch | 2,579 | 48.00% | -0.0637 R | [-0.1155, -0.0145] |
| 10m long mid other | 3,486 | 51.41% | -0.0074 R | [-0.0538, +0.0415] |
| 10m long high breath | 93 | 41.94% | -0.1278 R | [-0.3943, +0.1401] |
| 10m long high launch | 2,485 | 49.94% | +0.0229 R | [-0.0247, +0.0735] |
| 10m long high other | 2,447 | 49.37% | -0.0152 R | [-0.0668, +0.0303] |
| 10m short low breath | 185 | 57.30% | +0.1193 R | [-0.0503, +0.2883] |
| 10m short low launch | 3,360 | 48.57% | -0.0864 R | [-0.1370, -0.0390] |
| 10m short low other | 4,931 | 47.96% | -0.0605 R | [-0.0971, -0.0220] |
| 10m short mid breath | 147 | 48.30% | -0.0823 R | [-0.2809, +0.1545] |
| 10m short mid launch | 2,189 | 45.82% | -0.0671 R | [-0.1253, -0.0055] |
| 10m short mid other | 3,496 | 46.91% | -0.0540 R | [-0.0968, -0.0086] |
| 10m short high breath | 108 | 53.70% | +0.0726 R | [-0.0814, +0.2292] |
| 10m short high launch | 2,400 | 45.92% | -0.0430 R | [-0.0981, +0.0140] |
| 10m short high other | 2,838 | 49.40% | +0.0041 R | [-0.0383, +0.0447] |

## Step 3 — next 3 by information gain (not run)

1. **Session/hour gate on the same FIRE set** (London vs NY vs Asia). Highest remaining info: coverage is high; pooling hours may hide one window.
2. **|s20_gap_5m| quintiles inside FIRE** (distance from SMA20 in ATR). Tests whether only the tail of LAUNCH pays.
3. **30m horizon** only if (1) or (2) produces a confirmed 5m/10m candidate. Not opened this turn.

**Pick:** (1) session/hour gate. Not run this turn.

## Pin

- tested / NOT tested table: **yes**
- CIs: **yes** (block=12, boot=400)
- coverage: **yes**
- placebo: **yes** (n_draw=200, same n, same tide mix)
- sealed scored: **False**

Replay: `python scripts/ceo_gated_tests.py`. Leak: `pytest tests/test_act_fire.py -q`.

## v2 scoring fix (Mark critique)

Gross vs cost R, regime-matched placebo, FIRE+30m, tight FIRE v2: `docs/ceo-gated-tests-v2.md`. **No new edge. No Holm. Decision B stands.** Sealed still sealed.
