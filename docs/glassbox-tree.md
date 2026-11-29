# Glass-box START — shallow decision tree

Decision tree only. Same 180 columns. No new features. Sealed unscored. Not an LLM.
sklearn `DecisionTreeClassifier` max_depth=4, min_samples_leaf=200, seed 0, fold_60_20.
Fit on **unscaled** X so thresholds are in native units (readable). Train-only median fill only if a NaN appears.

## Val acc

| Head | Tree | Logistic 180 | Majority | Persist | First split |
|---|---|---|---|---|---|
| 5m `y_5m_nextclose_vs_close` | **50.70%** | 50.92% | 50.31% | 49.77% | `lad_g1_5m` ≤ 0.640596 — still copying close-vs-mean |
| 10m `y_5m_close2_vs_close` | **50.92%** | 51.12% | 50.70% | 49.69% | `s4_lo_gap_30m` ≤ 0.244968 — still copying close-vs-mean |

Purge/embargo: 5m head **5m/5m**. 10m head **10m/10m**.

## 5m `y_5m_nextclose_vs_close`

n_val=63,665 leaves=16 purge=5m embargo=5m.
**First split is `lad_g1_5m` — still copying close-vs-mean.**

### If-then

if `lad_g1_5m` ≤ 0.640596:
  if `s4_lo_gap_30m` ≤ 0.342702:
    if `s4_hi_gap_5m` ≤ -1.36165:
      if `ltf_cci10_gap` ≤ -273.222:
        → **UP** leaf up-rate 0.674 (n=267)
      else `ltf_cci10_gap` > -273.222:
        → **UP** leaf up-rate 0.537 (n=18,080)
    else `s4_hi_gap_5m` > -1.36165:
      if `lad_g3_30m` ≤ 0.112379:
        → **UP** leaf up-rate 0.520 (n=43,387)
      else `lad_g3_30m` > 0.112379:
        → **UP** leaf up-rate 0.502 (n=20,093)
  else `s4_lo_gap_30m` > 0.342702:
    if `s4_lo_gap_5m` ≤ -0.464227:
      if `bbs_sma20_gap_1h` ≤ 1.65966:
        → **UP** leaf up-rate 0.525 (n=1,677)
      else `bbs_sma20_gap_1h` > 1.65966:
        → **UP** leaf up-rate 0.636 (n=387)
    else `s4_lo_gap_5m` > -0.464227:
      if `sma_cd_gap_1h` ≤ -0.171007:
        → **DOWN** leaf up-rate 0.488 (n=35,055)
      else `sma_cd_gap_1h` > -0.171007:
        → **UP** leaf up-rate 0.501 (n=40,450)
else `lad_g1_5m` > 0.640596:
  if `bbs_sma20_gap_1h` ≤ 1.05341:
    if `s4rbb_pctb_1h` ≤ -0.0339196:
      if `ltf_std7_gap` ≤ -0.782007:
        → **UP** leaf up-rate 0.546 (n=295)
      else `ltf_std7_gap` > -0.782007:
        → **DOWN** leaf up-rate 0.427 (n=2,375)
    else `s4rbb_pctb_1h` > -0.0339196:
      if `s4_hi_gap_30m` ≤ -0.594429:
        → **UP** leaf up-rate 0.528 (n=2,656)
      else `s4_hi_gap_30m` > -0.594429:
        → **DOWN** leaf up-rate 0.472 (n=17,205)
  else `bbs_sma20_gap_1h` > 1.05341:
    if `htf1_std14_gap` ≤ -0.374586:
      if `lad_p2_1h` ≤ 0.5:
        → **DOWN** leaf up-rate 0.354 (n=551)
      else `lad_p2_1h` > 0.5:
        → **DOWN** leaf up-rate 0.454 (n=383)
    else `htf1_std14_gap` > -0.374586:
      if `htf2_std7_gap` ≤ -0.963402:
        → **UP** leaf up-rate 0.608 (n=212)
      else `htf2_std7_gap` > -0.963402:
        → **DOWN** leaf up-rate 0.453 (n=9,004)

### export_text

```
|--- lad_g1_5m <= 0.640596
|   |--- s4_lo_gap_30m <= 0.342702
|   |   |--- s4_hi_gap_5m <= -1.361647
|   |   |   |--- ltf_cci10_gap <= -273.221619
|   |   |   |   |--- class: 1
|   |   |   |--- ltf_cci10_gap >  -273.221619
|   |   |   |   |--- class: 1
|   |   |--- s4_hi_gap_5m >  -1.361647
|   |   |   |--- lad_g3_30m <= 0.112379
|   |   |   |   |--- class: 1
|   |   |   |--- lad_g3_30m >  0.112379
|   |   |   |   |--- class: 1
|   |--- s4_lo_gap_30m >  0.342702
|   |   |--- s4_lo_gap_5m <= -0.464227
|   |   |   |--- bbs_sma20_gap_1h <= 1.659656
|   |   |   |   |--- class: 1
|   |   |   |--- bbs_sma20_gap_1h >  1.659656
|   |   |   |   |--- class: 1
|   |   |--- s4_lo_gap_5m >  -0.464227
|   |   |   |--- sma_cd_gap_1h <= -0.171007
|   |   |   |   |--- class: 0
|   |   |   |--- sma_cd_gap_1h >  -0.171007
|   |   |   |   |--- class: 1
|--- lad_g1_5m >  0.640596
|   |--- bbs_sma20_gap_1h <= 1.053407
|   |   |--- s4rbb_pctb_1h <= -0.033920
|   |   |   |--- ltf_std7_gap <= -0.782007
|   |   |   |   |--- class: 1
|   |   |   |--- ltf_std7_gap >  -0.782007
|   |   |   |   |--- class: 0
|   |   |--- s4rbb_pctb_1h >  -0.033920
|   |   |   |--- s4_hi_gap_30m <= -0.594429
|   |   |   |   |--- class: 1
|   |   |   |--- s4_hi_gap_30m >  -0.594429
|   |   |   |   |--- class: 0
|   |--- bbs_sma20_gap_1h >  1.053407
|   |   |--- htf1_std14_gap <= -0.374586
|   |   |   |--- lad_p2_1h <= 0.500000
|   |   |   |   |--- class: 0
|   |   |   |--- lad_p2_1h >  0.500000
|   |   |   |   |--- class: 0
|   |   |--- htf1_std14_gap >  -0.374586
|   |   |   |--- htf2_std7_gap <= -0.963402
|   |   |   |   |--- class: 1
|   |   |   |--- htf2_std7_gap >  -0.963402
|   |   |   |   |--- class: 0
```

### Dump (10 val rows, mixed right/wrong × high/low leaf purity)

**1.** 2025-02-26 19:50:00 — right
- A p(up)=0.537 / leaf up-rate=0.537 (leaf n=18,080)
- B call **up** vs actual **up** (next/t+2 close 1.04924)
- C lad_g1_5m = -0.94676  ≤  0.640596; s4_lo_gap_30m = -0.849979  ≤  0.342702; s4_hi_gap_5m = -1.42591  ≤  -1.36165; ltf_cci10_gap = -77.6947  >  -273.222
- D close−typical = -0.000087 (close≤typ)
- E O=1.04935 H=1.04949 L=1.04833 C=1.04878

**2.** 2024-11-29 18:50:00 — right
- A p(up)=0.520 / leaf up-rate=0.520 (leaf n=43,387)
- B call **up** vs actual **up** (next/t+2 close 1.05464)
- C lad_g1_5m = -0.13047  ≤  0.640596; s4_lo_gap_30m = -0.151716  ≤  0.342702; s4_hi_gap_5m = -0.790071  >  -1.36165; lad_g3_30m = 0.0429862  ≤  0.112379
- D close−typical = -0.000053 (close≤typ)
- E O=1.05465 H=1.05472 L=1.05414 C=1.05435

**3.** 2024-07-26 00:15:00 — WRONG
- A p(up)=0.520 / leaf up-rate=0.520 (leaf n=43,387)
- B call **up** vs actual **down** (next/t+2 close 1.08442)
- C lad_g1_5m = -0.594179  ≤  0.640596; s4_lo_gap_30m = 0.0521822  ≤  0.342702; s4_hi_gap_5m = -0.660199  >  -1.36165; lad_g3_30m = -0.213699  ≤  0.112379
- D close−typical = -0.000033 (close≤typ)
- E O=1.08454 H=1.08454 L=1.08442 C=1.08443

**4.** 2024-07-11 09:50:00 — WRONG
- A p(up)=0.520 / leaf up-rate=0.520 (leaf n=43,387)
- B call **up** vs actual **down** (next/t+2 close 1.08341)
- C lad_g1_5m = 0.126446  ≤  0.640596; s4_lo_gap_30m = 0.102285  ≤  0.342702; s4_hi_gap_5m = -0.847187  >  -1.36165; lad_g3_30m = -0.3114  ≤  0.112379
- D close−typical = +0.000027 (close>typ)
- E O=1.08335 H=1.08353 L=1.08325 C=1.08343

**5.** 2024-04-03 11:20:00 — right
- A p(up)=0.501 / leaf up-rate=0.501 (leaf n=40,450)
- B call **up** vs actual **up** (next/t+2 close 1.07727)
- C lad_g1_5m = -0.528375  ≤  0.640596; s4_lo_gap_30m = 1.17174  >  0.342702; s4_lo_gap_5m = 0.35225  >  -0.464227; sma_cd_gap_1h = 1.06374  >  -0.171007
- D close−typical = -0.000033 (close≤typ)
- E O=1.07727 H=1.07727 L=1.07715 C=1.07716

**6.** 2024-04-25 01:55:00 — right
- A p(up)=0.501 / leaf up-rate=0.501 (leaf n=40,450)
- B call **up** vs actual **up** (next/t+2 close 1.06972)
- C lad_g1_5m = 0.149993  ≤  0.640596; s4_lo_gap_30m = 0.571649  >  0.342702; s4_lo_gap_5m = 0.562475  >  -0.464227; sma_cd_gap_1h = 1.06368  >  -0.171007
- D close−typical = +0.000017 (close>typ)
- E O=1.06965 H=1.06970 L=1.06963 C=1.06969

**7.** 2025-02-14 17:05:00 — WRONG
- A p(up)=0.501 / leaf up-rate=0.501 (leaf n=40,450)
- B call **up** vs actual **down** (next/t+2 close 1.04971)
- C lad_g1_5m = -0.777477  ≤  0.640596; s4_lo_gap_30m = 0.924475  >  0.342702; s4_lo_gap_5m = -0.248967  >  -0.464227; sma_cd_gap_1h = 1.50225  >  -0.171007
- D close−typical = -0.000123 (close≤typ)
- E O=1.05040 H=1.05059 L=1.05016 C=1.05019

**8.** 2024-12-11 13:45:00 — WRONG
- A p(up)=0.488 / leaf up-rate=0.488 (leaf n=35,055)
- B call **down** vs actual **up** (next/t+2 close 1.05022)
- C lad_g1_5m = -2.68076e-08  ≤  0.640596; s4_lo_gap_30m = 0.958423  >  0.342702; s4_lo_gap_5m = 0.687299  >  -0.464227; sma_cd_gap_1h = -1.30899  ≤  -0.171007
- D close−typical = +0.000120 (close>typ)
- E O=1.04993 H=1.05007 L=1.04963 C=1.05003

**9.** 2024-10-11 12:10:00 — WRONG
- A p(up)=0.488 / leaf up-rate=0.488 (leaf n=35,055)
- B call **down** vs actual **up** (next/t+2 close 1.09480)
- C lad_g1_5m = -0.641304  ≤  0.640596; s4_lo_gap_30m = 0.655894  >  0.342702; s4_lo_gap_5m = -0.284006  >  -0.464227; sma_cd_gap_1h = -0.772623  ≤  -0.171007
- D close−typical = -0.000037 (close≤typ)
- E O=1.09474 H=1.09476 L=1.09461 C=1.09463

**10.** 2024-11-21 10:35:00 — right
- A p(up)=0.520 / leaf up-rate=0.520 (leaf n=43,387)
- B call **up** vs actual **up** (next/t+2 close 1.05295)
- C lad_g1_5m = -0.267433  ≤  0.640596; s4_lo_gap_30m = -0.305017  ≤  0.342702; s4_hi_gap_5m = -1.36148  >  -1.36165; lad_g3_30m = -0.750438  ≤  0.112379
- D close−typical = +0.000033 (close>typ)
- E O=1.05269 H=1.05275 L=1.05241 C=1.05263

## 10m `y_5m_close2_vs_close`

n_val=64,311 leaves=16 purge=10m embargo=10m.
**First split is `s4_lo_gap_30m` — still copying close-vs-mean.**

### If-then

if `s4_lo_gap_30m` ≤ 0.244968:
  if `rsisma3_gap_5m` ≤ 15.9022:
    if `lad_g2_30m` ≤ -1.84108:
      if `htf1_std7_gap` ≤ 0.50773:
        → **DOWN** leaf up-rate 0.285 (n=298)
      else `htf1_std7_gap` > 0.50773:
        → **UP** leaf up-rate 0.537 (n=242)
    else `lad_g2_30m` > -1.84108:
      if `lad_g3_30m` ≤ 0.114926:
        → **UP** leaf up-rate 0.535 (n=41,703)
      else `lad_g3_30m` > 0.114926:
        → **UP** leaf up-rate 0.511 (n=19,721)
  else `rsisma3_gap_5m` > 15.9022:
    if `sma_cd_gap_30m` ≤ 0.706905:
      if `lad_g1_30m` ≤ -0.990852:
        → **UP** leaf up-rate 0.579 (n=579)
      else `lad_g1_30m` > -0.990852:
        → **UP** leaf up-rate 0.501 (n=7,575)
    else `sma_cd_gap_30m` > 0.706905:
      if `rsisma3_gap_5m` ≤ 34.8698:
        → **DOWN** leaf up-rate 0.475 (n=3,028)
      else `rsisma3_gap_5m` > 34.8698:
        → **DOWN** leaf up-rate 0.364 (n=437)
else `s4_lo_gap_30m` > 0.244968:
  if `lad_g1_5m` ≤ -0.0280867:
    if `rsi3_dist50_30m` ≤ -0.471313:
      if `lad_50gap_5m` ≤ -3.57994:
        → **DOWN** leaf up-rate 0.452 (n=210)
      else `lad_50gap_5m` > -3.57994:
        → **UP** leaf up-rate 0.575 (n=1,302)
    else `rsi3_dist50_30m` > -0.471313:
      if `sma_ab_gap_1h` ≤ 1.6849:
        → **DOWN** leaf up-rate 0.499 (n=41,473)
      else `sma_ab_gap_1h` > 1.6849:
        → **UP** leaf up-rate 0.640 (n=236)
  else `lad_g1_5m` > -0.0280867:
    if `s4_hi_gap_30m` ≤ 0.239647:
      if `lad_50gap_30m` ≤ -0.928061:
        → **DOWN** leaf up-rate 0.500 (n=19,907)
      else `lad_50gap_30m` > -0.928061:
        → **DOWN** leaf up-rate 0.477 (n=39,435)
    else `s4_hi_gap_30m` > 0.239647:
      if `rsi7_dist50_1h` ≤ -0.399993:
        → **DOWN** leaf up-rate 0.321 (n=346)
      else `rsi7_dist50_1h` > -0.399993:
        → **DOWN** leaf up-rate 0.465 (n=17,197)

### export_text

```
|--- s4_lo_gap_30m <= 0.244968
|   |--- rsisma3_gap_5m <= 15.902164
|   |   |--- lad_g2_30m <= -1.841081
|   |   |   |--- htf1_std7_gap <= 0.507730
|   |   |   |   |--- class: 0
|   |   |   |--- htf1_std7_gap >  0.507730
|   |   |   |   |--- class: 1
|   |   |--- lad_g2_30m >  -1.841081
|   |   |   |--- lad_g3_30m <= 0.114926
|   |   |   |   |--- class: 1
|   |   |   |--- lad_g3_30m >  0.114926
|   |   |   |   |--- class: 1
|   |--- rsisma3_gap_5m >  15.902164
|   |   |--- sma_cd_gap_30m <= 0.706905
|   |   |   |--- lad_g1_30m <= -0.990852
|   |   |   |   |--- class: 1
|   |   |   |--- lad_g1_30m >  -0.990852
|   |   |   |   |--- class: 1
|   |   |--- sma_cd_gap_30m >  0.706905
|   |   |   |--- rsisma3_gap_5m <= 34.869799
|   |   |   |   |--- class: 0
|   |   |   |--- rsisma3_gap_5m >  34.869799
|   |   |   |   |--- class: 0
|--- s4_lo_gap_30m >  0.244968
|   |--- lad_g1_5m <= -0.028087
|   |   |--- rsi3_dist50_30m <= -0.471313
|   |   |   |--- lad_50gap_5m <= -3.579937
|   |   |   |   |--- class: 0
|   |   |   |--- lad_50gap_5m >  -3.579937
|   |   |   |   |--- class: 1
|   |   |--- rsi3_dist50_30m >  -0.471313
|   |   |   |--- sma_ab_gap_1h <= 1.684900
|   |   |   |   |--- class: 0
|   |   |   |--- sma_ab_gap_1h >  1.684900
|   |   |   |   |--- class: 1
|   |--- lad_g1_5m >  -0.028087
|   |   |--- s4_hi_gap_30m <= 0.239647
|   |   |   |--- lad_50gap_30m <= -0.928061
|   |   |   |   |--- class: 0
|   |   |   |--- lad_50gap_30m >  -0.928061
|   |   |   |   |--- class: 0
|   |   |--- s4_hi_gap_30m >  0.239647
|   |   |   |--- rsi7_dist50_1h <= -0.399993
|   |   |   |   |--- class: 0
|   |   |   |--- rsi7_dist50_1h >  -0.399993
|   |   |   |   |--- class: 0
```

### Dump (10 val rows, mixed right/wrong × high/low leaf purity)

**1.** 2024-09-27 14:10:00 — right
- A p(up)=0.477 / leaf up-rate=0.477 (leaf n=39,435)
- B call **down** vs actual **down** (next/t+2 close 1.11634)
- C s4_lo_gap_30m = 0.685919  >  0.244968; lad_g1_5m = 0.0131601  >  -0.0280867; s4_hi_gap_30m = -0.158664  ≤  0.239647; lad_50gap_30m = -0.074792  >  -0.928061
- D close−typical = -0.000050 (close≤typ)
- E O=1.11637 H=1.11661 L=1.11624 C=1.11635

**2.** 2024-10-16 02:30:00 — right
- A p(up)=0.535 / leaf up-rate=0.535 (leaf n=41,703)
- B call **up** vs actual **up** (next/t+2 close 1.08874)
- C s4_lo_gap_30m = -0.0734891  ≤  0.244968; rsisma3_gap_5m = 9.15235  ≤  15.9022; lad_g2_30m = -0.362546  >  -1.84108; lad_g3_30m = -0.112683  ≤  0.114926
- D close−typical = -0.000013 (close≤typ)
- E O=1.08875 H=1.08877 L=1.08865 C=1.08869

**3.** 2024-04-09 22:50:00 — WRONG
- A p(up)=0.477 / leaf up-rate=0.477 (leaf n=39,435)
- B call **down** vs actual **up** (next/t+2 close 1.08572)
- C s4_lo_gap_30m = 0.890756  >  0.244968; lad_g1_5m = 0.105446  >  -0.0280867; s4_hi_gap_30m = 0.153858  ≤  0.239647; lad_50gap_30m = -0.567493  >  -0.928061
- D close−typical = +0.000020 (close>typ)
- E O=1.08557 H=1.08563 L=1.08555 C=1.08562

**4.** 2025-04-04 13:20:00 — WRONG
- A p(up)=0.465 / leaf up-rate=0.465 (leaf n=17,197)
- B call **down** vs actual **up** (next/t+2 close 1.10468)
- C s4_lo_gap_30m = 2.29865  >  0.244968; lad_g1_5m = 2.91467  >  -0.0280867; s4_hi_gap_30m = 0.970215  >  0.239647; rsi7_dist50_1h = -0.229669  >  -0.399993
- D close−typical = +0.001050 (close>typ)
- E O=1.10023 H=1.10328 L=1.10007 C=1.10325

**5.** 2025-04-03 15:25:00 — right
- A p(up)=0.499 / leaf up-rate=0.499 (leaf n=41,473)
- B call **down** vs actual **down** (next/t+2 close 1.10765)
- C s4_lo_gap_30m = 0.906871  >  0.244968; lad_g1_5m = -0.0312853  ≤  -0.0280867; rsi3_dist50_30m = 0.587935  >  -0.471313; sma_ab_gap_1h = 1.09869  ≤  1.6849
- D close−typical = -0.000050 (close≤typ)
- E O=1.10841 H=1.10879 L=1.10820 C=1.10842

**6.** 2025-02-14 18:25:00 — right
- A p(up)=0.499 / leaf up-rate=0.499 (leaf n=41,473)
- B call **down** vs actual **down** (next/t+2 close 1.05032)
- C s4_lo_gap_30m = 0.723875  >  0.244968; lad_g1_5m = -0.0997067  ≤  -0.0280867; rsi3_dist50_30m = 0.46821  >  -0.471313; sma_ab_gap_1h = 0.793919  ≤  1.6849
- D close−typical = -0.000053 (close≤typ)
- E O=1.05045 H=1.05056 L=1.05030 C=1.05035

**7.** 2025-03-06 05:05:00 — WRONG
- A p(up)=0.511 / leaf up-rate=0.511 (leaf n=19,721)
- B call **up** vs actual **down** (next/t+2 close 1.07964)
- C s4_lo_gap_30m = 0.00570275  ≤  0.244968; rsisma3_gap_5m = -21.0734  ≤  15.9022; lad_g2_30m = -0.150806  >  -1.84108; lad_g3_30m = 0.369411  >  0.114926
- D close−typical = -0.000053 (close≤typ)
- E O=1.08010 H=1.08015 L=1.07991 C=1.07995

**8.** 2024-07-30 08:15:00 — WRONG
- A p(up)=0.499 / leaf up-rate=0.499 (leaf n=41,473)
- B call **down** vs actual **up** (next/t+2 close 1.08230)
- C s4_lo_gap_30m = 0.466728  >  0.244968; lad_g1_5m = -0.815053  ≤  -0.0280867; rsi3_dist50_30m = 0.625662  >  -0.471313; sma_ab_gap_1h = 0.221786  ≤  1.6849
- D close−typical = -0.000023 (close≤typ)
- E O=1.08229 H=1.08238 L=1.08225 C=1.08228

**9.** 2025-02-19 09:45:00 — right
- A p(up)=0.477 / leaf up-rate=0.477 (leaf n=39,435)
- B call **down** vs actual **down** (next/t+2 close 1.04511)
- C s4_lo_gap_30m = 0.715338  >  0.244968; lad_g1_5m = 1.97726  >  -0.0280867; s4_hi_gap_30m = -0.462866  ≤  0.239647; lad_50gap_30m = 0.727457  >  -0.928061
- D close−typical = +0.000110 (close>typ)
- E O=1.04540 H=1.04572 L=1.04533 C=1.04569

**10.** 2024-07-15 23:25:00 — right
- A p(up)=0.477 / leaf up-rate=0.477 (leaf n=39,435)
- B call **down** vs actual **down** (next/t+2 close 1.08979)
- C s4_lo_gap_30m = 0.278752  >  0.244968; lad_g1_5m = 0.175887  >  -0.0280867; s4_hi_gap_30m = -0.301663  ≤  0.239647; lad_50gap_30m = -0.170459  >  -0.928061
- D close−typical = +0.000020 (close>typ)
- E O=1.08982 H=1.08987 L=1.08975 C=1.08984

