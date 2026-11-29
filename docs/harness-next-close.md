# Harness — next close (the goal)

Two scored heads. Direction only. Predict right after a 5m bar closes.
180 columns, fold_60_20, logistic C=1, seed 0, train-only scaler. Sealed unscored.
No new columns. Typical-price labels stay in the repo as **reference only**.

## How to run

```
pytest tests/test_harness_next_close.py -q
python -m holygrail.harness_next_close
```

Needs `data/processed_round2/X_180.parquet` and the EURUSD 1m CSV.

## Current val

| Head | Label | Purge | Embargo | n | 180 | Majority | Persist sign(close_t − close_{t−1}) | Placebo |
|---|---|---|---|---|---|---|---|---|
| 5 minutes | `y_5m_nextclose_vs_close` | 5m | 5m | 63,665 | **50.92%** | 50.31% | 49.77% | 49.67% |
| 10 minutes | `y_5m_close2_vs_close` | 10m | 10m | 64,311 | **51.12%** | 50.70% | 49.69% | 49.93% |

Ties dropped (val): 5m 2,132, 10m 1,486.

## Not the goal

- `y_5m_dir`, `y_5m_nextclose_vs_typ`, `y_5m_close2_vs_typ` — typical-price labels. Reference only. Do not score them as the primary result.
- Sealed newest 20%. Do not open it.
- PR #1. Do not touch it.
- New feature columns. Do not add them.

## TypeSafe skill (not a feature source)

TypeSafe is installed at `.agents/skills/typesafe-ai`.
It answers typed questions about text, images, and app state (Jev / System One).
Our harness is numeric OHLC. Code already has the decision table.
Do not wire TypeSafe/Jev into the 5m/10m close model.
It is for later language/state judgments, not a next-close feature source.

