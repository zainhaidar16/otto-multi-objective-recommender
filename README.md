# OTTO — Multi-Objective Recommender System

Two-stage session recommender for the Kaggle
[OTTO – Multi-Objective Recommender System](https://www.kaggle.com/competitions/otto-recommender-system)
competition: predict the top-20 articles a session will **click**,
**add to cart** and **order**, scored by weighted micro Recall@20
(`0.10·clicks + 0.30·carts + 0.60·orders`).

**Data:** 12,899,779 train sessions · 216,716,096 events ·
1,855,603 articles · 1,671,803 test sessions.
**Reference points:** 1st place (mrkmakr) scored **0.605** private /
0.588 local validation; 3rd place single-XGBoost scored 0.601.
The competition closed in February 2023, so this repo targets the
winning score on a leakage-safe local validation split and produces a
format-valid `submission.csv` for all 5,015,409 session-objective rows.

## Architecture

```
session history ─► seeds (25 recent distinct aids, recency/type weighted)
                ─► 3 co-visitation matrices (click / buy / all, top-20
                   neighbours per aid, popularity-damped)
                ─► + history revisit + recent-popularity fallback
                ─► ~150 candidates/session, 29 features
                ─► LightGBM LambdaRank ensemble per objective (3 seeds)
                ─► rank-blend with heuristic score ─► top 20 per objective
```

Design choices that matter at this scale:

- **Streaming everywhere.** The 10.5 GB train JSONL is flattened once
  into typed memmap arrays; matrices are built in 20M-event chunks,
  partitioned by source aid, with periodic distinct-pair merges.
  Peak RAM ≈ 1–2 GB — the full pipeline runs on 4 cores / 8 GB.
- **Objective-specific retrieval.** Separate click (1-day gap) and
  buy (14-day gap, cart/order targets) co-visitation matrices, because
  orders are 60% of the score but only 2.4% of events.
- **Leakage-safe validation.** Matrices for validation use only events
  before the last-7-days cutoff; validation sessions start after the
  cutoff and are truncated mid-session, mimicking the test setup
  (same spirit as the public radek split used by the winner).
- **One code path** for training-data generation, evaluation and test
  inference — no train/serve skew.

## Results

See [RESULTS.md](RESULTS.md) for the measured local-validation scores,
candidate recall, ablations and the exact run configuration.

## Quick start

```bash
make setup                                   # install dependencies
python scripts/download_data.py --source kaggle   # or --source hf
make all                                     # prepare→train→predict
make test                                    # synthetic end-to-end tests
```

Or stage by stage: `prepare`, `valid-matrices`, `validation-data`,
`train`, `full-matrices`, `predict` (see `Makefile`).
All hyper-parameters live in `configs/default.json`
(`python -m otto_recsys.cli --config configs/default.json all`).

Scaling toward the winning setup: raise `candidate_cap` to 400–1,200,
`train_sessions` to 300k+, `ensemble_seeds` to 9 and add a neural
session retriever — see [docs/SOLUTION.md](docs/SOLUTION.md).

## Repository layout

```
src/otto_recsys/
  config.py      one dataclass describing a full run
  data.py        streaming JSONL -> memmap event store
  matrices.py    co-visitation matrices (chunked, partitioned)
  scoring.py     candidate generation + 29 ranker features
  validation.py  leakage-safe truncated-session split
  ranker.py      LightGBM LambdaRank ensembles per objective
  evaluate.py    official weighted Recall@20 + candidate recall
  predict.py     test inference + submission validation
  cli.py         prepare / matrices / validation-data / train / predict / all
scripts/download_data.py
tests/test_pipeline.py   synthetic end-to-end tests (no Kaggle data needed)
docs/SOLUTION.md         method, ablations, scaling path to 0.605
RESULTS.md               measured scores from the reference run
```

## Data licence & attribution

Dataset © OTTO, released CC BY 4.0
([otto-de/recsys-dataset](https://github.com/otto-de/recsys-dataset)).
Data files are **not** redistributed in this repository.
Code is MIT-licensed (see `LICENSE`).
