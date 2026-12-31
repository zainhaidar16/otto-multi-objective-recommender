# Results

## Competition status

OTTO – Multi-Objective Recommender System closed on 1 Feb 2023
(private winner mrkmakr, **0.60503**; winner's local validation
≈ **0.588**). The historical leaderboard cannot be entered any more;
only a Kaggle late submission can score a new file. No leaderboard
rank is claimed here.

## Local validation

Leakage-safe split: co-visitation matrices and popularity are built
only from events before the cutoff (max train timestamp − 7 days).
Validation sessions start after the cutoff, are truncated at a random
point, and the remaining events are ground truth. Metric is the
official weighted micro Recall@20:
`0.10·R_clicks + 0.30·R_carts + 0.60·R_orders`, evaluated on
15,000 held-out sessions (same split for every version below).

Note: validation histories are shorter than test histories (last-week
sessions are censored by the end of the train period), so local scores
are not directly comparable to the private leaderboard.

## Measured versions

| Version | Change | Candidate recall (weighted) | Local weighted Recall@20 |
|---|---|---:|---:|
| V1 | neighbours 20, cap 120, 40k train sessions, 29 features | 0.524 | 0.5039 |
| V2 | neighbour scoring `agg/√pop` (was `log1p(agg)/√pop`), window 8, cap 250 per-objective union | 0.602 | 0.5441 |
| V3 | neighbours 50, cap 500, 80k train sessions, 42 features (ranks/ratios/transforms) | 0.637 | **0.5468** |

V3 per objective: clicks **0.338**, carts **0.420**, orders **0.645**.
Heuristic-only baseline on the same split: 0.379. Best heuristic
blend weight for V3 was 0.0 (pure ranker).

Inference ablation (same eval split): candidate cap 150 with the
single best seed per objective scores 0.5468, identical to cap 500
with 3-seed ensembles, so the submission was generated with the fast
configuration (`configs/predict-fast.json`).

## Submission file

Generated from full-train matrices (neighbours 50) and the V3 rankers:

- `submission.csv`: 5,015,409 data rows (1,671,803 sessions × 3
  objectives), exactly 20 unique labels per row, no missing or extra
  session-objective rows (validated programmatically).
- `submission.zip`: 267 MB, for Kaggle upload.
- Kaggle late-submission score: pending upload.

## Hardware / runtime notes

Reference run: 4 CPU, ~8 GB RAM, no GPU. Two engineering fixes matter
at this scale: partition aggregates are spilled to disk while building
co-visitation matrices (holding 200M+ distinct pairs in RAM OOM-kills
the build), and neighbour tables are loaded into RAM for inference
(memory-mapped fancy indexing was ~20× slower in profiling).
Prediction is resumable by session offset.
