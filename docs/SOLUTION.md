# Solution notes

## Problem framing

Session-based, multi-objective next-item prediction. There is no user
identity across sessions and no item metadata — only `(aid, ts, type)`
event sequences. Orders carry 60% of the metric but are 2.4% of
events, so every stage (retrieval matrices, negative sampling,
candidate cap) is biased toward cart/order signal without starving
clicks entirely.

## Why two stages

Scoring all 1.86M articles for 1.67M test sessions is 3.1×10¹² pairs.
All top-10 solutions used retrieve-and-rank: co-visitation candidate
generation (high recall, cheap) followed by a GBDT reranker
(high precision, feature-rich). This repo follows that consensus
architecture, sized for a 4-core / 8 GB machine instead of the
high-RAM/GPU nodes the winners used.

## Stage 1 — co-visitation retrieval

Three forward-pair matrices (event distance ≤ 4, weight `1/distance`
× time-decay, normalised by `sqrt(pop_target)`):

| matrix | target | max gap | intuition |
|---|---|---|---|
| click | clicks | 1 day | browsing similarity |
| buy | carts (×1), orders (×2) | 14 days | purchase intent, longer horizon |
| all | any (1/3/5) | 1 day | blended signal |

Seeds are the 25 most recent distinct history aids, weighted by
recency (`0.92^rank`) and boosted if the seed was carted/ordered.
History aids themselves are always candidates (revisit is the single
strongest signal in session recsys), plus a recent-popularity fallback
for cold sessions. Candidates are capped at 150/session by the
metric-weighted heuristic score.

Implementation: pairs are generated with vectorised numpy over memmap
event arrays in 20M-event chunks, popularity-filtered
(source ≥ 3, target ≥ 5 events), partitioned by source aid, and each
partition is merged into a distinct-pair aggregate with `np.unique`
on int64 keys (`x << 21 | y`) before top-20 extraction. This keeps
peak RAM around 1–2 GB on 216M events.

## Stage 2 — LightGBM LambdaRank

One ensemble (3 seeds, jittered `num_leaves`) per objective, trained
on truncated sessions from the last 7 days of train with matrices
built only from earlier events. 29 features: per-matrix aggregate
scores, source counts, heuristic objective scores, history interaction
counts/recency, item popularity (total + recent) and conversion
rates, session context. Negatives are subsampled per objective
(clicks 20% kept, carts 50%, orders 70%) and sessions without a
positive for an objective are dropped for that objective.

Final score is a per-session rank-percentile blend of ranker and
heuristic scores; the blend weight is selected on held-out validation
sessions, never on test.

## Validation

Cutoff = last timestamp − 7 days. Validation matrices/popularity use
only pre-cutoff events; sessions starting after the cutoff are
truncated at a uniform random point, future events are ground truth.
80k sessions are generated (60k ranker training, 20k honest eval).
This mirrors the test construction (next-week sessions truncated
mid-session) and the public radek split the winner used; the winner's
local score was 0.588 vs 0.605 private, so local numbers here are
expected to sit ~0.01–0.02 below a hypothetical private score,
compounded by training matrices on 3 weeks instead of 4.

## Scaling path toward 0.605

In expected-gain order, from the winners' ablations:

1. **More candidates** (150 → 400–1,200/session) with multi-hop
   co-visitation (beam search over neighbour lists). Candidate recall
   is the ceiling for everything downstream.
2. **More matrices** — 3rd place used 20 (different time windows,
   type pairs, session-length buckets); single XGBoost on those
   features already scored 0.601.
3. **Neural session retriever** with top-k hard-negative sampling
   (1st place; later OTTO's production TRON model, +18% CTR in A/B).
4. **More ranker data + features** (~200 features, 9-model ensemble;
   ensemble alone was +0.001 over a single ranker).
5. **Word2Vec/embedding similarity features** as an extra retrieval
   and feature source.

Each step is a config change or an additive module in this codebase;
none requires changing the validation protocol.

## Limitations

- Item-ID-only signals: cold-start articles with no co-visitation
  history rely on the popularity fallback.
- Recall@20 rewards short-term next-action prediction, not diversity,
  margin or inventory — a production system would add business rules.
- Local validation underestimates the private score (3 vs 4 training
  weeks, smaller candidate cap, fewer ranker sessions).
