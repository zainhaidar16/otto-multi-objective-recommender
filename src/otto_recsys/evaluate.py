"""Official metric: weighted micro Recall@20.

Score = 0.10 * R@20(clicks) + 0.30 * R@20(carts) + 0.60 * R@20(orders)
where each R@20 is micro-averaged: total hits in top-20 divided by
sum over sessions of min(20, |ground truth|).
"""
from __future__ import annotations

import numpy as np
import polars as pl

from .config import OBJECTIVE_WEIGHTS, OBJECTIVES


def weighted_recall(predictions: list[dict[str, list[int]]],
                    ground_truth: list[dict[str, set[int]]],
                    k: int = 20) -> dict:
    out = {}
    for obj in OBJECTIVES:
        hits = denom = 0
        for pred, gt in zip(predictions, ground_truth):
            truth = gt[obj]
            if not truth:
                continue
            hits += len(set(pred[obj][:k]) & truth)
            denom += min(k, len(truth))
        out[obj] = hits / denom if denom else 0.0
    out["weighted"] = sum(OBJECTIVE_WEIGHTS[o] * out[o] for o in OBJECTIVES)
    return out


def predictions_from_scores(df: pl.DataFrame,
                            score_cols: dict[str, str],
                            n_sessions: int, k: int = 20
                            ) -> list[dict[str, list[int]]]:
    """Top-k aids per session/objective from candidate score columns."""
    preds: list[dict[str, list[int]]] = [
        {o: [] for o in OBJECTIVES} for _ in range(n_sessions)]
    for obj, col in score_cols.items():
        top = (df.sort(["sess", col], descending=[False, True])
                 .group_by("sess", maintain_order=True).head(k))
        for sess, aids in top.group_by("sess", maintain_order=True).agg(
                pl.col("aid")).iter_rows():
            preds[int(sess)][obj] = [int(a) for a in aids]
    return preds


def candidate_recall(df: pl.DataFrame,
                     ground_truth: list[dict[str, set[int]]]) -> dict:
    """Fraction of ground truth present anywhere in the candidate set."""
    cand: dict[int, set[int]] = {}
    for sess, aids in df.group_by("sess").agg(pl.col("aid")).iter_rows():
        cand[int(sess)] = set(int(a) for a in aids)
    out = {}
    for obj in OBJECTIVES:
        hits = denom = 0
        for i, gt in enumerate(ground_truth):
            truth = gt[obj]
            hits += len(cand.get(i, set()) & truth)
            denom += min(20, len(truth))
        out[obj] = hits / denom if denom else 0.0
    out["weighted"] = sum(OBJECTIVE_WEIGHTS[o] * out[o] for o in OBJECTIVES)
    return out


def add_rank_blend(df: pl.DataFrame, objective: str,
                   ranker_col: str, blend: float) -> pl.DataFrame:
    """final = (1-blend)*rank_pct(ranker) + blend*rank_pct(heuristic)."""
    def pct(col: str):
        return (pl.col(col).rank("average").over("sess")
                / pl.len().over("sess"))
    return df.with_columns(
        ((1 - blend) * pct(ranker_col) + blend * pct(f"h_{objective}"))
        .alias(f"final_{objective}"))
