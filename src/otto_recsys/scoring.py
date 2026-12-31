"""Candidate generation + feature engineering (stage 1 -> stage 2).

For a batch of sessions we expand the recent distinct history aids
("seeds") through the three co-visitation matrices, add the history aids
themselves (revisit signal — every top solution uses it) and a recent-
popularity fallback, aggregate scores per (session, candidate) with
Polars, then attach session / item / history features for the ranker.

The same code path serves ranker training (truncated validation
sessions), offline evaluation and test inference, so there is no
train/serve skew.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from .config import OBJECTIVES, Config
from .matrices import MATRIX_NAMES, Matrices

FEATURES = [
    # co-visitation aggregate scores
    "s_click", "s_buy", "s_all", "s_hist", "s_pop",
    "max_src_w", "n_sources",
    # heuristic objective scores (also the no-ranker baseline)
    "h_clicks", "h_carts", "h_orders",
    # candidate in session history?
    "in_hist", "hist_clicks", "hist_carts", "hist_orders",
    "hist_recency", "hist_last_type",
    # item popularity / conversion
    "pop_clicks", "pop_carts", "pop_orders",
    "popr_clicks", "popr_carts", "popr_orders",
    "cart_rate", "order_rate",
    # session context
    "sess_len", "sess_distinct", "sess_clicks", "sess_carts",
    "sess_orders", "sess_duration_h",
    # v3: ranks among all generated candidates + score transforms
    "rank_h_clicks", "rank_h_carts", "rank_h_orders",
    "log_s_click", "log_s_buy", "log_s_all",
    "ratio_buy_click", "ratio_all_click",
    "hist_total", "pop_total", "pop_recent_share",
    "sources_per_seed",
]

# heuristic blend of matrix scores per objective (baseline + ranker input)
_HEURISTIC = {  # objective: (click, buy, all, hist, pop)
    "clicks": (2.0, 0.3, 0.5, 1.2, 0.05),
    "carts": (0.8, 2.0, 0.8, 1.8, 0.05),
    "orders": (0.5, 2.5, 0.8, 2.2, 0.05),
}


@dataclass
class SessionInput:
    aids: np.ndarray   # history aids, chronological
    ts: np.ndarray     # history timestamps (ms)
    typ: np.ndarray    # history types 0/1/2


def _seed_arrays(sessions: list[SessionInput], cfg: Config):
    """Distinct recent seed aids per session with recency/type weights."""
    sess_idx, seed_aid, seed_w = [], [], []
    hist_rows = []  # (sess, aid, clicks, carts, orders, recency, last_type)
    sess_feats = []
    for i, s in enumerate(sessions):
        aids, typ, ts = s.aids, s.typ, s.ts
        # last occurrence position per aid
        last_pos: dict[int, int] = {}
        counts: dict[int, list[int]] = {}
        for pos, (a, t) in enumerate(zip(aids.tolist(), typ.tolist())):
            last_pos[a] = pos
            counts.setdefault(a, [0, 0, 0])[t] += 1
        ordered = sorted(last_pos.items(), key=lambda kv: kv[1])
        n = len(aids)
        for a, pos in ordered:
            c = counts[a]
            hist_rows.append((i, a, c[0], c[1], c[2],
                              (pos + 1) / max(n, 1), int(typ[pos])))
        for rank_from_end, (a, pos) in enumerate(
                reversed(ordered[-cfg.history_aids:])):
            c = counts[a]
            w = (0.92 ** rank_from_end) * (1.0 + 0.6 * min(c[1], 2)
                                           + 1.0 * min(c[2], 2))
            sess_idx.append(i)
            seed_aid.append(a)
            seed_w.append(w)
        sess_feats.append((
            n, len(ordered), int((typ == 0).sum()), int((typ == 1).sum()),
            int((typ == 2).sum()),
            float((ts[-1] - ts[0]) / 3_600_000) if n > 1 else 0.0))
    return (np.asarray(sess_idx, dtype=np.int32),
            np.asarray(seed_aid, dtype=np.int64),
            np.asarray(seed_w, dtype=np.float32),
            hist_rows, sess_feats)


def generate_candidates(sessions: list[SessionInput], matrices: Matrices,
                        cfg: Config) -> pl.DataFrame:
    """Top-``candidate_cap`` candidates per session with ranker features."""
    sess_idx, seed_aid, seed_w, hist_rows, sess_feats = \
        _seed_arrays(sessions, cfg)
    frames = []
    for matrix in MATRIX_NAMES:
        neigh = np.asarray(matrices.neighbours[matrix][seed_aid])
        score = np.asarray(matrices.scores[matrix][seed_aid],
                           dtype=np.float32) * seed_w[:, None]
        mask = neigh >= 0
        frames.append(pl.DataFrame({
            "sess": np.repeat(sess_idx, neigh.shape[1])[mask.ravel()],
            "aid": neigh.ravel()[mask.ravel()].astype(np.int32),
            f"s_{matrix}": score.ravel()[mask.ravel()],
            "src_w": np.repeat(seed_w, neigh.shape[1])[mask.ravel()],
        }))
    # history revisit + popularity fallback rows
    hist_df = pl.DataFrame(
        hist_rows,
        schema=["sess", "aid", "hist_clicks", "hist_carts", "hist_orders",
                "hist_recency", "hist_last_type"], orient="row",
    ).with_columns(pl.col("sess").cast(pl.Int32),
                   pl.col("aid").cast(pl.Int32))
    frames.append(hist_df.select(
        "sess", "aid",
        (1.0 + 0.5 * pl.col("hist_carts") + pl.col("hist_orders"))
        .cast(pl.Float32).alias("s_hist")))
    pop_aids = np.unique(np.concatenate(
        [matrices.top_popular(o, cfg.popularity_fallback)
         for o in OBJECTIVES]))
    frames.append(pl.DataFrame({
        "sess": np.repeat(np.arange(len(sessions), dtype=np.int32),
                          len(pop_aids)),
        "aid": np.tile(pop_aids, len(sessions)),
        "s_pop": np.ones(len(sessions) * len(pop_aids), dtype=np.float32),
    }))

    df = pl.concat(frames, how="diagonal")
    for col in ("s_click", "s_buy", "s_all", "s_hist", "s_pop", "src_w"):
        if col not in df.columns:
            df = df.with_columns(pl.lit(0.0, dtype=pl.Float32).alias(col))
        else:
            df = df.with_columns(pl.col(col).fill_null(0.0).cast(pl.Float32))
    df = df.group_by(["sess", "aid"]).agg(
        pl.col("s_click").sum(), pl.col("s_buy").sum(),
        pl.col("s_all").sum(), pl.col("s_hist").sum(),
        pl.col("s_pop").sum(), pl.col("src_w").max().alias("max_src_w"),
        (pl.col("src_w") > 0).sum().cast(pl.Float32).alias("n_sources"),
    )
    # heuristic objective scores
    for obj, (wc, wb, wa, wh, wp) in _HEURISTIC.items():
        df = df.with_columns(
            (wc * pl.col("s_click") + wb * pl.col("s_buy")
             + wa * pl.col("s_all") + wh * pl.col("s_hist")
             + wp * pl.col("s_pop")).cast(pl.Float32).alias(f"h_{obj}"))
    df = df.with_columns(
        (0.1 * pl.col("h_clicks") + 0.3 * pl.col("h_carts")
         + 0.6 * pl.col("h_orders")).alias("_h_weighted"),
        pl.col("h_clicks").rank("ordinal", descending=True).over("sess")
          .cast(pl.Float32).alias("rank_h_clicks"),
        pl.col("h_carts").rank("ordinal", descending=True).over("sess")
          .cast(pl.Float32).alias("rank_h_carts"),
        pl.col("h_orders").rank("ordinal", descending=True).over("sess")
          .cast(pl.Float32).alias("rank_h_orders"),
        pl.col("s_click").log1p().cast(pl.Float32).alias("log_s_click"),
        pl.col("s_buy").log1p().cast(pl.Float32).alias("log_s_buy"),
        pl.col("s_all").log1p().cast(pl.Float32).alias("log_s_all"),
        (pl.col("s_buy") / (pl.col("s_click") + 0.01))
          .cast(pl.Float32).alias("ratio_buy_click"),
        (pl.col("s_all") / (pl.col("s_click") + 0.01))
          .cast(pl.Float32).alias("ratio_all_click"),
    )
    # Keep the union of per-objective top lists (plus every history aid):
    # capping by the metric-weighted score alone crowds out click
    # candidates, because orders dominate the weighted blend.
    keep_frames = []
    for col in ("_h_weighted", "h_clicks", "h_carts", "h_orders"):
        cap = cfg.candidate_cap if col == "_h_weighted" \
            else max(40, cfg.candidate_cap // 2)
        keep_frames.append(
            df.sort(["sess", col], descending=[False, True])
              .group_by("sess", maintain_order=True).head(cap)
              .select("sess", "aid"))
    keep_frames.append(df.filter(pl.col("s_hist") > 0).select("sess", "aid"))
    keep_keys = pl.concat(keep_frames).unique()
    df = df.join(keep_keys, on=["sess", "aid"], how="semi") \
           .drop("_h_weighted")

    # history features
    df = df.join(hist_df, on=["sess", "aid"], how="left").with_columns(
        pl.col("hist_clicks").is_not_null().cast(pl.Float32).alias("in_hist"),
        pl.col("hist_clicks").fill_null(0).cast(pl.Float32),
        pl.col("hist_carts").fill_null(0).cast(pl.Float32),
        pl.col("hist_orders").fill_null(0).cast(pl.Float32),
        pl.col("hist_recency").fill_null(0.0).cast(pl.Float32),
        pl.col("hist_last_type").fill_null(-1).cast(pl.Float32),
        (pl.col("hist_clicks").fill_null(0) + pl.col("hist_carts").fill_null(0)
         + pl.col("hist_orders").fill_null(0)).cast(pl.Float32)
          .alias("hist_total"),
    )
    # item popularity features (numpy lookup by aid)
    aid = df["aid"].to_numpy().astype(np.int64)
    pop = np.asarray(matrices.popularity[aid], dtype=np.float32)
    popr = np.asarray(matrices.popularity_recent[aid], dtype=np.float32)
    df = df.with_columns(
        pl.Series("pop_clicks", np.log1p(pop[:, 0])),
        pl.Series("pop_carts", np.log1p(pop[:, 1])),
        pl.Series("pop_orders", np.log1p(pop[:, 2])),
        pl.Series("popr_clicks", np.log1p(popr[:, 0])),
        pl.Series("popr_carts", np.log1p(popr[:, 1])),
        pl.Series("popr_orders", np.log1p(popr[:, 2])),
        pl.Series("cart_rate", pop[:, 1] / (pop[:, 0] + 10.0)),
        pl.Series("order_rate", pop[:, 2] / (pop[:, 1] + 10.0)),
        pl.Series("pop_total", np.log1p(pop.sum(axis=1))),
        pl.Series("pop_recent_share",
                  popr.sum(axis=1) / (pop.sum(axis=1) + 10.0)),
    )
    # session features
    sf = np.asarray(sess_feats, dtype=np.float32)
    sess = df["sess"].to_numpy()
    for j, name in enumerate(["sess_len", "sess_distinct", "sess_clicks",
                              "sess_carts", "sess_orders",
                              "sess_duration_h"]):
        df = df.with_columns(pl.Series(name, sf[sess, j]))
    df = df.with_columns(
        (pl.col("n_sources") / pl.col("sess_distinct").clip(1))
        .cast(pl.Float32).alias("sources_per_seed"))
    return df.sort(["sess", "h_orders"], descending=[False, True])


def attach_labels(df: pl.DataFrame,
                  ground_truth: list[dict[str, set[int]]]) -> pl.DataFrame:
    """Add y_clicks/y_carts/y_orders from per-session future aid sets."""
    rows = []
    for i, gt in enumerate(ground_truth):
        aids = set().union(*gt.values()) if gt else set()
        for a in aids:
            rows.append((i, a, int(a in gt["clicks"]),
                         int(a in gt["carts"]), int(a in gt["orders"])))
    if not rows:
        return df.with_columns(
            [pl.lit(0, dtype=pl.Int8).alias(f"y_{o}") for o in OBJECTIVES])
    gt_df = pl.DataFrame(
        rows, schema=["sess", "aid", "y_clicks", "y_carts", "y_orders"],
        orient="row").with_columns(pl.col("sess").cast(pl.Int32),
                                   pl.col("aid").cast(pl.Int32))
    return df.join(gt_df, on=["sess", "aid"], how="left").with_columns(
        [pl.col(f"y_{o}").fill_null(0).cast(pl.Int8) for o in OBJECTIVES])
