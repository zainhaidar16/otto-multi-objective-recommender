"""Co-visitation matrices — the retrieval backbone of every top solution.

Three matrices are built, each mapping an aid to its top-K neighbours:

===========  ============================================  ==============
matrix       pair definition                               target weight
===========  ============================================  ==============
``click``    aid_x -> aid_y, y clicked within 1 day        1
``buy``      aid_x -> aid_y, y carted/ordered within 14 d  cart 1, order 2
``all``      aid_x -> aid_y, any type within 1 day         1 / 3 / 5
===========  ============================================  ==============

Pairs are forward in time, at event distance 1..``window``, weighted by
``1/distance`` and a time-decay, then normalised by ``sqrt(pop_y)`` so
globally popular items do not swamp every neighbour list.

Memory strategy (full train = 216M events, ~600M raw pairs): events are
scanned in 20M chunks with vectorised numpy; pairs are popularity-
filtered, split into ``partitions`` by source aid, and each partition's
buffer is periodically merged into a distinct-pair aggregate with
``np.unique`` on an int64 pair key (``x << 21 | y``).  Peak RAM stays
around 1-2 GB on a 4-core / 8 GB machine.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import DAY_MS, Config
from .data import EventStore, item_popularity

MATRIX_NAMES = ("click", "buy", "all")
_TARGET_W = {  # target-type weights per matrix; 0 = pair not counted
    "click": np.array([1.0, 0.0, 0.0], dtype=np.float32),
    "buy": np.array([0.0, 1.0, 2.0], dtype=np.float32),
    "all": np.array([1.0, 3.0, 5.0], dtype=np.float32),
}
_CHUNK = 10_000_000
_FLUSH_PAIRS = 4_000_000


def _merge(agg_key, agg_w, key, weight):
    """Merge pair arrays into a distinct-pair aggregate."""
    if agg_key is not None:
        key = np.concatenate([agg_key, key])
        weight = np.concatenate([agg_w, weight])
    uniq, inverse = np.unique(key, return_inverse=True)
    return uniq, np.bincount(inverse, weights=weight).astype(np.float32)


def build_matrix(store: EventStore, cfg: Config, matrix: str,
                 popularity: np.ndarray, out_dir: Path,
                 ts_to: int | None = None) -> None:
    gap_ms = int((cfg.buy_gap_days if matrix == "buy"
                  else cfg.click_gap_days) * DAY_MS)
    pop_total = popularity.sum(axis=1).astype(np.int64)
    target_w = _TARGET_W[matrix]
    offsets = np.asarray(store.offsets)

    # Partition aggregates are spilled to disk chunk files: holding all
    # partitions in RAM at once (200M+ distinct pairs) OOM-killed the
    # full-matrix build on an 8 GB machine.  Only one partition's
    # aggregate is materialised at a time, during top-K extraction.
    out_dir.mkdir(parents=True, exist_ok=True)
    spill: list[list[Path]] = [[] for _ in range(cfg.partitions)]
    buf_key: list[list] = [[] for _ in range(cfg.partitions)]
    buf_w: list[list] = [[] for _ in range(cfg.partitions)]
    buf_n = np.zeros(cfg.partitions, dtype=np.int64)

    def flush(p: int):
        if buf_key[p]:
            uniq, agg = _merge(None, None, np.concatenate(buf_key[p]),
                               np.concatenate(buf_w[p]))
            path = out_dir / f".spill_{matrix}_{p}_{len(spill[p])}.npz"
            np.savez(path, key=uniq, agg=agg)
            spill[p].append(path)
            buf_key[p], buf_w[p], buf_n[p] = [], [], 0

    for start in range(0, store.n_events, _CHUNK):
        end = min(start + _CHUNK, store.n_events)
        lo = max(0, start - cfg.window)
        aid = np.asarray(store.aid[lo:end])
        ts = np.asarray(store.ts[lo:end])
        typ = np.asarray(store.typ[lo:end])
        # session row per event in this slice
        first_sess = int(np.searchsorted(offsets, lo, side="right") - 1)
        last_sess = int(np.searchsorted(offsets, end - 1, side="right") - 1)
        sess = np.repeat(
            np.arange(first_sess, last_sess + 1, dtype=np.int64),
            np.diff(np.clip(offsets[first_sess:last_sess + 2], lo, end)))
        for d in range(1, cfg.window + 1):
            x, y = aid[:-d], aid[d:]
            gap = ts[d:] - ts[:-d]
            w = target_w[typ[d:]]
            keep = (sess[:-d] == sess[d:]) & (x != y) & (w > 0) & \
                   (gap >= 0) & (gap <= gap_ms)
            # only pairs whose target event is in [start, end): no dupes
            keep[: max(0, start - lo - d)] = False
            if ts_to is not None:
                keep &= ts[d:] < ts_to
            if not keep.any():
                continue
            xk, yk = x[keep].astype(np.int64), y[keep].astype(np.int64)
            pop_keep = (pop_total[xk] >= cfg.min_source_count) & \
                       (pop_total[yk] >= cfg.min_target_count)
            if not pop_keep.any():
                continue
            xk, yk = xk[pop_keep], yk[pop_keep]
            decay = np.exp(-gap[keep][pop_keep] / (gap_ms / 3.0))
            weight = ((w[keep][pop_keep] / d) *
                      (0.5 + 0.5 * decay)).astype(np.float32)
            key = (xk << 21) | yk
            part = (xk % cfg.partitions)
            order = np.argsort(part, kind="stable")
            key, weight, part = key[order], weight[order], part[order]
            bounds = np.searchsorted(part, np.arange(cfg.partitions + 1))
            for p in range(cfg.partitions):
                s, e = bounds[p], bounds[p + 1]
                if e > s:
                    buf_key[p].append(key[s:e])
                    buf_w[p].append(weight[s:e])
                    buf_n[p] += e - s
                    if buf_n[p] >= _FLUSH_PAIRS:
                        flush(p)
        print(f"  {matrix}: scanned {end:,}/{store.n_events:,} events",
              flush=True)

    neighbours = np.full((cfg.max_aid + 1, cfg.neighbours_k), -1,
                         dtype=np.int32)
    scores = np.zeros((cfg.max_aid + 1, cfg.neighbours_k), dtype=np.float32)
    for p in range(cfg.partitions):
        flush(p)
        if not spill[p]:
            continue
        uniq = agg = None
        for path in spill[p]:
            with np.load(path) as z:
                uniq, agg = _merge(uniq, agg, z["key"], z["agg"])
            path.unlink()
        x = (uniq >> 21).astype(np.int64)
        y = (uniq & ((1 << 21) - 1)).astype(np.int64)
        score = agg / np.sqrt(pop_total[y].astype(np.float32))
        order = np.lexsort((-score, x))  # source asc, score desc
        x, y, score = x[order], y[order], score[order]
        starts = np.where(np.r_[True, x[1:] != x[:-1]])[0]
        rank = np.arange(len(x)) - np.repeat(starts, np.diff(
            np.r_[starts, len(x)]))
        keep = rank < cfg.neighbours_k
        neighbours[x[keep], rank[keep]] = y[keep].astype(np.int32)
        scores[x[keep], rank[keep]] = score[keep]
        print(f"  {matrix} partition {p + 1}/{cfg.partitions}: "
              f"{len(uniq):,} distinct pairs", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"{matrix}_neighbours.npy", neighbours)
    np.save(out_dir / f"{matrix}_scores.npy", scores)


def build_all(store: EventStore, cfg: Config, out_dir: str | Path,
              ts_to: int | None = None) -> dict:
    """Build popularity table + all three matrices into ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pop = item_popularity(store, cfg.max_aid, ts_to=ts_to)
    np.save(out / "popularity.npy", pop)
    end = ts_to if ts_to is not None else int(store.ts.max()) + 1
    recent = item_popularity(store, cfg.max_aid,
                             ts_from=end - 7 * DAY_MS, ts_to=end)
    np.save(out / "popularity_recent.npy", recent)
    for matrix in MATRIX_NAMES:
        print(f"building {matrix} matrix ...", flush=True)
        build_matrix(store, cfg, matrix, pop, out, ts_to=ts_to)
    meta = {"ts_to": ts_to, "neighbours_k": cfg.neighbours_k,
            "window": cfg.window}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


class Matrices:
    """Loaded neighbour tables + popularity, held in RAM.

    Memory-mapping was ~20x slower for candidate generation: numpy
    memmap fancy-indexing of 10k+ seed rows per batch dominates the
    whole pipeline (36s of a 38s batch in profiling).  The tables are
    ~2.3 GB at neighbours_k=50, which fits the target machine.
    """

    def __init__(self, directory: str | Path):
        d = Path(directory)
        self.neighbours = {m: np.load(d / f"{m}_neighbours.npy")
                           for m in MATRIX_NAMES}
        self.scores = {m: np.load(d / f"{m}_scores.npy")
                       for m in MATRIX_NAMES}
        self.popularity = np.load(d / "popularity.npy")
        self.popularity_recent = np.load(d / "popularity_recent.npy")

    def top_popular(self, objective: str, n: int) -> np.ndarray:
        from .config import TYPE_TO_ID
        col = np.asarray(self.popularity_recent[:, TYPE_TO_ID[objective]])
        return np.argpartition(-col, n)[:n].astype(np.int32)
