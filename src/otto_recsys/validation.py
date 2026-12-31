"""Leakage-safe offline validation that mimics the test setup.

Train covers 4 weeks; test sessions come from the following week and
are truncated mid-session, with the future events as ground truth.
We reproduce that inside train: matrices/popularity are built only
from events before ``cutoff = end - valid_days``, and sessions starting
after the cutoff are truncated at a random point.  This is the same
spirit as the public "radek" split the 1st-place solution used, and it
correlates strongly with the leaderboard while never touching test
labels (which do not exist publicly anyway).
"""
from __future__ import annotations

import numpy as np

from .config import DAY_MS, OBJECTIVES, Config
from .data import EventStore
from .scoring import SessionInput


def cutoff_ts(store: EventStore, cfg: Config) -> int:
    return int(store.ts.max()) - cfg.valid_days * DAY_MS


def truncated_sessions(store: EventStore, cfg: Config, n_sessions: int,
                       seed_offset: int = 0):
    """Sample sessions starting after the cutoff, truncated mid-session.

    Returns (inputs, ground_truth, session_ids) where ground_truth[i]
    maps objective -> set of future aids.
    """
    rng = np.random.default_rng(cfg.seed + seed_offset)
    cut = cutoff_ts(store, cfg)
    offsets = np.asarray(store.offsets)
    first_ts = np.asarray(store.ts)[offsets[:-1]]
    lengths = np.diff(offsets)
    eligible = np.where((first_ts >= cut) & (lengths >= 2))[0]
    rng.shuffle(eligible)
    chosen = eligible[:n_sessions]

    inputs, ground_truth, session_ids = [], [], []
    for row in chosen:
        aid, ts, typ = store.session_events(int(row))
        aid, ts, typ = np.asarray(aid), np.asarray(ts), np.asarray(typ)
        split = int(rng.integers(1, len(aid)))  # keep >=1 history event
        inputs.append(SessionInput(aid[:split], ts[:split], typ[:split]))
        gt = {o: set() for o in OBJECTIVES}
        for a, t in zip(aid[split:].tolist(), typ[split:].tolist()):
            gt[OBJECTIVES[t]].add(a)
        ground_truth.append(gt)
        session_ids.append(int(store.session_ids[row]))
    return inputs, ground_truth, session_ids
