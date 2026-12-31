"""Central configuration for the OTTO two-stage recommender.

Every stage reads the same dataclass so a run is fully described by one
JSON file (see ``configs/default.json``).  Defaults are sized for a
4-core / 8 GB machine; raise ``candidate_cap`` / ``train_sessions`` on
Kaggle or a larger node to move closer to the winning 0.605 setup
(~1,200 candidates/session, 9 rankers).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

OBJECTIVES = ("clicks", "carts", "orders")
OBJECTIVE_WEIGHTS = {"clicks": 0.10, "carts": 0.30, "orders": 0.60}
TYPE_TO_ID = {"clicks": 0, "carts": 1, "orders": 2}
ID_TO_TYPE = {v: k for k, v in TYPE_TO_ID.items()}
DAY_MS = 86_400_000


@dataclass
class Config:
    # --- data -----------------------------------------------------------
    data_dir: str = "data/raw"            # train.jsonl[.zip], test.jsonl[.zip]
    work_dir: str = "data/work"           # flattened arrays, matrices, models
    max_aid: int = 1_900_000              # aids are < 2**21, fits pair keys

    # --- co-visitation matrices ----------------------------------------
    neighbours_k: int = 20                # neighbours kept per aid / matrix
    window: int = 4                       # max event distance for a pair
    click_gap_days: float = 1.0           # max time gap, click matrix
    buy_gap_days: float = 14.0            # max time gap, cart/order matrix
    min_source_count: int = 3             # drop ultra-rare sources
    min_target_count: int = 5             # drop ultra-rare targets
    partitions: int = 8                   # source-aid hash partitions (RAM)

    # --- candidate generation ------------------------------------------
    history_aids: int = 25                # distinct recent aids used as seeds
    candidate_cap: int = 150              # candidates kept per session
    popularity_fallback: int = 30         # recent-popular aids always added
    batch_sessions: int = 4_000           # sessions per scoring batch

    # --- validation / ranker training -----------------------------------
    valid_days: int = 7                   # last N days of train = validation
    train_sessions: int = 60_000          # truncated sessions for ranker data
    eval_sessions: int = 20_000           # held-out sessions for honest eval
    seed: int = 42
    # Negative keep-rates per objective (1st-place used .05/.25/.40 on a
    # much larger candidate set; ours are higher because cap is smaller).
    negative_keep: dict = field(
        default_factory=lambda: {"clicks": 0.20, "carts": 0.50, "orders": 0.70}
    )
    lgbm_params: dict = field(
        default_factory=lambda: {
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_eval_at": [20],
            "learning_rate": 0.05,
            "num_leaves": 127,
            "min_data_in_leaf": 100,
            "feature_fraction": 0.85,
            "bagging_fraction": 0.85,
            "bagging_freq": 1,
            "lambda_l2": 5.0,
            "num_threads": 4,
            "verbosity": -1,
        }
    )
    num_boost_round: int = 600
    early_stopping_rounds: int = 60
    ensemble_seeds: int = 3               # rankers averaged per objective
    heuristic_blend: float = 0.15         # weight of heuristic score in final

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: str | Path | None) -> "Config":
        if path is None:
            return cls()
        return cls(**json.loads(Path(path).read_text()))
