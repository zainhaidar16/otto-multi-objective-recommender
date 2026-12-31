"""End-to-end smoke test on synthetic sessions (no Kaggle data needed)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from otto_recsys.config import Config, OBJECTIVES  # noqa: E402
from otto_recsys.data import flatten  # noqa: E402
from otto_recsys.evaluate import weighted_recall  # noqa: E402
from otto_recsys.matrices import Matrices, build_all  # noqa: E402
from otto_recsys.predict import predict_submission, validate_submission  # noqa: E402
from otto_recsys.scoring import SessionInput, attach_labels, generate_candidates  # noqa: E402

DAY = 86_400_000


def _write_sessions(path: Path, n: int, seed: int, start_id: int = 0):
    rng = np.random.default_rng(seed)
    with open(path, "w") as fh:
        for i in range(n):
            base = int(rng.integers(0, 40)) * 10  # item cluster
            length = int(rng.integers(3, 25))
            t0 = int(rng.integers(0, 27)) * DAY
            events = []
            for j in range(length):
                aid = base + int(rng.integers(0, 12))
                typ = rng.choice(["clicks", "carts", "orders"],
                                 p=[0.85, 0.10, 0.05])
                events.append({"aid": aid, "ts": t0 + j * 60_000,
                               "type": str(typ)})
            fh.write(json.dumps({"session": start_id + i,
                                 "events": events}) + "\n")


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    root = tmp_path_factory.mktemp("otto")
    (root / "raw").mkdir()
    _write_sessions(root / "raw" / "train.jsonl", 3000, seed=1)
    _write_sessions(root / "raw" / "test.jsonl", 200, seed=2, start_id=100_000)
    c = Config(data_dir=str(root / "raw"), work_dir=str(root / "work"),
               max_aid=500, neighbours_k=10, min_source_count=1,
               min_target_count=1, partitions=2, candidate_cap=50,
               popularity_fallback=10, batch_sessions=100,
               train_sessions=200, eval_sessions=100)
    flatten(root / "raw" / "train.jsonl", Path(c.work_dir) / "train")
    flatten(root / "raw" / "test.jsonl", Path(c.work_dir) / "test")
    return c


def test_matrices_and_candidates(cfg):
    from otto_recsys.data import EventStore
    store = EventStore(Path(cfg.work_dir) / "train")
    assert store.n_sessions == 3000
    build_all(store, cfg, Path(cfg.work_dir) / "matrices_full")
    matrices = Matrices(Path(cfg.work_dir) / "matrices_full")
    sessions = [SessionInput(np.array([1, 2, 3]), np.array([0, 1, 2]),
                             np.array([0, 0, 1], dtype=np.int8))]
    df = generate_candidates(sessions, matrices, cfg)
    assert df.height > 0
    assert set(df["aid"].to_list()) & {1, 2, 3}  # history revisit present
    labelled = attach_labels(df, [{"clicks": {2}, "carts": set(),
                                   "orders": {3}}])
    assert labelled["y_clicks"].sum() == 1
    assert labelled["y_orders"].sum() == 1


def test_metric():
    preds = [{"clicks": [1, 2], "carts": [3], "orders": [4]}]
    gt = [{"clicks": {1, 9}, "carts": {3}, "orders": {5}}]
    score = weighted_recall(preds, gt)
    assert score["clicks"] == 0.5 and score["carts"] == 1.0
    assert score["orders"] == 0.0
    assert abs(score["weighted"] - (0.1 * 0.5 + 0.3 * 1.0)) < 1e-9


def test_submission_format(cfg, tmp_path):
    from otto_recsys.data import EventStore
    test = EventStore(Path(cfg.work_dir) / "test")
    matrices = Matrices(Path(cfg.work_dir) / "matrices_full")
    out = tmp_path / "submission.csv"
    predict_submission(test, matrices, None, cfg, out)
    result = validate_submission(out, test)
    assert result["valid"], result
    assert result["rows"] == 200 * len(OBJECTIVES)
