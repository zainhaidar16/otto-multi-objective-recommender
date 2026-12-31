"""Test inference: stream 1.67M sessions -> submission.csv.

Output format (official): ``session_type,labels`` with one row per
(session, objective) and exactly 20 space-separated aids per row.
Short candidate lists are padded with recent-popularity aids so every
row is valid even for single-event sessions.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import polars as pl

from .config import OBJECTIVES, Config
from .data import EventStore
from .evaluate import add_rank_blend
from .matrices import Matrices
from .ranker import score_candidates
from .scoring import SessionInput, generate_candidates


def predict_submission(test: EventStore, matrices: Matrices,
                       models: dict | None, cfg: Config,
                       out_csv: str | Path, start_session: int = 0) -> dict:
    """Stream test sessions to CSV; ``start_session`` resumes a partial
    file by appending (runtime restarts killed two predict runs)."""
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    popular = {o: matrices.top_popular(o, 50).tolist() for o in OBJECTIVES}
    rows = 0
    mode = "a" if start_session else "w"
    with open(out_csv, mode, newline="") as fh:
        writer = csv.writer(fh)
        if not start_session:
            writer.writerow(["session_type", "labels"])
        for start in range(start_session, test.n_sessions,
                           cfg.batch_sessions):
            end = min(start + cfg.batch_sessions, test.n_sessions)
            sessions = []
            for row in range(start, end):
                aid, ts, typ = test.session_events(row)
                sessions.append(SessionInput(np.asarray(aid),
                                             np.asarray(ts),
                                             np.asarray(typ)))
            df = generate_candidates(sessions, matrices, cfg)
            if models is not None:
                df = score_candidates(models, df)
                for obj in OBJECTIVES:
                    df = add_rank_blend(df, obj, f"ranker_{obj}",
                                        cfg.heuristic_blend)
                score_cols = {o: f"final_{o}" for o in OBJECTIVES}
            else:  # heuristic-only fallback
                score_cols = {o: f"h_{o}" for o in OBJECTIVES}
            top = {o: {} for o in OBJECTIVES}
            for obj, col in score_cols.items():
                t = (df.sort(["sess", col], descending=[False, True])
                       .group_by("sess", maintain_order=True).head(20)
                       .group_by("sess", maintain_order=True)
                       .agg(pl.col("aid")))
                for sess, aids in t.iter_rows():
                    top[obj][int(sess)] = [int(a) for a in aids]
            for i in range(end - start):
                session_id = int(test.session_ids[start + i])
                for obj in OBJECTIVES:
                    labels = top[obj].get(i, [])
                    if len(labels) < 20:  # pad with popularity, no dupes
                        seen = set(labels)
                        labels += [a for a in popular[obj]
                                   if a not in seen][:20 - len(labels)]
                    writer.writerow([f"{session_id}_{obj}",
                                     " ".join(map(str, labels[:20]))])
                    rows += 1
            print(f"predicted {end:,}/{test.n_sessions:,} sessions",
                  flush=True)
    return {"rows": rows, "sessions": int(test.n_sessions),
            "path": str(out_csv)}


def validate_submission(path: str | Path, test: EventStore) -> dict:
    """Check row count, session coverage, 20 unique labels per row."""
    expected = {f"{int(s)}_{o}" for s in test.session_ids
                for o in OBJECTIVES}
    seen = set()
    bad = 0
    with open(path) as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == ["session_type", "labels"], \
            reader.fieldnames
        for row in reader:
            seen.add(row["session_type"])
            labels = row["labels"].split()
            if len(labels) != 20 or len(set(labels)) != 20:
                bad += 1
    return {"rows": len(seen), "expected_rows": len(expected),
            "missing": len(expected - seen), "extra": len(seen - expected),
            "bad_label_rows": bad,
            "valid": seen == expected and bad == 0}
