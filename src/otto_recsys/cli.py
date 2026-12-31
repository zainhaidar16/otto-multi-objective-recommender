"""Command-line pipeline: prepare -> matrices -> train -> predict.

Examples
--------
    python -m otto_recsys.cli prepare
    python -m otto_recsys.cli matrices --which valid
    python -m otto_recsys.cli validation-data
    python -m otto_recsys.cli train
    python -m otto_recsys.cli matrices --which full
    python -m otto_recsys.cli predict
    python -m otto_recsys.cli all          # everything, in order
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from .config import OBJECTIVES, Config
from .data import EventStore, find_file, flatten
from .evaluate import (add_rank_blend, candidate_recall,
                       predictions_from_scores, weighted_recall)
from .matrices import Matrices, build_all
from .predict import predict_submission, validate_submission
from .ranker import load_rankers, score_candidates, train_rankers
from .scoring import attach_labels, generate_candidates
from .validation import cutoff_ts, truncated_sessions


def _store(cfg: Config, split: str) -> EventStore:
    return EventStore(Path(cfg.work_dir) / split)


def cmd_prepare(cfg: Config, args) -> None:
    for split in ("train", "test"):
        src = find_file(cfg.data_dir, split)
        print(f"flattening {src} ...", flush=True)
        store = flatten(src, Path(cfg.work_dir) / split,
                        max_sessions=args.max_sessions)
        print(split, json.dumps(store.stats(), indent=2))


def cmd_matrices(cfg: Config, args) -> None:
    store = _store(cfg, "train")
    if args.which == "valid":
        build_all(store, cfg, Path(cfg.work_dir) / "matrices_valid",
                  ts_to=cutoff_ts(store, cfg))
    else:
        build_all(store, cfg, Path(cfg.work_dir) / "matrices_full")


def cmd_validation_data(cfg: Config, args) -> None:
    """Candidate rows + labels for ranker training and honest eval."""
    store = _store(cfg, "train")
    matrices = Matrices(Path(cfg.work_dir) / "matrices_valid")
    total = cfg.train_sessions + cfg.eval_sessions
    inputs, gt, _ = truncated_sessions(store, cfg, total)
    frames = []
    for start in range(0, total, cfg.batch_sessions):
        batch = inputs[start:start + cfg.batch_sessions]
        df = generate_candidates(batch, matrices, cfg)
        df = attach_labels(df, gt[start:start + cfg.batch_sessions])
        df = df.with_columns((pl.col("sess") + start).alias("sess"))
        frames.append(df)
        print(f"candidates for {start + len(batch):,}/{total:,} sessions",
              flush=True)
    df = pl.concat(frames)
    out = Path(cfg.work_dir) / "validation_candidates.parquet"
    df.write_parquet(out)
    gt_json = [{o: sorted(s) for o, s in g.items()} for g in gt]
    (Path(cfg.work_dir) / "validation_ground_truth.json").write_text(
        json.dumps(gt_json))
    print(f"wrote {out}: {df.height:,} candidate rows")


def _load_validation(cfg: Config):
    df = pl.read_parquet(Path(cfg.work_dir) / "validation_candidates.parquet")
    gt_raw = json.loads((Path(cfg.work_dir)
                         / "validation_ground_truth.json").read_text())
    gt = [{o: set(v) for o, v in g.items()} for g in gt_raw]
    return df, gt


def cmd_train(cfg: Config, args) -> None:
    df, gt = _load_validation(cfg)
    n_train = cfg.train_sessions
    train_df = df.filter(pl.col("sess") < n_train)
    eval_df = df.filter(pl.col("sess") >= n_train).with_columns(
        (pl.col("sess") - n_train).alias("sess"))
    eval_gt = gt[n_train:]
    models_dir = Path(cfg.work_dir) / "models"
    train_rankers(train_df, eval_df, cfg, models_dir)

    models = load_rankers(models_dir, cfg)
    scored = score_candidates(models, eval_df)
    results = {"eval_sessions": len(eval_gt),
               "candidate_recall": candidate_recall(eval_df, eval_gt)}
    results["heuristic"] = weighted_recall(
        predictions_from_scores(
            eval_df, {o: f"h_{o}" for o in OBJECTIVES}, len(eval_gt)),
        eval_gt)
    results["ranker"] = weighted_recall(
        predictions_from_scores(
            scored, {o: f"ranker_{o}" for o in OBJECTIVES}, len(eval_gt)),
        eval_gt)
    best_blend, best = 0.0, results["ranker"]["weighted"]
    for blend in (0.05, 0.10, 0.15, 0.20, 0.30):
        blended = scored
        for obj in OBJECTIVES:
            blended = add_rank_blend(blended, obj, f"ranker_{obj}", blend)
        score = weighted_recall(
            predictions_from_scores(
                blended, {o: f"final_{o}" for o in OBJECTIVES},
                len(eval_gt)), eval_gt)
        results[f"blend_{blend}"] = score
        if score["weighted"] > best:
            best, best_blend = score["weighted"], blend
    results["best_blend"] = best_blend
    results["best_weighted_recall20"] = best
    out = Path(cfg.work_dir) / "results.json"
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    print(f"best blend={best_blend}  weighted Recall@20={best:.5f} "
          f"(set heuristic_blend={best_blend} in config for predict)")


def cmd_predict(cfg: Config, args) -> None:
    if args.blend is not None:
        cfg.heuristic_blend = args.blend
    test = _store(cfg, "test")
    matrices = Matrices(Path(cfg.work_dir) / "matrices_full")
    models = None if args.heuristic_only else load_rankers(
        Path(cfg.work_dir) / "models", cfg)
    info = predict_submission(test, matrices, models, cfg, args.out)
    print(info)
    print("validation:", validate_submission(args.out, test))


def main() -> None:
    parser = argparse.ArgumentParser(prog="otto-recsys")
    parser.add_argument("--config", default=None)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--max-sessions", type=int)
    p = sub.add_parser("matrices")
    p.add_argument("--which", choices=["valid", "full"], required=True)
    sub.add_parser("validation-data")
    sub.add_parser("train")
    p = sub.add_parser("predict")
    p.add_argument("--out", default="submission.csv")
    p.add_argument("--blend", type=float, default=None)
    p.add_argument("--heuristic-only", action="store_true")
    sub.add_parser("all")
    args = parser.parse_args()
    cfg = Config.load(args.config)

    if args.command == "prepare":
        cmd_prepare(cfg, args)
    elif args.command == "matrices":
        cmd_matrices(cfg, args)
    elif args.command == "validation-data":
        cmd_validation_data(cfg, args)
    elif args.command == "train":
        cmd_train(cfg, args)
    elif args.command == "predict":
        cmd_predict(cfg, args)
    elif args.command == "all":
        args.max_sessions = None
        cmd_prepare(cfg, args)
        args.which = "valid"; cmd_matrices(cfg, args)
        cmd_validation_data(cfg, args)
        cmd_train(cfg, args)
        args.which = "full"; cmd_matrices(cfg, args)
        args.out, args.blend, args.heuristic_only = \
            "submission.csv", None, False
        cmd_predict(cfg, args)


if __name__ == "__main__":
    main()
