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
    # Write one parquet part per batch: with 500+ candidates/session the
    # full candidate frame does not fit in RAM on an 8 GB machine.
    parts_dir = Path(cfg.work_dir) / "validation_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    for old in parts_dir.glob("part_*.parquet"):
        old.unlink()
    rows = 0
    for start in range(0, total, cfg.batch_sessions):
        batch = inputs[start:start + cfg.batch_sessions]
        df = generate_candidates(batch, matrices, cfg)
        df = attach_labels(df, gt[start:start + cfg.batch_sessions])
        df = df.with_columns((pl.col("sess") + start).alias("sess"))
        df.write_parquet(parts_dir / f"part_{start:07d}.parquet")
        rows += df.height
        print(f"candidates for {start + len(batch):,}/{total:,} sessions",
              flush=True)
    out = parts_dir
    gt_json = [{o: sorted(s) for o, s in g.items()} for g in gt]
    (Path(cfg.work_dir) / "validation_ground_truth.json").write_text(
        json.dumps(gt_json))
    print(f"wrote {out}: {rows:,} candidate rows")


def _load_validation(cfg: Config):
    """Eval frame (in RAM) + train part paths (streamed) + ground truth."""
    from .scoring import FEATURES
    parts = sorted((Path(cfg.work_dir) / "validation_parts")
                   .glob("part_*.parquet"))
    n_train = cfg.train_sessions
    cols = ["sess", "aid"] + FEATURES + [f"y_{o}" for o in OBJECTIVES]
    eval_frames = []
    for part in parts:
        df = pl.read_parquet(part, columns=cols)
        ev = df.filter(pl.col("sess") >= n_train)
        if ev.height:
            eval_frames.append(ev)
    eval_df = pl.concat(eval_frames).with_columns(
        (pl.col("sess") - n_train).alias("sess"))
    gt_raw = json.loads((Path(cfg.work_dir)
                         / "validation_ground_truth.json").read_text())
    gt = [{o: set(v) for o, v in g.items()} for g in gt_raw]
    return parts, eval_df, gt


def cmd_train(cfg: Config, args) -> None:
    parts, eval_df, gt = _load_validation(cfg)
    n_train = cfg.train_sessions
    eval_gt = gt[n_train:]
    models_dir = Path(cfg.work_dir) / "models"
    train_rankers(parts, eval_df, cfg, models_dir)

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
    if models is not None and getattr(args, "best_seeds", None):
        # e.g. --best-seeds clicks:1,carts:2,orders:0 (fast inference)
        for pair in args.best_seeds.split(","):
            obj, seed = pair.split(":")
            models[obj] = [models[obj][int(seed)]]
    info = predict_submission(test, matrices, models, cfg, args.out,
                              start_session=getattr(args, "start_session", 0))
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
    p.add_argument("--best-seeds", default=None)
    p.add_argument("--start-session", type=int, default=0)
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
        args.best_seeds = None
        args.start_session = 0
        cmd_predict(cfg, args)


if __name__ == "__main__":
    main()
