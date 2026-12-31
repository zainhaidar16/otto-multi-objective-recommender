"""Stage 2: LightGBM LambdaRank rerankers, one ensemble per objective.

Training rows are (session, candidate) pairs from truncated validation
sessions with binary labels per objective.  Negatives are subsampled
(clicks are abundant, orders are rare and worth 60% of the score), and
sessions without a positive for an objective are dropped for that
objective, as LambdaRank requires.  An ensemble over seeds/hyper-
parameter jitter mirrors the 1st-place setup (single ranker 0.604,
9-ranker ensemble 0.605 on the private leaderboard).
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from .config import OBJECTIVES, Config
from .scoring import FEATURES


def _prepare(df: pl.DataFrame, objective: str, cfg: Config,
             rng: np.random.Generator, subsample: bool = True):
    y = df[f"y_{objective}"].to_numpy()
    sess = df["sess"].to_numpy()
    keep = y > 0
    if subsample:
        keep |= rng.random(len(y)) < cfg.negative_keep[objective]
    else:
        keep[:] = True
    # drop sessions with no positive for this objective
    pos_sess = np.unique(sess[y > 0])
    keep &= np.isin(sess, pos_sess)
    idx = np.where(keep)[0]
    idx = idx[np.argsort(sess[idx], kind="stable")]
    groups = np.bincount(sess[idx], minlength=int(sess.max()) + 1)
    groups = groups[groups > 0]
    X = df.select(FEATURES).to_numpy().astype(np.float32)[idx]
    return X, y[idx].astype(np.int32), groups


def _prepare_parts(parts, objective, cfg, rng, n_train):
    """Stream candidate parts, keep positives + sampled negatives only."""
    Xs, ys, groups_all = [], [], []
    cols = ["sess"] + FEATURES + [f"y_{objective}"]
    for part in parts:
        df = pl.read_parquet(part, columns=cols)
        df = df.filter(pl.col("sess") < n_train)
        if not df.height:
            continue
        X, y, groups = _prepare(df, objective, cfg, rng)
        Xs.append(X); ys.append(y); groups_all.append(groups)
    return (np.concatenate(Xs), np.concatenate(ys),
            np.concatenate(groups_all))


def train_rankers(train_parts, eval_df: pl.DataFrame,
                  cfg: Config, out_dir: str | Path) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    report = {}
    for objective in OBJECTIVES:
        X, y, groups = _prepare_parts(train_parts, objective, cfg, rng,
                                      cfg.train_sessions)
        Xe, ye, groups_e = _prepare(eval_df, objective, cfg, rng,
                                    subsample=False)
        print(f"{objective}: train rows={len(y):,} positives={y.sum():,} "
              f"eval rows={len(ye):,}", flush=True)
        importances = np.zeros(len(FEATURES))
        best_iters = []
        for seed in range(cfg.ensemble_seeds):
            params = dict(cfg.lgbm_params)
            params.update(seed=cfg.seed + seed,
                          feature_fraction_seed=cfg.seed + seed,
                          bagging_seed=cfg.seed + seed,
                          num_leaves=cfg.lgbm_params["num_leaves"]
                          + (32 if seed == 1 else -32 if seed == 2 else 0))
            dtrain = lgb.Dataset(X, label=y, group=groups,
                                 feature_name=FEATURES)
            deval = lgb.Dataset(Xe, label=ye, group=groups_e,
                                feature_name=FEATURES, reference=dtrain)
            model = lgb.train(
                params, dtrain, num_boost_round=cfg.num_boost_round,
                valid_sets=[deval],
                callbacks=[lgb.early_stopping(cfg.early_stopping_rounds,
                                              verbose=False),
                           lgb.log_evaluation(50)])
            model.save_model(str(out / f"ranker_{objective}_{seed}.txt"))
            importances += model.feature_importance("gain")
            best_iters.append(int(model.best_iteration))
            print(f"  seed {seed}: best_iter={model.best_iteration} "
                  f"ndcg@20={model.best_score['valid_0']['ndcg@20']:.5f}",
                  flush=True)
        top = np.argsort(-importances)[:15]
        report[objective] = {
            "train_rows": int(len(y)), "positives": int(y.sum()),
            "best_iterations": best_iters,
            "top_features": {FEATURES[i]: float(importances[i])
                             for i in top},
        }
    (out / "training_report.json").write_text(json.dumps(report, indent=2))
    return report


def load_rankers(model_dir: str | Path, cfg: Config) -> dict[str, list]:
    d = Path(model_dir)
    return {o: [lgb.Booster(model_file=str(d / f"ranker_{o}_{s}.txt"))
                for s in range(cfg.ensemble_seeds)] for o in OBJECTIVES}


def score_candidates(models: dict[str, list],
                     df: pl.DataFrame) -> pl.DataFrame:
    """Add ``ranker_<objective>`` ensemble-mean score columns."""
    X = df.select(FEATURES).to_numpy().astype(np.float32)
    for objective in OBJECTIVES:
        preds = np.mean([m.predict(X, num_threads=4)
                         for m in models[objective]], axis=0)
        df = df.with_columns(
            pl.Series(f"ranker_{objective}", preds.astype(np.float32)))
    return df
