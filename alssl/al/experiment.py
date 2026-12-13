"""Pętla AL (5.4). Każdy przebieg (strategia, ziarno) trafia do osobnego JSON-a,
więc przerwane obliczenia można wznowić."""
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..common.classifier import DEVICE, LogReg
from ..common.config import DATASETS
from ..common.metrics import class_stats, quality
from ..common.splits import random_order
from .strategies import STRATEGIES, State, min_distances


def run_path(dataset, strategy, seed, cfg):
    return Path(cfg.results_dir) / dataset / "al" / f"{strategy}_seed{seed}.json"


def _sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def run_al(pool, dataset, strategy, seed, C, cfg):
    ds = DATASETS[dataset]
    rng = np.random.default_rng([seed, 2])
    order = random_order(pool.y, ds.n_classes, seed)
    labeled = order[:ds.n_classes].copy()
    coverage = min_distances(pool.X, pool.X[labeled])
    history = []
    while True:
        model = LogReg(ds.n_classes, C, cfg.clf_max_iter).fit(pool.X[labeled], pool.yt[labeled])
        row = {"n": len(labeled), **quality(model, pool.X_eval, pool.y_eval),
               **class_stats(pool.y[labeled], ds.n_classes),
               "coverage": float(coverage.mean())}
        history.append(row)
        if len(labeled) >= ds.budget:
            break
        b = min(ds.batch, ds.budget - len(labeled))
        state = State(pool.X, labeled, model.predict_proba(pool.X), b, ds.budget,
                      ds.n_classes, order, rng)
        _sync()
        start = time.perf_counter()
        new = STRATEGIES[strategy](state)
        _sync()
        row["select_time"] = time.perf_counter() - start
        assert len(set(new)) == b and not set(new) & set(labeled), strategy
        labeled = np.concatenate([labeled, new])
        coverage = torch.minimum(coverage, min_distances(pool.X, pool.X[new]))
    return {"strategy": strategy, "seed": seed, "history": history,
            "selected": labeled.tolist()}


def run_all(pool, dataset, strategies, C, cfg):
    for strategy in strategies:
        for seed in cfg.seeds:
            path = run_path(dataset, strategy, seed, cfg)
            if path.exists():
                continue
            start = time.perf_counter()
            result = run_al(pool, dataset, strategy, seed, C, cfg)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result), encoding="utf-8")
            print(f"  AL {strategy:16} seed={seed} acc@B={result['history'][-1]['accuracy']:.4f} "
                  f"({time.perf_counter() - start:.0f}s)", flush=True)
