"""Eksperymenty wstępne (5.7): dobór przekształcenia, C, tau i k na walidacji.

Zbiór testowy nie bierze udziału w żadnej z tych decyzji.
"""
import json
from pathlib import Path

import numpy as np

from ..ssl.self_training import self_train
from .classifier import LogReg
from .config import DATASETS
from .data import load_embeddings
from .pool import make_pool
from .splits import holdout_split, random_order


def tuned_path(dataset, cfg):
    return Path(cfg.results_dir) / dataset / "tuned.json"


def load_tuned(dataset, cfg):
    path = tuned_path(dataset, cfg)
    if not path.exists():
        raise FileNotFoundError(f"Brak {path}. Najpierw: python run.py tune")
    return json.loads(path.read_text(encoding="utf-8"))


def tune(dataset, cfg):
    ds = DATASETS[dataset]
    d = load_embeddings(dataset, cfg.embeddings_dir)
    X, y = d["X_train"], d["y_train"]
    pool_idx, val_idx = holdout_split(len(y), min(cfg.tune_val_size, len(y) // 5))

    def make(method):
        return make_pool(X[pool_idx], y[pool_idx], X[val_idx], y[val_idx], method)

    def labeled_sets(pool):
        for seed in cfg.tune_seeds:
            order = random_order(pool.y, ds.n_classes, seed)
            for n in ds.n_points:
                yield n, order[:n]

    def val_acc(model, pool):
        return float((model.predict(pool.X_eval).cpu().numpy() == pool.y_eval).mean())

    # 1. przekształcenie i C - klasyfikator nadzorowany
    clf_grid = []
    for method in cfg.preprocess_grid:
        pool = make(method)
        for C in cfg.c_grid:
            accs = [val_acc(LogReg(ds.n_classes, C, cfg.clf_max_iter)
                            .fit(pool.X[L], pool.yt[L]), pool)
                    for _, L in labeled_sets(pool)]
            clf_grid.append({"preprocess": method, "C": C, "val_acc": float(np.mean(accs))})
            print(f"  {method:8} C={C:<7} val_acc={clf_grid[-1]['val_acc']:.4f}", flush=True)
    best = max(clf_grid, key=lambda r: r["val_acc"])
    pool = make(best["preprocess"])

    # 2. tau (próg pewności) i k (autorski wariant zbalansowany)
    ssl_grid = []
    for kind, values in (("tau", cfg.tau_grid), ("topk", cfg.topk_grid)):
        for v in values:
            per_n = {n: [] for n in ds.n_points}
            counts = []
            for n, L in labeled_sets(pool):
                model, stats = self_train(pool, L, ds.n_classes, best["C"], cfg, **{kind: v})
                per_n[n].append(val_acc(model, pool))
                counts.append(stats["pseudo_count"])
            row = {"kind": kind, "value": v,
                   "val_acc_per_n": {n: float(np.mean(a)) for n, a in per_n.items()},
                   "pseudo_count": float(np.mean(counts))}
            row["val_acc"] = float(np.mean(list(row["val_acc_per_n"].values())))
            ssl_grid.append(row)
            print(f"  {kind}={v:<5} val_acc={row['val_acc']:.4f} "
                  f"pseudo={row['pseudo_count']:.0f}", flush=True)

    def best_of(kind):
        return max((r for r in ssl_grid if r["kind"] == kind), key=lambda r: r["val_acc"])["value"]

    out = {"preprocess": best["preprocess"], "C": best["C"],
           "tau": best_of("tau"), "topk": best_of("topk"),
           "clf_grid": clf_grid, "ssl_grid": ssl_grid}
    path = tuned_path(dataset, cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wybrano: preprocess={out['preprocess']}, C={out['C']}, "
          f"tau={out['tau']}, topk={out['topk']}")
    return out
