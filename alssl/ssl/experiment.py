"""Eksperyment SSL (5.5) oraz punkty odniesienia (5.6)."""
import json
import time
from pathlib import Path

from ..al.experiment import run_path
from ..common.classifier import LogReg
from ..common.config import DATASETS
from ..common.metrics import quality
from ..common.splits import random_order
from .self_training import self_train

VARIANTS = {             # nazwa: (wybór L, rodzaj samouczenia)
    "supervised": ("random", None),
    "self_training": ("random", "tau"),
    "balanced": ("random", "topk"),
}


def upper_bound(pool, dataset, C, cfg):
    """Górna granica: klasyfikator na całej puli z ujawnionymi etykietami."""
    model = LogReg(DATASETS[dataset].n_classes, C, cfg.clf_max_iter).fit(pool.X, pool.yt)
    result = quality(model, pool.X_eval, pool.y_eval)
    path = Path(cfg.results_dir) / dataset / "upper_bound.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result), encoding="utf-8")
    print(f"Górna granica: {result}", flush=True)
    return result


def run_ssl(pool, dataset, tuned, cfg, al_strategies=()):
    """al_strategies: warianty łączone AL+SSL - L_n to pierwsze n próbek
    wybranych przez daną strategię (wymaga wcześniejszych przebiegów AL)."""
    ds = DATASETS[dataset]
    variants = dict(VARIANTS)
    for s in al_strategies:
        variants[f"{s}+supervised"] = (s, None)
        variants[f"{s}+self_training"] = (s, "tau")
        variants[f"{s}+balanced"] = (s, "topk")

    for name, (source, kind) in variants.items():
        for seed in cfg.seeds:
            path = Path(cfg.results_dir) / dataset / "ssl" / f"{name}_seed{seed}.json"
            if path.exists():
                continue
            start = time.perf_counter()
            if source == "random":
                order = random_order(pool.y, ds.n_classes, seed)
            else:
                run = json.loads(run_path(dataset, source, seed, cfg).read_text(encoding="utf-8"))
                order = run["selected"]
            history = []
            for n in ds.n_points:
                labeled = list(order[:n])
                if kind is None:
                    model = LogReg(ds.n_classes, tuned["C"], cfg.clf_max_iter).fit(
                        pool.X[labeled], pool.yt[labeled])
                    stats = {}
                else:
                    model, stats = self_train(pool, labeled, ds.n_classes, tuned["C"], cfg,
                                              **{kind: tuned[kind]})
                history.append({"n": n, **quality(model, pool.X_eval, pool.y_eval), **stats})
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"method": name, "seed": seed, "history": history}),
                            encoding="utf-8")
            print(f"  SSL {name:28} seed={seed} acc@max={history[-1]['accuracy']:.4f} "
                  f"({time.perf_counter() - start:.0f}s)", flush=True)
