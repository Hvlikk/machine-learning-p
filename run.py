"""Punkt wejścia eksperymentów.

    python run.py embed    # jednorazowe embeddingi
    python run.py tune     # dobór hiperparametrów na walidacji
    python run.py al       # pętle AL
    python run.py ssl      # SSL i AL+SSL (po 'al')
    python run.py report   # tabele i wykresy
    python run.py all      # wszystko po kolei
"""
import argparse

from alssl.al.experiment import run_all
from alssl.al.strategies import STRATEGIES
from alssl.common.config import DATASETS, ExperimentConfig
from alssl.common.data import compute_embeddings, embeddings_path
from alssl.common.pool import load_pool
from alssl.common.report import best_al_strategy, make_report
from alssl.common.tuning import load_tuned, tune
from alssl.ssl.experiment import run_ssl, upper_bound


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["embed", "tune", "al", "ssl", "report", "all"])
    p.add_argument("--dataset", default="cifar10", choices=list(DATASETS))
    p.add_argument("--seeds", type=int, help="liczba ziaren (domyślnie 10)")
    p.add_argument("--strategies", nargs="+", default=list(STRATEGIES), choices=list(STRATEGIES))
    p.add_argument("--results-dir", help="domyślnie results/")
    p.add_argument("--report-dir", help="domyślnie docs/")
    a = p.parse_args()

    cfg = ExperimentConfig()
    if a.seeds:
        cfg.seeds = tuple(range(a.seeds))
    cfg.results_dir = a.results_dir or cfg.results_dir
    cfg.report_dir = a.report_dir or cfg.report_dir
    ds, stage = a.dataset, a.stage

    if stage in ("embed", "all") and ds != "toy":
        if stage == "embed" or not embeddings_path(ds, cfg.embeddings_dir).exists():
            compute_embeddings(ds, cfg.embeddings_dir, cfg.raw_dir)
    if stage in ("tune", "all"):
        tune(ds, cfg)
    if stage in ("al", "ssl", "all"):
        tuned = load_tuned(ds, cfg)
        pool = load_pool(ds, cfg.embeddings_dir, tuned["preprocess"])
    if stage in ("al", "all"):
        upper_bound(pool, ds, tuned["C"], cfg)
        run_all(pool, ds, a.strategies, tuned["C"], cfg)
    if stage in ("ssl", "all"):
        best = best_al_strategy(ds, cfg)
        combos = list(dict.fromkeys([best, "typimargin"])) if best else []
        run_ssl(pool, ds, tuned, cfg, combos)
    if stage in ("report", "all"):
        make_report(ds, cfg)


if __name__ == "__main__":
    main()
