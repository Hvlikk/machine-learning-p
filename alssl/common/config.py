"""Konfiguracja zbiorów danych i ustawień eksperymentu (tabela 2 planu)."""
from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    modality: str      # "image", "text", "audio" albo "toy"
    n_classes: int     # C - liczba klas
    batch: int         # b - liczba próbek na iterację AL
    budget: int        # B - łączna liczba etykiet (razem z L0)
    n_points: tuple    # punkty pomiarowe n


DATASETS = {
    "cifar10": DatasetConfig("cifar10", "image", 10, 10, 500, (10, 20, 50, 100, 250, 500)),
    "toy":     DatasetConfig("toy", "toy", 5, 5, 100, (5, 10, 25, 50, 100)),
}


@dataclass
class ExperimentConfig:
    seeds: tuple = tuple(range(10))            # ok. 10 powtórzeń (5.7)
    clf_max_iter: int = 1000                   # maks. liczba kroków L-BFGS
    ssl_max_iter: int = 5                      # maks. liczba rund samouczenia

    # dobór hiperparametrów (5.7): część puli odsunięta na bok, bez zbioru testowego
    tune_val_size: int = 5000
    tune_seeds: tuple = (100, 101, 102, 103, 104)   # rozłączne z ziarnami oceny
    preprocess_grid: tuple = ("l2", "standard")
    c_grid: tuple = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
    tau_grid: tuple = (0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
    topk_grid: tuple = (10, 50, 200, 500, 1000)# autorski wariant SSL

    embeddings_dir: str = "data/embeddings"
    raw_dir: str = "data/raw"
    results_dir: str = "results"
    report_dir: str = "docs"
