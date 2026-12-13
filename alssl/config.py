"""Konfiguracja zbiorów danych i ustawień eksperymentu."""
from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    modality: str      # "image", "text", "audio" albo "toy"
    n_classes: int     # C - liczba klas
    n_points: tuple    # punkty pomiarowe n (tabela 2)


DATASETS = {
    "cifar10": DatasetConfig("cifar10", "image", 10, (10, 20, 50, 100, 250, 500)),
    "toy":     DatasetConfig("toy", "toy", 5, (5, 10, 25, 50, 100)),
}


@dataclass
class ExperimentConfig:
    seeds: tuple = tuple(range(10))     # ok. 10 powtórzeń (5.7)
    val_per_class: int = 5              # rozmiar zbioru V: tyle przykładów z każdej klasy
    clf_C: float = 1.0                  # siła regularyzacji regresji logistycznej
    clf_max_iter: int = 1000            # maks. liczba kroków optymalizacji przy treningu
    tau_grid_size: int = 30             # ile wartości progu tau sprawdzamy na V
    ssl_max_iter: int = 5               # maks. liczba rund samouczenia
    embeddings_dir: str = "data/embeddings"
    raw_dir: str = "data/raw"
    results_dir: str = "results"