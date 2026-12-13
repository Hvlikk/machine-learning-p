"""Podziały danych wspólne dla AL i SSL (4.2, 5.5)."""
import numpy as np


def initial_set(y, n_classes, seed):
    """L0: po jednym losowym przykładzie z każdej klasy."""
    rng = np.random.default_rng([seed, 0])
    return np.array([rng.choice(np.flatnonzero(y == c)) for c in range(n_classes)])


def random_order(y, n_classes, seed):
    """Kolejność etykietowania przy wyborze losowym: najpierw L0, potem reszta puli.

    L_n = pierwsze n elementów, więc zbiory są zagnieżdżone i identyczne
    dla SSL oraz losowej strategii AL.
    """
    L0 = initial_set(y, n_classes, seed)
    rest = np.setdiff1d(np.arange(len(y)), L0)
    np.random.default_rng([seed, 1]).shuffle(rest)
    return np.concatenate([L0, rest])


def holdout_split(n, val_size, seed=1234):
    """(pula, walidacja) - tylko do doboru hiperparametrów."""
    perm = np.random.default_rng(seed).permutation(n)
    return perm[val_size:], perm[:val_size]
