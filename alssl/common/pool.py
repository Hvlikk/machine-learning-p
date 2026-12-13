"""Zbiór gotowy do eksperymentu: przekształcone embeddingi na GPU + etykiety."""
from dataclasses import dataclass

import numpy as np
import torch

from .classifier import DEVICE
from .data import load_embeddings, preprocess


@dataclass
class Pool:
    X: torch.Tensor          # pula U (razem z przyszłym L)
    y: np.ndarray            # etykiety puli - "wyrocznia"
    X_eval: torch.Tensor     # zbiór testowy (albo walidacyjny przy strojeniu)
    y_eval: np.ndarray

    @property
    def yt(self):
        return torch.as_tensor(self.y, device=self.X.device, dtype=torch.long)


def make_pool(X, y, X_eval, y_eval, method):
    X, (X_eval,) = preprocess(X, [X_eval], method)
    return Pool(torch.from_numpy(X).to(DEVICE), np.asarray(y),
                torch.from_numpy(X_eval).to(DEVICE), np.asarray(y_eval))


def load_pool(dataset, emb_dir, method):
    d = load_embeddings(dataset, emb_dir)
    return make_pool(d["X_train"], d["y_train"], d["X_test"], d["y_test"], method)
