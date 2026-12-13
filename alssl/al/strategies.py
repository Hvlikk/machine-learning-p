"""Strategie AL (5.3) oraz autorska TypiMargin.

Każda strategia: f(state) -> tablica indeksów b nowych próbek z puli.
"""
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class State:
    X: torch.Tensor            # embeddingi puli
    labeled: np.ndarray        # indeksy L w kolejności etykietowania
    probs: torch.Tensor        # predykcje bieżącego modelu na całej puli
    b: int                     # ile próbek wybrać
    budget: int
    n_classes: int
    order: np.ndarray          # kolejność losowa (wspólna z SSL)
    rng: np.random.Generator

    @property
    def unlabeled(self):
        mask = torch.ones(len(self.X), dtype=torch.bool, device=self.X.device)
        mask[torch.as_tensor(self.labeled, device=self.X.device)] = False
        return mask


def _top(state, score):
    """b nieetykietowanych próbek o największym score."""
    score = score.masked_fill(~state.unlabeled, -float("inf"))
    return score.topk(state.b).indices.cpu().numpy()


def random(state):
    return state.order[len(state.labeled):len(state.labeled) + state.b]


# --- niepewność ---------------------------------------------------------------

def _entropy_score(probs):
    return -(probs * probs.clamp_min(1e-12).log()).sum(1)


def _margin_score(probs):
    top2 = probs.topk(2, dim=1).values
    return 1 - (top2[:, 0] - top2[:, 1])


def least_confidence(state):
    return _top(state, 1 - state.probs.max(1).values)


def margin(state):
    return _top(state, _margin_score(state.probs))


def entropy(state):
    return _top(state, _entropy_score(state.probs))


# --- różnorodność / reprezentatywność -----------------------------------------

def min_distances(X, centers, chunk=4096):
    """Odległość każdego punktu X do najbliższego z centers."""
    return torch.cat([torch.cdist(X[i:i + chunk], centers).min(1).values
                      for i in range(0, len(X), chunk)])


def coreset(state):
    """Zachłanne k-center: kolejno punkt najdalszy od dotychczas pokrytych."""
    dist = min_distances(state.X, state.X[state.labeled])
    dist[torch.as_tensor(state.labeled, device=dist.device)] = -1
    chosen = []
    for _ in range(state.b):
        i = int(dist.argmax())
        chosen.append(i)
        dist = torch.minimum(dist, torch.cdist(state.X, state.X[i:i + 1]).squeeze(1))
        dist[i] = -1
    return np.array(chosen)


def kmeans(X, k, rng, iters=25, chunk=8192):
    """k-średnich (Lloyd) na GPU; start z losowych punktów puli."""
    centers = X[torch.as_tensor(rng.choice(len(X), k, replace=False), device=X.device)].clone()

    def assign_all():
        return torch.cat([torch.cdist(X[i:i + chunk], centers).argmin(1)
                          for i in range(0, len(X), chunk)])

    for _ in range(iters):
        assign = assign_all()
        counts = torch.bincount(assign, minlength=k)
        sums = torch.zeros_like(centers).index_add_(0, assign, X)
        new = torch.where(counts[:, None] > 0, sums / counts.clamp_min(1)[:, None], centers)
        converged = torch.allclose(new, centers, atol=1e-5)
        centers = new
        if converged:
            break
    return assign_all()


def _typicality(X, members, k=20):
    """Odwrotność średniej odległości do k najbliższych sąsiadów w klastrze."""
    Xc = X[members]
    k = min(k, len(members) - 1)
    if k < 1:
        return torch.ones(len(members), device=X.device)
    d = torch.cat([torch.cdist(Xc[i:i + 2048], Xc).topk(k + 1, largest=False).values
                   for i in range(0, len(Xc), 2048)])
    return 1.0 / d[:, 1:].mean(1).clamp_min(1e-12)


def _cluster_select(state, pick, max_clusters=500, min_size=5):
    """Szkielet TypiClust: klastrowanie puli i po jednej próbce z b
    największych, jeszcze niepokrytych klastrów."""
    k = min(len(state.labeled) + state.b, max_clusters)
    assign = kmeans(state.X, k, state.rng)
    sizes = torch.bincount(assign, minlength=k).cpu().numpy()
    covered = np.bincount(assign[torch.as_tensor(state.labeled, device=assign.device)]
                          .cpu().numpy(), minlength=k)
    free = state.unlabeled
    chosen = []
    while len(chosen) < state.b:
        # najpierw klastry z najmniejszą liczbą etykiet, potem największe
        order = np.lexsort((-sizes, covered))
        usable = [c for c in order if sizes[c] > min_size]
        for c in usable + [c for c in order if sizes[c] <= min_size]:
            members = torch.nonzero(assign == int(c)).squeeze(1)
            cand = free[members]
            if cand.any():
                break
        i = int(pick(state, members, cand))
        chosen.append(i)
        free[i] = False
        covered[c] += 1
    return np.array(chosen)


def typiclust(state):
    def pick(state, members, cand):
        t = _typicality(state.X, members).masked_fill(~cand, -float("inf"))
        return members[t.argmax()]
    return _cluster_select(state, pick)


# --- łączące oba kryteria -----------------------------------------------------

def density(state, beta=1.0):
    """Entropia ważona gęstością (information density, Settles)."""
    Xn = F.normalize(state.X, dim=1)
    similarity = (Xn @ Xn.mean(0)).clamp_min(0)
    return _top(state, _entropy_score(state.probs) * similarity ** beta)


def badge(state):
    """BADGE: k-means++ na gradientach ostatniej warstwy.

    g = (p - onehot(y_hat)) (x) x, więc <g_i, g_j> = <a_i, a_j><x_i, x_j>
    i nie trzeba budować wektorów o wymiarze C * d.
    """
    a = state.probs.clone()
    a[torch.arange(len(a)), a.argmax(1)] -= 1
    X = state.X
    sq = (a * a).sum(1) * (X * X).sum(1)

    def dist_to(i):
        return (sq + sq[i] - 2 * (a @ a[i]) * (X @ X[i])).clamp_min(0)

    free = state.unlabeled
    chosen = [int(sq.masked_fill(~free, -1).argmax())]
    free[chosen[0]] = False
    d = dist_to(chosen[0])
    while len(chosen) < state.b:
        p = d.masked_fill(~free, 0).cpu().numpy().astype(np.float64)
        if p.sum() > 0:
            i = int(state.rng.choice(len(p), p=p / p.sum()))
        else:
            i = int(state.rng.choice(torch.nonzero(free).squeeze(1).cpu().numpy()))
        chosen.append(i)
        free[i] = False
        d = torch.minimum(d, dist_to(i))
    return np.array(chosen)


# --- metoda autorska ----------------------------------------------------------

def _rank01(x):
    """Rangi przeskalowane do [0, 1] - porównywalne niezależnie od skali."""
    r = torch.empty_like(x)
    r[x.argsort()] = torch.linspace(0, 1, len(x), device=x.device, dtype=x.dtype)
    return r


def typimargin(state):
    """Autorska: klastry jak w TypiClust (różnorodność), a wewnątrz klastra
    mieszanka typowości i niepewności (margin) z wagą zależną od budżetu:

        score = (1 - alpha) * ranga(typowość) + alpha * ranga(niepewność)
        alpha = log(|L| / C) / log(B / C)

    Na starcie (|L| = C) działa jak TypiClust, pod koniec budżetu wybiera
    próbki niepewne, ale nadal po jednej z różnych klastrów (hipoteza H2).
    """
    alpha = (math.log(len(state.labeled) / state.n_classes)
             / math.log(state.budget / state.n_classes))
    alpha = min(max(alpha, 0.0), 1.0)
    uncertainty = _margin_score(state.probs)

    def pick(state, members, cand):
        score = ((1 - alpha) * _rank01(_typicality(state.X, members))
                 + alpha * _rank01(uncertainty[members]))
        return members[score.masked_fill(~cand, -float("inf")).argmax()]
    return _cluster_select(state, pick)


STRATEGIES = {
    "random": random,
    "least_confidence": least_confidence,
    "margin": margin,
    "entropy": entropy,
    "coreset": coreset,
    "typiclust": typiclust,
    "density": density,
    "badge": badge,
    "typimargin": typimargin,
}
