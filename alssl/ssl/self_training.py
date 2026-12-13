"""Samouczenie / pseudoetykietowanie (5.5).

Semantyka jak w sklearn.SelfTrainingClassifier: w każdej rundzie model uczony na
L i dotychczasowych pseudoetykietach oznacza kolejne próbki; raz nadana
pseudoetykieta się nie zmienia.
"""
import numpy as np
import torch

from ..common.classifier import LogReg


def self_train(pool, labeled, n_classes, C, cfg, tau=None, topk=None):
    """Dokładnie jedno z:
      tau  - próg pewności (metoda bazowa),
      topk - autorski wariant zbalansowany: w każdej rundzie po k najpewniejszych
             próbek na każdą przewidzianą klasę (bez progu, niezależny od kalibracji).
    Zwraca (model, statystyki pseudoetykiet).
    """
    assert (tau is None) != (topk is None)
    device = pool.X.device
    labeled = torch.as_tensor(np.asarray(labeled), device=device)
    y = torch.full((len(pool.X),), -1, dtype=torch.long, device=device)
    y[labeled] = pool.yt[labeled]        # jedyne prawdziwe etykiety, jakie widzi model
    pseudo = torch.zeros(len(y), dtype=torch.bool, device=device)

    def fit(init=None):
        idx = torch.nonzero(y >= 0).squeeze(1)
        return LogReg(n_classes, C, cfg.clf_max_iter).fit(pool.X[idx], y[idx], init)

    model = fit()
    for _ in range(cfg.ssl_max_iter):
        rest = torch.nonzero(y < 0).squeeze(1)
        if len(rest) == 0:
            break
        conf, pred = model.predict_proba(pool.X[rest]).max(1)
        if tau is not None:
            take = conf > tau
        else:
            take = torch.zeros(len(rest), dtype=torch.bool, device=device)
            for c in range(n_classes):
                members = torch.nonzero(pred == c).squeeze(1)
                take[members[conf[members].topk(min(topk, len(members))).indices]] = True
        if not take.any():
            break
        y[rest[take]] = pred[take]
        pseudo[rest[take]] = True
        model = fit(model)

    idx = torch.nonzero(pseudo).squeeze(1).cpu().numpy()
    labels = y.cpu().numpy()[idx]
    # prawdziwe etykiety puli służą tu wyłącznie do oceny pseudoetykiet (6.3)
    return model, {
        "pseudo_count": int(len(idx)),
        "pseudo_accuracy": float((labels == pool.y[idx]).mean()) if len(idx) else None,
        "pseudo_per_class": np.bincount(labels, minlength=n_classes).tolist(),
    }
