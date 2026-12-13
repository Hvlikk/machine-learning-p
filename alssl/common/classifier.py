"""Regresja logistyczna (softmax) w PyTorch - wspólna dla AL i SSL (5.2).

Funkcja celu jak w sklearn.LogisticRegression: C * suma(cross-entropy) + 0.5 * ||W||^2
(bias bez regularyzacji), optymalizowana L-BFGS. Własna implementacja tylko po to,
żeby SSL z dziesiątkami tysięcy pseudoetykiet liczył się na GPU.
"""
import torch
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class LogReg:
    def __init__(self, n_classes, C=1.0, max_iter=1000):
        self.n_classes, self.C, self.max_iter = n_classes, C, max_iter

    def fit(self, X, y, init=None):
        """init: poprzedni LogReg jako punkt startowy (przyspiesza samouczenie;
        cel jest wypukły, więc optimum się nie zmienia). Domyślnie start od zera."""
        if init is None:
            W = torch.zeros(X.shape[1], self.n_classes, device=X.device)
            b = torch.zeros(self.n_classes, device=X.device)
        else:
            W, b = init.W.clone(), init.b.clone()
        W.requires_grad_(), b.requires_grad_()
        opt = torch.optim.LBFGS([W, b], max_iter=self.max_iter, tolerance_grad=1e-4,
                                tolerance_change=1e-9, history_size=20,
                                line_search_fn="strong_wolfe")
        reg = 0.5 / (self.C * len(y))

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(X @ W + b, y) + reg * (W * W).sum()
            loss.backward()
            return loss

        opt.step(closure)
        self.W, self.b = W.detach(), b.detach()
        return self

    def predict_proba(self, X):
        return torch.softmax(X @ self.W + self.b, dim=1)

    def predict(self, X):
        return (X @ self.W + self.b).argmax(1)
