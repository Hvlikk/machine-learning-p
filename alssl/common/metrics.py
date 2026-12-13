"""Metryki (rozdział 6 planu)."""
import numpy as np
from sklearn.metrics import f1_score


def quality(model, X, y_np):
    pred = model.predict(X).cpu().numpy()
    return {"accuracy": float((pred == y_np).mean()),
            "macro_f1": float(f1_score(y_np, pred, average="macro"))}


def normalized_auc(n_labels, values):
    """Pole pod krzywą uczenia (metoda trapezów) podzielone przez zakres budżetu."""
    x, v = np.asarray(n_labels, float), np.asarray(values, float)
    return float(((v[1:] + v[:-1]) / 2 * np.diff(x)).sum() / (x[-1] - x[0]))


def labels_to_reach(n_labels, values, threshold):
    """Pierwsza liczba etykiet, przy której jakość >= próg (None, gdy nieosiągnięty)."""
    for n, v in zip(n_labels, values):
        if v >= threshold:
            return int(n)
    return None


def class_stats(y_labeled, n_classes):
    """Rozkład klas w L: entropia znormalizowana do [0, 1], min i max na klasę."""
    counts = np.bincount(y_labeled, minlength=n_classes)
    p = counts[counts > 0] / counts.sum()
    return {"class_entropy": float(-(p * np.log(p)).sum() / np.log(n_classes)),
            "class_min": int(counts.min()), "class_max": int(counts.max())}
