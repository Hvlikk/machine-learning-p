"""Testy statystyczne (6.5)."""
import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon


def paired_wilcoxon(a, b):
    """p-value testu Wilcoxona dla par (te same ziarna w a i b)."""
    d = np.asarray(a) - np.asarray(b)
    if len(d) < 2 or np.allclose(d, 0):
        return 1.0
    return float(wilcoxon(d).pvalue)


def holm(pvalues):
    """Poprawka Holma na wielokrotne porównania."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty_like(p)
    out[order] = adj.clip(max=1.0)
    return out


def friedman(samples):
    """samples: lista wektorów (po ziarnach), jeden na metodę."""
    return float(friedmanchisquare(*samples).pvalue)
