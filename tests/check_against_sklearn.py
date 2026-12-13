"""Kontrola: własna regresja logistyczna i samouczenie vs scikit-learn (dane toy).

    python -m tests.check_against_sklearn
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.semi_supervised import SelfTrainingClassifier

from alssl.common.classifier import LogReg
from alssl.common.config import ExperimentConfig
from alssl.common.data import make_toy
from alssl.common.pool import make_pool
from alssl.common.splits import random_order
from alssl.ssl.self_training import self_train

d = make_toy()
pool = make_pool(d["X_train"], d["y_train"], d["X_test"], d["y_test"], "standard")
X, X_test = pool.X.cpu().numpy(), pool.X_eval.cpu().numpy()
cfg = ExperimentConfig()

for n in (50, 500, 5000):
    L = random_order(pool.y, 5, 0)[:n]
    ours = LogReg(5, C=0.1).fit(pool.X[L], pool.yt[L]).predict_proba(pool.X_eval).cpu().numpy()
    ref = LogisticRegression(C=0.1, max_iter=1000).fit(X[L], pool.y[L]).predict_proba(X_test)
    agree = (ours.argmax(1) == ref.argmax(1)).mean()
    print(f"LogReg n={n:5}: zgodność predykcji {agree:.4f}, "
          f"śr. różnica prawdopodobieństw {np.abs(ours - ref).mean():.5f}")
    assert agree > 0.99

L = random_order(pool.y, 5, 0)[:200]
y_semi = np.full(len(pool.y), -1)
y_semi[L] = pool.y[L]
ref = SelfTrainingClassifier(LogisticRegression(C=0.1, max_iter=1000),
                             threshold=0.8, max_iter=cfg.ssl_max_iter).fit(X, y_semi)
model, stats = self_train(pool, L, 5, 0.1, cfg, tau=0.8)
agree = (model.predict(pool.X_eval).cpu().numpy() == ref.predict(X_test)).mean()
ref_count = int((ref.labeled_iter_ > 0).sum())
print(f"Self-training: zgodność predykcji {agree:.4f}, "
      f"pseudoetykiety {stats['pseudo_count']} vs {ref_count}")
acc_ours = (model.predict(pool.X_eval).cpu().numpy() == pool.y_eval).mean()
acc_ref = (ref.predict(X_test) == pool.y_eval).mean()
print(f"accuracy: własne {acc_ours:.4f}, sklearn {acc_ref:.4f}")
assert agree > 0.97 and abs(acc_ours - acc_ref) < 0.01
print("OK")
