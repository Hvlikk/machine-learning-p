"""Wczytywanie danych i jednorazowe wyznaczanie embeddingów zamrożonym modelem.

Plik data/embeddings/<zbiór>.npz zawiera: X_train, y_train, X_test, y_test.
"""
from pathlib import Path

import numpy as np

from .config import DATASETS


# ---------------------------------------------------------------------------
# Wczytywanie (używane przy każdym eksperymencie)
# ---------------------------------------------------------------------------

def embeddings_path(name, emb_dir):
    return Path(emb_dir) / f"{name}.npz"


def load_embeddings(name, emb_dir="data/embeddings"):
    if name == "toy":
        return make_toy()
    path = embeddings_path(name, emb_dir)
    if not path.exists():
        raise FileNotFoundError(f"Brak pliku {path}. Najpierw wyznacz embeddingi dla zbioru {name}.")
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def make_toy():
    """Sztuczne 'embeddingi' do szybkiego testowania potoku."""
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=6000, n_features=64, n_informative=20,
                               n_redundant=10, n_classes=5, n_clusters_per_class=2,
                               class_sep=1.2, random_state=0)
    X = X.astype(np.float32)
    return {"X_train": X[:5000], "y_train": y[:5000],
            "X_test": X[5000:], "y_test": y[5000:]}


# ---------------------------------------------------------------------------
# Wyznaczanie embeddingów (uruchamiane raz na zbiór)
# ---------------------------------------------------------------------------

def compute_embeddings(name, emb_dir="data/embeddings", raw_dir="data/raw", limit=None):
    """limit=N: tylko N pierwszych obrazów, bez zapisu - do szybkiego testu."""
    if DATASETS[name].modality != "image":
        raise NotImplementedError(f"Embeddingi dla zbioru {name} nie są jeszcze obsługiwane.")
    out = _image_embeddings(name, raw_dir, limit)

    if limit is not None:
        print("Test zakończony:", {k: v.shape for k, v in out.items()})
        return out

    path = embeddings_path(name, emb_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    print(f"Zapisano {path}")
    return out


def _image_embeddings(name, raw_dir, limit):
    import torch
    from torch.utils.data import DataLoader, Subset
    from torchvision import datasets, models, transforms

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Urządzenie: {device}")

    tf = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    dataset_cls = {"cifar10": datasets.CIFAR10}[name]

    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = torch.nn.Identity()
    model.eval().to(device)

    out = {}
    for split, train in (("train", True), ("test", False)):
        ds = dataset_cls(raw_dir, train=train, download=True, transform=tf)
        if limit is not None:
            ds = Subset(ds, range(limit))
        loader = DataLoader(ds, batch_size=128, num_workers=0)

        feats, labels = [], []
        with torch.no_grad():
            for i, (xb, yb) in enumerate(loader):
                feats.append(model(xb.to(device)).cpu().numpy())
                labels.append(yb.numpy())
                if i % 50 == 0:
                    print(f"  {split}: {i * loader.batch_size}/{len(ds)}")

        out[f"X_{split}"] = np.concatenate(feats).astype(np.float32)
        out[f"y_{split}"] = np.concatenate(labels)
    return out