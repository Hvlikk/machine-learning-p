# Uczenie aktywne (AL) i półnadzorowane (SSL) przy małej liczbie etykiet

Projekt z Uczenia Maszyn (PWr). Na razie zaimplementowany jest zbiór CIFAR-10.

## Struktura

| Folder | Zawartość |
|---|---|
| `alssl/common/` | konfiguracja, embeddingi, podziały danych, klasyfikator, metryki, testy statystyczne, strojenie, raport |
| `alssl/al/` | strategie AL (w tym autorska **TypiMargin**) i pętla AL |
| `alssl/ssl/` | samouczenie (próg `tau` oraz autorski wariant zbalansowany top-k), warianty AL+SSL |
| `tests/` | kontrola własnej regresji logistycznej i samouczenia względem scikit-learn |
| `docs/` | raport etapu oraz wygenerowane tabele i wykresy |

## Uruchomienie

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

python run.py embed    # CIFAR-10 -> embeddingi ResNet-50 (raz)
python run.py tune     # przekształcenie, C, tau, k - na walidacji
python run.py al       # 9 strategii x 10 ziaren
python run.py ssl      # SSL oraz AL+SSL (po 'al')
python run.py report   # tabele i wykresy do docs/wyniki_cifar10/
```

`python run.py all --dataset toy --seeds 3` to szybki test całego potoku na sztucznych danych.

Surowe wyniki trafiają do `results/` (poza gitem). Istniejące pliki przebiegów są pomijane,
więc po zmianie kodu lub hiperparametrów trzeba usunąć odpowiedni podfolder `results/<zbiór>/`.

## Nowy zbiór danych

1. wpis w `DATASETS` (`alssl/common/config.py`) z parametrami z tabeli 2 planu,
2. wyznaczanie embeddingów w `alssl/common/data.py`.

Reszta potoku nie zależy od rodzaju danych.
