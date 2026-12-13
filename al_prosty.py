import random

import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression

random.seed(0)

# KROK 1. Dane: 1797 obrazków cyfr 0-9. Każdy obrazek to 64 liczby (piksele).
X, y = load_digits(return_X_y=True)
X = X / 16  # jasność pikseli z zakresu 0..16 na 0..1

# KROK 2. Dzielimy: 1300 obrazków do nauki, reszta (497) do sprawdzania modelu.
X_nauka, y_nauka = X[:1300], y[:1300]
X_test, y_test = X[1300:], y[1300:]

for strategia in ["losowo", "najmniej_pewne"]:
    print(f"\nStrategia: {strategia}")

    # KROK 3. Na start znamy etykiety tylko 10 obrazków (po jednym z każdej cyfry).
    znane = [list(y_nauka).index(cyfra) for cyfra in range(10)]

    for runda in range(20):
        # KROK 4. Uczymy model na znanych obrazkach i sprawdzamy, ile trafia na teście.
        model = LogisticRegression(max_iter=1000)
        model.fit(X_nauka[znane], y_nauka[znane])
        trafnosc = model.score(X_test, y_test)
        print(f"  {len(znane):3} etykiet -> {trafnosc:.0%} trafień")

        # KROK 5. Wybieramy 10 kolejnych obrazków, których etykiety "kupujemy".
        nieznane = [i for i in range(len(X_nauka)) if i not in znane]
        if strategia == "losowo":
            wybrane = random.sample(nieznane, 10)
        else:
            # model mówi, na ile % jest pewny swojej odpowiedzi; bierzemy 10 najmniej pewnych
            pewnosc = model.predict_proba(X_nauka[nieznane]).max(axis=1)
            wybrane = [nieznane[i] for i in np.argsort(pewnosc)[:10]]
        znane = znane + wybrane
