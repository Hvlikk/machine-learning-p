# Wyniki wstępne: AL i SSL na CIFAR-10

Materiał na konsultacje. Pełne tabele: [wyniki_cifar10/tabele.md](wyniki_cifar10/tabele.md).

## 1. Ustawienia

- **Embeddingi:** ResNet-50 (ImageNet, `IMAGENET1K_V2`), zamrożony, 2048 cech, normalizacja L2.
- **Klasyfikator:** regresja logistyczna, C = 1000, w każdej iteracji AL trenowana od zera.
- **Protokół:** L0 po 1 przykładzie z klasy, b = 10, B = 500, 10 ziaren, pula 50 000, test 10 000.
- **Strojenie:** tylko na 5 000 próbek odsuniętych z części treningowej (ziarna 100-104). Wybrano C = 1000,
  τ = 0,8, k = 1000.
- **Górna granica** (pełne etykiety): 89,75% accuracy.

## 2. Badania bazowe i metoda autorska: AL

![AUC](wyniki_cifar10/al_auc.png)

![Krzywe uczenia](wyniki_cifar10/al_krzywe_accuracy.png)

| strategia | AUC [%] | acc@100 [%] | acc@500 [%] | etykiet do 80,8% (mediana) |
|---|---|---|---|---|
| **TypiMargin (autorska)** | **81,51** | **79,99** | 85,38 | **130** |
| TypiClust | 79,98 | 78,58 | 83,54 | 170 |
| margin | 79,97 | 77,23 | **85,48** | 170 |
| BADGE | 79,71 | 76,33 | 85,40 | 180 |
| losowy | 78,89 | 76,36 | 83,87 | 200 |
| least confidence | 77,12 | 72,59 | 83,78 | 270 |
| entropia | 75,45 | 71,93 | 82,34 | 375 |
| core-set | 75,29 | 70,01 | 82,61 | 370 (9/10 ziaren) |
| gęstościowa | 73,66 | 66,95 | 82,64 | 420 |

Każda strategia różni się od losowej istotnie (Wilcoxon z poprawką Holma, p < 0,05), ale tylko cztery
na plus. Test Friedmana: p ≈ 1,5·10⁻¹².

### Metoda autorska: TypiMargin

Pulę klastrujemy jak w TypiClust (k = |L| + b) i z każdego z b największych niepokrytych klastrów bierzemy
jedną próbkę, maksymalizującą

`(1 − α) · ranga(typowość) + α · ranga(niepewność margin)`, gdzie `α = log(|L|/C) / log(B/C)`.

Na początku działa więc jak TypiClust, a pod koniec wybiera próbki niepewne, nadal z różnych klastrów.
Motywacją jest hipoteza H2. Harmonogram α ustaliliśmy przed uruchomieniem na CIFAR-10 i nie był strojony.

- AUC wyższe o 1,5 pp od TypiClust i margin oraz o 1,8 pp od BADGE (10/10 ziaren, p = 0,002, bez poprawki
  na wielokrotne porównania).
- Przewaga dotyczy małych i średnich budżetów. Przy n = 500 wynik jest taki sam jak dla margin (p = 0,63).
- Do progu potrzebuje 130 etykiet wobec 200 przy losowaniu (35% mniej).

## 3. SSL

![SSL](wyniki_cifar10/ssl_krzywe.png)

| n | nadzorowany | samouczenie τ | zbalansowane top-k | TypiMargin | TypiMargin + top-k |
|---|---|---|---|---|---|
| 10 | 50,97 | 50,52 | 57,79 | 50,97 | 57,79 |
| 20 | 51,48 | 52,74 | 67,69 | 57,53 | 73,37 |
| 50 | 65,53 | 68,76 | 78,62 | 74,78 | 82,25 |
| 100 | 76,36 | 79,00 | 82,74 | 79,99 | 83,74 |
| 250 | 81,71 | 83,16 | 84,45 | 83,56 | 85,32 |
| 500 | 83,87 | 85,12 | 85,35 | 85,38 | 86,58 |

**Zbalansowane top-k (autorski wariant SSL):** zamiast progu pewności w każdej rundzie bierzemy k
najpewniejszych próbek z każdej przewidzianej klasy.

**Dlaczego próg τ działa słabo:** przy C = 1000 model jest zbyt pewny siebie. Już przy n = 10 próg 0,8
przechodzi ok. 47 tys. próbek, a poprawnych jest tylko 52% pseudoetykiet. Próg prawie niczego nie filtruje.
To wyjaśnienie wynika z liczby i jakości pseudoetykiet; kalibracji nie mierzyliśmy osobno.

## 4. Odpowiedzi wstępne (tylko CIFAR-10)

- **PB1:** tak, ale zależnie od strategii. TypiMargin, TypiClust, margin i BADGE oszczędzają etykiety;
  pozostałe cztery są gorsze od losowania (zgodne z H1).
- **PB2:** najlepsze jest łączenie kryteriów w wersji autorskiej. Sama przynależność do grupy nie wystarcza:
  w każdej grupie są strategie lepsze i gorsze od losowej.
- **H2:** potwierdza się. TypiClust prowadzi przy n ≤ 100, margin od n = 250.
- **PB3:** SSL z top-k wygrywa z najlepszym AL przy n ≤ 250 (np. +10,2 pp przy n = 20), a przy n = 500
  jest remis. Najlepszy wynik daje połączenie AL + SSL (86,58%).
- **H4:** częściowo. Samouczenie z progiem daje przy n = 10 zysk zerowy, a przy n = 20 znikomy.
- **PB5:** pokrycie tłumaczy głównie początek krzywej (TypiClust i TypiMargin pokrywają najlepiej). Nie jest
  regułą: margin i BADGE pokrywają gorzej niż losowanie, a kończą wyżej. Core-set ma najgorsze pokrycie
  średnie i pomija klasy (min. 13 etykiet na klasę wobec 40 przy losowaniu).

![Wybór próbek](wyniki_cifar10/tsne_wybor.png)

## 5. Ograniczenia

- Jeden zbiór, i to łatwy dla modelu z ImageNet. Nie wiadomo, czy ranking się przeniesie (PB4).
- Zbalansowane top-k zakłada zbliżoną liczność klas. CIFAR-10 i walidacja są zbalansowane; przy
  niezbalansowaniu metoda może szkodzić.
- C = 1000 dobrano pod małe budżety. Dla pełnych etykiet jest prawdopodobnie za słaba regularyzacja:
  w pomiarze czasu (poza protokołem, nieużytym do żadnej decyzji) C = 10 na 45 000 próbek dało ok. 91,7%
  wobec 89,75% górnej granicy. Obniża to próg w metryce „etykiet do progu”.
- Warianty AL+SSL policzono dla TypiClust i TypiMargin. TypiClust wybrano jako najlepszą strategię
  z literatury po AUC na teście, przy praktycznym remisie z margin (79,98 vs 79,97).
- TypiMargin nie ma jeszcze ablacji (stałe α, inny harmonogram).
- Klasteryzacja na GPU nie jest w pełni deterministyczna, więc TypiClust i TypiMargin mogą się przy
  powtórzeniu nieznacznie różnić.

## 6. Odstępstwa od planu (etap 3)

- Regresja logistyczna i samouczenie są napisane w PyTorch (GPU) zamiast `LogisticRegression` i
  `SelfTrainingClassifier`. Zgodność ze scikit-learn na danych testowych sprawdza
  `python -m tests.check_against_sklearn` (różnica accuracy po samouczeniu: 0,1 pp).
- Hiperparametry dobrano na odsuniętych 5 000 próbek, a właściwe przebiegi używają całej puli 50 000,
  więc te próbki do niej wracają.
- Nie badaliśmy jeszcze wpływu b ani wielkości L0 (τ i k: tylko na walidacji).

## 7. Do omówienia na konsultacji

1. Czy stroić C pod małe budżety (jak teraz), czy osobno dla górnej granicy?
2. Czy zbalansowane top-k może być drugą metodą autorską mimo założenia o balansie klas?
3. Kolejność dalszych prac: nasza propozycja to CIFAR-100 i 20 Newsgroups, potem ablacja TypiMargin.
