# uni-safe-entry
## Benchmark modeli (klasyfikacja ubioru)

Struktura danych — każdy element ubioru to osobne zadanie binarne:

```
data/
  Czapka/
    False/   # zdjęcia bez czapki
    True/    # zdjęcia z czapką
  <Inny_ubior>/
    False/
    True/
```

Porównywane modele (pretrenowane na ImageNet, fine-tuning):
`resnet50`, `efficientnet_b0`, `mobilenet_v3_large`, `convnext_tiny`, `vit_b_16`.

```bash
uv run benchmark.py                                  # wszystkie kategorie, 5 modeli
uv run benchmark.py --categories Czapka --epochs 10
uv run benchmark.py --models resnet50 vit_b_16 --freeze-backbone
uv run benchmark.py --help
```

Podział train/val/test 70/15/15 (stratyfikowany), wybór najlepszej epoki po F1 na walidacji
(early stopping), wynik na zbiorze testowym. Wagi klas wyrównują niezbalansowane dane.

Wyniki trafiają do `results/<timestamp>/`:
- `results.csv` — accuracy, precision, recall, F1, ROC-AUC, macierz pomyłek, czas treningu, latencja, liczba parametrów
- `summary.csv` — średnia po kategoriach dla każdego modelu
- `history.csv` — przebieg treningu per epoka
