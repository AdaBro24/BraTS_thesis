# Czy syntetyczne obrazy generowane z masek poprawiają segmentację rzadkich klas w BraTS 2024? Kontrolowane porównanie z nadreprezentacją rzadkich przykładów

> **Status: szkic.** Sekcje 1–4 są gotowe. Wyniki (sekcja 5) i dyskusja (sekcja 6) mają wartości `[TBD]`, które trzeba uzupełnić po uruchomieniu `notebooks/09_synthetic_rare_classes.ipynb`. Żadna liczba w tym pliku nie pochodzi z pełnego eksperymentu.
> Bibliografię (sekcja 8) trzeba zweryfikować: wpisy zebrano z wyników wyszukiwania i abstraktów, bez czytania pełnych tekstów.

## Streszczenie

Segmentacja guzów glejaka po leczeniu (BraTS 2024) obejmuje dwie klasy, które zajmują ok. 0,15% voxeli i występują w ok. 20% plastrów: guz wzmacniający się (ET) i jamę pooperacyjną (RC). Sprawdzamy, czy augmentacja syntetycznymi obrazami MRI generowanymi z map etykiet poprawia ich segmentację. Generator to warunkowy GAN typu pix2pix pracujący w trybie inpaintingu: wstawia syntetyczny guz w mózg innego pacjenta i rysuje cztery modalności tylko w obszarze edycji. Etykiety są dokładne z konstrukcji. Porównujemy cztery warianty treningu 2D U-Netu przy identycznej liczbie kroków: (A) dane rzeczywiste, (B) dane rzeczywiste z nadreprezentacją i augmentacją rzeczywistych plastrów ET/RC, (C) dane rzeczywiste z syntetycznymi, (D) wyłącznie dane syntetyczne. Wariant B oddziela efekt samego zwiększenia udziału rzadkich przykładów od efektu syntetycznych obrazów. Oceniamy na poziomie pacjenta (Dice, HD95, testy Wilcoxona, dwa ziarna losowe). Wyniki: `[TBD]`.

## 1. Wprowadzenie

Zbiór BraTS 2024 dla glejaków po leczeniu dodał do etykiet NETC, SNFH i ET czwartą klasę: jamę pooperacyjną (RC) [1]. Klasy ET i RC są rzadkie, drobne i trudne do rozróżnienia od sąsiednich struktur (np. RC od NETC, cienkie wzmocnienie brzegowe jamy nie jest ET [1]), więc sieci uczone na pełnych danych często je pomijają.

Naturalną odpowiedzią jest augmentacja syntetycznymi danymi. Takie podejście jest już dobrze opisane i działa w praktyce: zwycięskie zespoły BraTS 2023 i 2024 używały GAN-ów wstawiających syntetyczne guzy do zdrowych skanów [4]. Mniej wiadomo o dwóch rzeczach, którymi zajmuje się ta praca:

1. **Skąd bierze się zysk?** W wielu pracach porównuje się dane rzeczywiste z rzeczywistymi plus syntetycznymi. Zysk może wynikać z samego zwiększenia udziału rzadkich klas w batchach, a nie z syntetycznych *obrazów*. Wprowadzamy kontrolę B, która to rozdziela.
2. **Czy syntetyczne obrazy niosą informację o guzie?** Wariant D (tylko syntetyczne) mierzy to bezpośrednio.

**Wkład:** (i) kontrolowane porównanie z kontrolą nadreprezentacji, (ii) analiza osobno dla rzadkich klas ET i RC z klasą RC włącznie, (iii) ocena na poziomie pacjenta z testami statystycznymi. Nie twierdzimy, że metoda jest nowa.

## 2. Prace powiązane

- **GAN-y z etykiet do obrazu.** Shin i in. [2] trenują pix2pix, aby generować multiparametryczne MRI z map guza (BraTS 2015), i pokazują poprawę segmentacji przy augmentacji. Foroozandeh i Eklund [3] łączą generator map etykiet z SPADE (BraTS 2018). TumorGAN [5] buduje nowe pary obraz–etykieta, łącząc zmiany i kontury mózgu z dwóch skanów.
- **Wstawianie guzów do zdrowych skanów w BraTS.** Zespół "Faking It" użył GliGAN (generator oparty na Swin UNETR) i wygrał BraTS 2023 oraz 2024 w zadaniu po leczeniu, które zawiera RC [4]. Praca ta jest najbliższa tematycznie, ale dotyczy dużych ansambli i 3D, a nie izolowanego efektu na rzadkie klasy.
- **Modele dyfuzyjne.** Med-DDPM [6] generuje 3D MRI warunkowane maskami i raportuje poprawę segmentacji. Wyniki w podziale na podklasy nie były dla nas dostępne.
- **Co nie jest jasne w literaturze (według naszego przeszukania).** Nie znaleźliśmy pracy, która (a) stosowałaby kontrolę nadreprezentacji rzadkich klas, (b) raportowała efekt osobno dla RC. Przegląd był ograniczony do wyszukiwarki, więc może coś pominąć.

## 3. Dane

BraTS 2024, zadanie glejaków po leczeniu. Cztery modalności (T1, T1ce, T2, FLAIR), etykiety: 1 NETC, 2 SNFH, 3 ET, 4 RC. Obrazy z-scorowane, tło równe 0. Podział na pacjentów bez przecieku (kilka skanów na pacjenta): 936 skanów trening, 216 walidacja, 198 test. Regiony: WT = {1,2,3}, TC = {1,3}, ET = {3}, RC = {4}. Plaster uznawany za źródło rzadkiej klasy, jeśli ma ≥ 30 px ET lub RC.

## 4. Metoda

### 4.1 Generator mask → obraz

Warunkowy GAN pix2pix z dyskryminatorem PatchGAN, w wersji inpaintingu. Wejście generatora (10 kanałów): mózg dawcy z wymazanym obszarem (4), mapa etykiet guza w kodowaniu one-hot (4), maska obszaru edycji (1), maska mózgu (1). Wyjście: cztery modalności. Obraz złożony `brain · (region · fake + (1 − region) · donor)` trafia do dyskryminatora, więc kara obejmuje też szwy na brzegu obszaru. Uczenie jest samonadzorowane na rzeczywistych plastrach: obszar edycji to guz rozszerzony o 3–10 px plus losowe koła. Funkcja straty: BCE adwersarialne + 100 · (ważone L1 w obszarze, waga 1+4 na tkance guza, + 1 − SSIM w obszarze). Wybieramy checkpoint z najlepszym SSIM w obszarze na walidacji.

### 4.2 Generowanie syntetycznych plastrów

Dla plastra źródłowego z ET lub RC bierzemy jego mapę etykiet i plaster dawcy z innego pacjenta (guz ≤ 1500 px, mózg ≥ 6000 px, stosunek pól mózgu 0,75–1,33). Mapę etykiet przekształcamy afinicznie (obrót ±25°, skala 0,85–1,2, odbicie) i przenosimy w losowe miejsce wewnątrz mózgu dawcy (≥ 90% guza musi pozostać w mózgu). Obszar edycji to suma starego i nowego guza, rozszerzona o 5 px. Generujemy 20 000 plastrów. **Etykiety są dokładne z konstrukcji**, ponieważ są wejściem generatora.

### 4.3 Warianty treningu

Wszystkie warianty używają tego samego 2D U-Netu (4 kanały wejścia, 5 poziomów, 64 filtry bazowe), straty DiceCE, AdamW (lr 3e-4), harmonogramu cosine, 6 epok po 1000 batchy po 32 plastry. Mieszanie 70/30 przez WeightedRandomSampler. Najlepsza epoka według Dice na walidacji.

| Wariant | Dane | Rola |
|---|---|---|
| A | rzeczywiste | baseline |
| B | 70% rzeczywistych + 30% rzeczywistych plastrów ET/RC z augmentacją | kontrola nadreprezentacji |
| C | 70% rzeczywistych + 30% syntetycznych | testowana metoda |
| D | tylko syntetyczne | test wiarygodności obrazów |

Ziarna losowe: 0 i 1 (D tylko 0). Główne porównanie: C vs B dla klas ET i RC.

### 4.4 Ocena

Segmentacja całych wolumenów testowych. Dla każdego pacjenta Dice i HD95 dla WT, TC, ET, RC. Konwencja BraTS dla pustych masek: obie puste → Dice 1, HD95 0; jedna pusta → Dice 0, HD95 374. Wyniki uśredniane po ziarnach. Testy Wilcoxona (sparowane, C–A, C–B, B–A) na pacjentach, u których dana klasa występuje w prawdzie terenowej.

## 5. Wyniki

`[TBD]` — uzupełnić z `checkpoints/synth09_per_patient.csv` i wykresów `synth09_test_dice.png`, `synth09_training_curves.png`.

- Tabela 1: Dice (średnia ± odchylenie, pacjenci z klasą obecną) dla A, B, C, D × WT, TC, ET, RC.
- Tabela 2: HD95, jak wyżej.
- Tabela 3: wartości p testów Wilcoxona C–A, C–B, B–A oraz rozmiar efektu.
- Rys. 1: przykłady syntetycznych plastrów (`synth09_synthetic_examples.png`) i rekonstrukcje generatora (`synth09_gan_examples.png`).
- Rys. 2: krzywe uczenia GAN i segmenterów.

## 6. Dyskusja

`[TBD]` — struktura do wypełnienia po wynikach:

- Czy C > B na ET/RC? Jeśli tak, syntetyczne obrazy wnoszą coś ponad nadreprezentację. Jeśli C ≈ B > A, korzyść daje wyłącznie zmiana składu batchy.
- Co mówi D względem A? Bardzo niskie D wskazuje na niską wiarygodność generowanych guzów.
- Czy efekt jest różny dla ET i RC? RC to duża struktura o wyraźnej granicy, ET jest cienkie i rozproszone.
- Dyskusja HD95: poprawa Dice bez poprawy HD95 oznacza zwykle mniej fałszywych braków, ale nie lepszą granicę.

## 7. Ograniczenia

- Generator to 2D pix2pix z funkcją straty L1/SSIM, która sprzyja gładkim teksturom i małej różnorodności. Jakość generatora ogranicza interpretację wariantu C.
- W zbiorze testowym jest niewielu pacjentów z ET lub RC, więc moc statystyczna jest ograniczona.
- Dwa ziarna losowe to mało do oszacowania wariancji treningu.
- Segmentacja 2D, jeden zbiór, brak walidacji zewnętrznej.
- Nie porównujemy z modelami dyfuzyjnymi ani generatorami 3D.

## 8. Bibliografia (do weryfikacji)

[1] de Verdier M. C. i in., *The 2024 Brain Tumor Segmentation (BraTS) Challenge: Glioma Segmentation on Post-treatment MRI*, arXiv:2405.18368, 2024.
[2] Shin H.-C. i in., *Medical Image Synthesis for Data Augmentation and Anonymization using Generative Adversarial Networks*, SASHIMI 2018, arXiv:1807.10225.
[3] Foroozandeh M., Eklund A., *Synthesizing brain tumor images and annotations by combining progressive growing GAN and SPADE*, arXiv:2009.05946.
[4] Zespół "Faking It" i współautorzy, *Improved Multi-Task Brain Tumour Segmentation with Synthetic Data Augmentation*, arXiv:2411.04632 (autorów i dokładne wyniki sprawdzić w pracy); zob. też arXiv:2411.17617.
[5] *TumorGAN*, Sensors 2020 (dane wydawnicze do uzupełnienia).
[6] Dorjsembe Z. i in., *Conditional Diffusion Models for Semantic 3D Brain MRI Synthesis* (Med-DDPM), arXiv:2305.18453 (autorów sprawdzić).
[7] Isola P., Zhu J.-Y., Zhou T., Efros A. A., *Image-to-Image Translation with Conditional Adversarial Networks*, CVPR 2017.
