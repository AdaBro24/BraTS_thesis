# Protokół ewaluacji (jedna definicja metryk dla całej pracy)

Wszystkie tabele i wykresy w `results/` liczone są według poniższego protokołu. Metryki są zaimplementowane w jednym
miejscu, `src/brain_mri/models/region_metrics.py` (`dice_binary`, `hd95_binary`, `scan_rows`), i tej samej funkcji
używają notebooki 08–14 oraz `scripts/evaluate_baselines.py`.

## Zbiór testowy
- 198 pacjentów (podział na poziomie pacjentów, `data_splits.json`), cały wolumen 3D każdego pacjenta, nie pojedyncze plastry.
- Liczba pacjentów, u których region występuje w masie referencyjnej: WT 198, TC 151, ET 151, RC 157.

## Regiony (BraTS 2024, glejaki po leczeniu)
| Region | Etykiety | Znaczenie |
|---|---|---|
| WT | 1, 2, 3 | cały guz (NCR + ED + ET) |
| TC | 1, 3 | rdzeń guza (NCR + ET) |
| ET | 3 | guz wzmacniający się |
| RC | 4 | jama pooperacyjna |

## Dice i HD95 dla jednego pacjenta i jednego regionu
- Dice = 2 |P ∩ G| / (|P| + |G|); gdy P i G są puste, Dice = 1.
- HD95 = 95. percentyl symetrycznych odległości powierzchniowych (woksele 1 mm); gdy obie maski są puste, HD95 = 0;
  gdy pusta jest tylko jedna, HD95 = 374 (kara BraTS).

## Agregacja
- **present** (główna): średnia po pacjentach, u których region występuje w masie referencyjnej. Tak liczone są
  tabele `segsynth14_summary.csv`, `baselines_summary.csv` i wszystkie wykresy słupkowe Dice.
- **all** (konwencja BraTS): średnia po wszystkich pacjentach, z konwencją pustych masek. Kolumny `dice_all` w
  `baselines_summary.csv`; tak liczone są też wykresy `pipeline_*` (grupa 01).
- Warianty uczone z 2 ziarnami (seed 0, 1): wartości pacjenta są uśredniane po ziarnach przed agregacją po pacjentach.
  Test statystyczny uogólnia więc na nowych pacjentów, ale nie na losowość treningu (2 ziarna to za mało na jej oszacowanie).

## Inferencja
- Modele 2D (2D U-Net, Attention U-Net i segmentery z notebooków 09–14): plaster po plasterku, predykcja = argmax.
- 3D U-Net: okno przesuwne 96³, nakładanie 0,5, wagi gaussowskie.
- nnU-Net 2d: zapisane predykcje, przycięte do tego samego zakresu osi Z (`patients_z_boundaries.json`).

## Dice używany w trakcie treningu (nie porównywać z wynikami testowymi)
`Trainer.validate_epoch` liczy globalny Dice po klasach (NCR, ED, ET, RC) zsumowany po całym zbiorze walidacyjnym
(plastry albo fragmenty 3D) i bierze ich średnią. Służy tylko do wyboru najlepszego checkpointu i do krzywych uczenia.
Dla nnU-Net jest to „pseudo Dice" z logu treningu, a jego strata ma inną skalę (Dice + CE, wartości ujemne).

## Co zastąpiono
Notebooki 02, 03 i 08 podawały wcześniej globalny Dice po klasach (suma wokseli po całym zbiorze testowym). To inna
metryka niż Dice po pacjentach, więc te wykresy (`test_dice*.png`, `test_dice_unet3d_vs_2d.png`) zastąpiono
`baselines_test_dice.png`, liczonym z `baselines_per_patient.csv` według protokołu powyżej.

## Różnice w budżecie treningu między eksperymentami
Dice jest liczony tak samo wszędzie, ale segmentery trenowano różnie długo, więc wyników z różnych eksperymentów nie
należy porównywać wprost:

| Eksperyment | Epok segmentera (po 1000 batchy) |
|---|---|
| 09 (rzadkie klasy), 10 (transplant), 13 (T1CE, starszy bieg) | 6 |
| 14, T1CE, T1, T2, FLAIR | 15 |

## Jakość syntezy (SSIM, PSNR, MAE)
Jedno spójne źródło to `segsynth14_<modalność>_generator_quality.csv` z notebooka 14: cztery generatory na tych samych
plastrach testowych, miara w obrębie maski mózgu (osobno: zdrowy mózg, guz WT, ET, RC), diffusion z 10 krokami DDIM.
Tabele z notebooków 04, 05, 11, 12 (grupa 02) są wcześniejszymi, osobnymi ewaluacjami (m.in. diffusion z 20 krokami) i nie
służą do porównań między generatorami.

## Skąd wykresy
Każdy wykres w `results/` jest rysowany ze zapisanych CSV skryptami z `scripts/` (styl SciencePlots,
`brain_mri.plotting.use_science_style()`). `python scripts/make_all_figures.py` odtwarza je wszystkie. Nowe treningi
zapisują historię do CSV automatycznie (`brain_mri.training.history.save_history`).

## Legacy learning curves (digitised)

The training histories of the 2D U-Net, Attention U-Net, leaky U-Net and of the T1CE
U-Net generator / pix2pix were never saved as tables, and retraining would overwrite the
checkpoints behind all reported results. `scripts/redraw_legacy_curves.py` therefore reads
the curves from the original PNGs (calibrated on grid lines and tick values; originals kept
in `checkpoints/_legacy_png/`), writes `checkpoints/learning_curves*_digitized.csv` and redraws
the figures in the common style. Check against the checkpoints: best epoch identical in all
five runs, best Dice / SSIM within 0.001.

## Statistical tests and diagrams

`scripts/stat_tests.py` -> `checkpoints/stats_baselines.csv`, `stats_missing_modality.csv`
(paired Wilcoxon, alpha = 0.01, no multiple-comparison correction).
`scripts/make_diagrams.py` -> `results/thesis_figures/{architektura,dataset_uml,training_uml}.{png,pdf}`.

## Thesis figures (A4, `\textwidth` = 16 cm)

`scripts/make_thesis_figures.py` (run also by `make_all_figures.py` / `rerun_all_figures.sh`) draws every figure of the
thesis into `results/latex_figures/` under the file names used by `\includegraphics`: 6.3 in wide, panels stacked
vertically, fonts 11/10/9 pt (titles / axis labels / ticks and legend), one legend below the figure, one colour per
model in every figure, Polish labels and decimal comma, PNG 300 dpi. Style helpers: `brain_mri.plotting.use_thesis_style`,
`save_thesis`. Diagrams: `scripts/make_diagrams.py`. `nnunet_1000ep_learning_curves.png` comes from
`checkpoints/nnunet_1000ep_history.csv` (`scripts/extract_histories.py`, log of the default 1000-epoch run).
