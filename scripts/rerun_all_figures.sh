#!/usr/bin/env bash
# Redraw every figure in the SciencePlots style from existing checkpoints (no retraining) and write the CSVs.
cd "$(dirname "$0")/.."
mkdir -p logs
step() { echo "=== $(date +%T) $*"; "$@" || echo "!!! FAILED: $*"; }
nb() { step python -m jupyter nbconvert --ExecutePreprocessor.kernel_name=python3 --to notebook --execute --ExecutePreprocessor.timeout=-1 "notebooks/$1.ipynb" --output "$1.ipynb" --output-dir logs; }

# Only the notebooks used in the thesis: segmentation (02, 03, 08), generation (04, 05, 11, 12), missing modality (14)
step python scripts/rerun_figure_cells.py 02_training 2,4,17,18,30,32 "from brain_mri.models.metrics import CLASS_NAMES"
step python scripts/rerun_figure_cells.py 03_nnunet_2d 2,4,15,17,19 "TRAINER='nnUNetTrainer_50epochs'; from pathlib import Path; PRED_DIR=Path(r'E:\\abronikowski\\nnunet\\predictions\\test_2d')"
step python scripts/rerun_figure_cells.py 04_modality_synthesis 2,4,6,12,14
step python scripts/rerun_figure_cells.py 05_pix2pix_synthesis 2,4,6,12,14
nb 11_diffusion_synthesis
nb 12_resvit_synthesis
step python scripts/run_missing_modality.py
step python scripts/make_all_figures.py
echo "=== ALL DONE $(date +%T)"
