"""Rebuild every table copy and figure in results/ from the CSV files, in the SciencePlots style.

Order: copy tables/figures that cannot be redrawn (organize_results), baselines, other groups, missing modality,
thesis figure, results page. Needs the saved CSVs in checkpoints/ (see docs/evaluation_protocol.md); the MRI example
figure also needs the volumes on D:.

Usage: python scripts/make_all_figures.py
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = [
    "organize_results.py",
    "plot_baselines.py",
    "plot_other_results.py",
    "plot_missing_modality.py",
    "make_modalities_figure.py",
    "build_results_html.py",
    "make_thesis_figures.py",   # thesis figures for A4 / \\textwidth -> results/latex_figures (incl. diagrams)
]

for step in STEPS:
    print(f"\n=== {step}")
    subprocess.run([sys.executable, str(ROOT / "scripts" / step)], cwd=ROOT, check=True)
