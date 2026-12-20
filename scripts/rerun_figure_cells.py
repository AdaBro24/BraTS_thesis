"""Run selected code cells of a notebook (no training) so its figures are redrawn in the SciencePlots style.

Usage: python scripts/rerun_figure_cells.py <notebook-stem> <cell,cell,...> [preset-code]
Cells run in order in one namespace, with cwd = notebooks/ (as when launched from Jupyter).
Cells that train (``.fit(``) must not be listed: checkpoints stay untouched.
"""
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
stem, cells = sys.argv[1], [int(c) for c in sys.argv[2].split(",")]
nb = json.loads((ROOT / "notebooks" / f"{stem}.ipynb").read_text(encoding="utf-8"))
os.chdir(ROOT / "notebooks")
ns = {"__name__": "__main__", "display": print}
if len(sys.argv) > 3:
    exec(sys.argv[3], ns)   # optional preset (e.g. variables defined by skipped training cells)
for i in cells:
    src = "".join(nb["cells"][i]["source"]).replace("NUM_WORKERS = 2", "NUM_WORKERS = 0")   # no worker processes (spawn problems on Windows)
    if ".fit(" in src:
        raise SystemExit(f"cell {i} trains; refusing to run it")
    print(f"--- cell {i}", flush=True)
    exec(compile(src, f"{stem}[{i}]", "exec"), ns)
print("done")
