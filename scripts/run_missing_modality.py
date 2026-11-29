"""Run notebook 14 once per missing modality (T1CE, T1, T2, FLAIR), one after another.

Usage:  python scripts/run_missing_modality.py            # all four
        python scripts/run_missing_modality.py T1 T2      # only these
The notebook reads the modality from the MM_TARGET environment variable (default T2 when run by hand).
Every stage of the notebook is resumable, so after a crash simply run this script again.
Executed copies (with outputs) go to logs/14_<TARGET>.ipynb; results land in checkpoints/ as usual.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "14_segmentation_missing_modality.ipynb"
LOGS = ROOT / "logs"
ALL = ["T1CE", "T1", "T2", "FLAIR"]


def main():
    targets = [t.upper() for t in sys.argv[1:]] or ALL
    LOGS.mkdir(exist_ok=True)
    for t in targets:
        print(f"\n===== notebook 14, TARGET = {t} =====", flush=True)
        cmd = [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", str(NB),
               "--output", f"14_{t}.ipynb", "--output-dir", str(LOGS),
               "--ExecutePreprocessor.timeout=-1", "--ExecutePreprocessor.kernel_name=python3"]
        r = subprocess.run(cmd, cwd=NB.parent, env={**os.environ, "MM_TARGET": t})
        if r.returncode:
            print(f"TARGET {t} failed (exit {r.returncode}); continuing with the next one", flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "organize_results.py")], cwd=ROOT)


if __name__ == "__main__":
    main()
