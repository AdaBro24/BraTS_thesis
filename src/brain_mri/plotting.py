"""Shared figure style: SciencePlots (https://github.com/garrettj403/SciencePlots).

Uses the 'no-latex' variant, so no LaTeX installation is needed. Call `use_science_style()`
once, at the top of a notebook or script, before creating any figure.
"""

import matplotlib.pyplot as plt
import scienceplots  # noqa: F401  (registers the 'science' styles)

STYLES = ["science", "no-latex"]


def use_science_style(*extra: str) -> None:
    """Activate the SciencePlots style; extra styles (e.g. 'grid', 'bright') are applied on top."""
    plt.style.use([*STYLES, *extra])
