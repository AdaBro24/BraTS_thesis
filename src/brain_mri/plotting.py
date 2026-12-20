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


# --------------------------------------------------------------------------------------------------
# Thesis figures (A4, \textwidth = 16 cm): 6.3 in wide, fonts >= 9 pt at print size, decimal comma
# --------------------------------------------------------------------------------------------------
from pathlib import Path  # noqa: E402

from matplotlib.ticker import FuncFormatter, ScalarFormatter  # noqa: E402

THESIS_WIDTH = 6.3          # inches, = \textwidth of the thesis template (about 16 cm)
THESIS_ROW = 2.7            # inches of height per row of panels
THESIS_DPI = 300
THESIS_OUT = Path(__file__).resolve().parents[2] / "results" / "latex_figures"

# one colour per segmentation model, the same in every figure (order = order in the thesis tables)
SEG_MODELS = ["U-Net 2D", "Attention U-Net", "U-Net 3D", "nnU-Net 2D"]
SEG_COLORS = {"U-Net 2D": "#2a78d6", "Attention U-Net": "#1baf7a", "U-Net 3D": "#eb6834", "nnU-Net 2D": "#8a4fd6"}
# missing-modality experiment: R, M and the four generators (S variants)
ARM_COLORS = {"R": "#3d3d3a", "M": "#9a9a95", "S U-Net": "#2a78d6", "S pix2pix": "#eb6834", "S ResViT": "#1baf7a", "S dyfuzja": "#8a4fd6"}
CLASS_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]    # NETC, SNFH, ET, RC


def use_thesis_style() -> None:
    """SciencePlots + print sizes: panel titles 11 pt, axis labels 10 pt, ticks and legend 9 pt."""
    use_science_style()
    plt.rcParams.update(
        {
            "font.size": 9, "axes.titlesize": 11, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
            "legend.fontsize": 9, "figure.titlesize": 11, "axes.linewidth": 0.8, "lines.linewidth": 1.4,
            "xtick.major.size": 3.5, "ytick.major.size": 3.5, "xtick.minor.size": 2.0, "ytick.minor.size": 2.0,
            "xtick.major.width": 0.8, "ytick.major.width": 0.8, "legend.frameon": False, "axes.unicode_minus": True,
            "figure.dpi": 100, "savefig.dpi": THESIS_DPI, "legend.handlelength": 1.8, "legend.columnspacing": 1.3,
        }
    )


def comma(value: float, digits: int = 2, signed: bool = False) -> str:
    """Number with a decimal comma (Polish typography), e.g. comma(0.7, 2) -> '0,70'."""
    return f"{value:{'+' if signed else ''}.{digits}f}".replace(".", ",").replace("-", "\u2212")


class _CommaFormatter(ScalarFormatter):
    def __call__(self, x, pos=None):
        label = super().__call__(x, pos)
        # inside mathtext a bare comma gets punctuation spacing ("0, 8"); "{,}" keeps it tight
        return label.replace(".", "{,}") if "$" in label else label.replace(".", ",")


def comma_ticks(fig) -> None:
    """Decimal comma on all numeric axes of `fig` (categorical axes are left untouched)."""
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            fmt = axis.get_major_formatter()
            if axis.get_scale() == "log":
                axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
            elif isinstance(fmt, ScalarFormatter):
                axis.set_major_formatter(_CommaFormatter())


def save_thesis(fig, name: str, out_dir: Path | None = None) -> Path:
    """Decimal commas, then PNG 300 dpi with a tight bounding box (legends below the axes are included)."""
    comma_ticks(fig)
    out = Path(out_dir or THESIS_OUT)
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    fig.savefig(path, dpi=THESIS_DPI, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("saved:", path.name)
    return path


def legend_below(fig, handles=None, labels=None, ncol: int = 4, gap: float = 0.0):
    """One shared legend under the figure (never covers data)."""
    kw = {} if handles is None else {"handles": handles, "labels": labels}
    return fig.legend(loc="upper center", bbox_to_anchor=(0.5, gap), ncol=ncol, **kw)
