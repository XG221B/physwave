"""Publication-grade figure styling for PhysWave (Nature / Genome Research standards)."""
from __future__ import annotations

from pathlib import Path
import re

import matplotlib as mpl
import matplotlib.pyplot as plt

# Colorblind-safe scientific palette (Okabe-Ito / Nature-inspired)
PALETTE = {
    "physwave": "#0072B2",     # Deep blue (primary)
    "case": "#D55E00",         # Vermilion
    "control": "#56B4E9",      # Sky blue
    "adj": "#009E73",          # Bluish green (intrinsic adjusted)
    "comp": "#E69F00",         # Orange (composition-associated)
    "boundary": "#CC79A7",     # Reddish purple
    "neutral": "#6B7280",      # Slate gray
    "dark": "#111827",         # Near-black ink
    "light_bg": "#F8FAFC",     # Subtle panel fill
    "grid": "#E5E7EB",
}

MM_TO_INCH = 1.0 / 25.4
COL_SINGLE = 89 * MM_TO_INCH   # ~3.5 in
COL_DOUBLE = 183 * MM_TO_INCH  # ~7.2 in


def apply_pub_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.titleweight": "bold",
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "pdf.fonttype": 42,      # TrueType editable text in Illustrator/Inkscape
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def save_figure(fig: plt.Figure, stem: str) -> None:
    for ext in ("pdf", "svg", "png"):
        fig.savefig(f"{stem}.{ext}", bbox_inches="tight", dpi=300)
    # The SVG backend leaves spaces before line breaks in multiline path data.
    svg = Path(f"{stem}.svg")
    svg.write_bytes(re.sub(rb"[ \t]+(\r?\n)", rb"\1", svg.read_bytes()))
