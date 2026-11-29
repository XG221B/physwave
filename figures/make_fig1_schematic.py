"""Generate Figure 1: PhysWave Methodological Overview & Exact Bandpass Transfer Curves."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from plot_style import PALETTE, apply_pub_style, save_figure

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "figures"


def main() -> None:
    apply_pub_style()
    fig = plt.figure(figsize=(7.6, 5.1))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.25], hspace=0.42, wspace=0.42)

    # --- Panel A: Conceptual Workflow Banner (spanning top row) ---
    ax_a = fig.add_subplot(gs[0, :])
    ax_a.set_xlim(0, 100)
    ax_a.set_ylim(0, 26)
    ax_a.axis("off")
    ax_a.set_title(
        "a   PhysWave workflow: alignment-free multi-scale spatial remodeling inference",
        loc="left",
        pad=6,
        fontsize=9,
    )

    boxes = [
        (0.6, 2.5, 17.6, 21, "#EFF6FF", PALETTE["physwave"],
         "1. Unaligned Cohort\n(Case vs. Control)",
         [
             "• Heterog. slides",
             "• Patient & sections",
             r"• Physical coords ($\mu$m)",
             "• Composition $C$",
         ]),
        (20.9, 2.5, 17.6, 21, "#F0FDF4", PALETTE["adj"],
         "2. Physical Diffusion\n" + r"Operator $L$ ($\mu\mathrm{m}^{-2}$)",
         [
             "• Finite-volume mesh",
             r"• $L = M^{-1/2} S M^{-1/2}$",
             "• No-flux holes/edges",
             "• Shared Chebyshev",
         ]),
        (41.2, 2.5, 17.6, 21, "#FFFBEB", PALETTE["comp"],
         "3. Orthogonal Split\n" + r"$E_{\mathrm{tot}} = E_{\mathrm{comp}} + E_{\mathrm{adj}}$",
         [
             r"• $U_m = \mathrm{orth}(F_m C)$",
             "• Exact invariance:",
             r"  $E_{\mathrm{adj}}(y{+}C\beta)=E_{\mathrm{adj}}(y)$",
             r"• Boundary collar $D_\partial$",
         ]),
        (61.5, 2.5, 17.6, 21, "#FDF2F8", PALETTE["boundary"],
         "4. Analytic Null\nMoments & Traces",
         [
             r"• Exact $\mu_\pi, \sigma_\pi^2$",
             "• HF-nugget ($p{=}2$)",
             "• Fast trace cache",
             r"• Amortized $O(n)$/gene",
         ]),
        (81.8, 2.5, 17.6, 21, "#FEF2F2", PALETTE["case"],
         "5. Patient-Level\nCohort Inference",
         [
             "• 1 patient = 1 unit",
             "• Exact randomization",
             "• EB moderation",
             "• Scale contrasts",
         ]),
    ]

    for x, y, w, h, fc, ec, title, bullets in boxes:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.35,rounding_size=1.0",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.15,
        )
        ax_a.add_patch(patch)
        ax_a.text(
            x + w / 2,
            y + h - 1.4,
            title,
            ha="center",
            va="top",
            fontsize=6.8,
            fontweight="bold",
            color=ec,
            linespacing=1.2,
        )
        y_line = y + h - 9.0
        for b in bullets:
            ax_a.text(
                x + 0.8,
                y_line,
                b,
                ha="left",
                va="top",
                fontsize=6.0,
                color=PALETTE["dark"],
            )
            y_line -= 3.2

    for x_arr in (18.6, 38.9, 59.2, 79.5):
        ax_a.annotate(
            "",
            xy=(x_arr + 1.9, 13.0),
            xytext=(x_arr, 13.0),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["dark"], lw=1.15),
        )

    # --- Panel B: Exact Physical Wavelength Bandpass Filters h_m(lambda) ---
    ax_b = fig.add_subplot(gs[1, 0])
    wavelengths_um = [150.0, 400.0, 1000.0]
    labels = ["Micro (150 µm)", "Meso (400 µm)", "Macro (1000 µm)"]
    colors = [PALETTE["case"], PALETTE["physwave"], PALETTE["adj"]]
    lam = np.logspace(-5.6, -1.8, 500)
    for ell, lbl, col in zip(wavelengths_um, labels, colors):
        t_m = (ell / (2.0 * np.pi)) ** 2
        h_val = np.e * t_m * lam * np.exp(-t_m * lam)
        ax_b.plot(lam, h_val, label=lbl, color=col, lw=1.6)
        peak_lam = 1.0 / t_m
        ax_b.axvline(peak_lam, color=col, ls=":", lw=0.85, alpha=0.75)
    ax_b.set_xscale("log")
    ax_b.set_xlabel(r"Physical eigenvalue $\lambda$ ($\mu\mathrm{m}^{-2}$)")
    ax_b.set_ylabel(r"Filter gain $h_m(\lambda)$")
    ax_b.set_ylim(0, 1.32)
    ax_b.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_b.set_title("b   Physical bandpass filters", loc="left", fontsize=8.5, pad=6)
    ax_b.legend(loc="upper center", ncol=1, fontsize=6.2, frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=0.9)

    # --- Panel C: Exact Band-Space Orthogonal Projection Geometry ---
    ax_c = fig.add_subplot(gs[1, 1])
    ax_c.set_xlim(-0.1, 4.4)
    ax_c.set_ylim(-0.35, 4.15)
    ax_c.axis("off")
    ax_c.set_title("c   Band-space decomposition", loc="left", fontsize=8.5, pad=6)
    # Composition subspace line
    ax_c.plot([0.1, 4.1], [0.45, 0.45], color=PALETTE["comp"], lw=2.2)
    ax_c.text(
        4.1,
        0.10,
        r"$\mathrm{col}(F_m C)$ (Composition basis)",
        ha="right",
        fontsize=6.5,
        color=PALETTE["comp"],
        fontweight="bold",
    )
    # Vectors v, P_m v, (I-P_m)v
    ax_c.annotate("", xy=(2.85, 2.55), xytext=(0.4, 0.45), arrowprops=dict(arrowstyle="-|>", color=PALETTE["dark"], lw=1.7))
    ax_c.text(0.57, 1.87, r"$v = F_m y$", fontsize=7.5, fontweight="bold", color=PALETTE["dark"])
    ax_c.annotate("", xy=(2.85, 0.45), xytext=(0.4, 0.45), arrowprops=dict(arrowstyle="-|>", color=PALETTE["comp"], lw=1.7))
    ax_c.text(1.62, 0.62, r"$P_m v$ ($E_m^{\mathrm{comp}}$)", ha="center", fontsize=6.8, color=PALETTE["comp"])
    ax_c.annotate("", xy=(2.85, 2.55), xytext=(2.85, 0.45), arrowprops=dict(arrowstyle="-|>", color=PALETTE["adj"], lw=1.9))
    ax_c.text(
        3.02,
        1.52,
        r"$(I{-}P_m)v$" + "\n" + r"($E_m^{\mathrm{adj}}$)",
        ha="left",
        va="center",
        fontsize=6.8,
        color=PALETTE["adj"],
        fontweight="bold",
    )
    # Right-angle square
    ax_c.plot([2.65, 2.65, 2.85], [0.45, 0.65, 0.65], color=PALETTE["dark"], lw=0.85)
    ax_c.text(
        0.12,
        4.00,
        r"$E_m^{\mathrm{tot}} = E_m^{\mathrm{comp}} + E_m^{\mathrm{adj}}$" + "\n" + r"$E_m^{\mathrm{adj}}(y+C\beta) \equiv E_m^{\mathrm{adj}}(y)$",
        fontsize=6.8,
        va="top",
        bbox=dict(boxstyle="round,pad=0.35", fc=PALETTE["light_bg"], ec=PALETTE["grid"]),
    )

    # --- Panel D: Taxonomy of Differential Spatial Tasks ---
    ax_d = fig.add_subplot(gs[1, 2])
    ax_d.axis("off")
    ax_d.set_title("d   Representative ST methods", loc="left", fontsize=8.5, pad=6)
    methods = ["Pseudobulk", "SPARK-X/nnSVG", "Celina", "TESSERA", "DESpace2", "STcompare", "SPADE", "PhysWave"]
    caps = ["Cohort", "NoAlign", "NoClust", "Phys-µm", "Deconf", "Bndry"]
    mat = np.array([
        [1.0, 1.0, 1.0, 0.0, 0.5, 0.0],
        [0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 1.0, 0.0, 1.0, 0.0],
        [1.0, 1.0, 1.0, 0.0, 0.5, 0.0],
        [1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 0.5, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    ])
    ax_in = ax_d.inset_axes([0.36, 0.08, 0.63, 0.84])
    cmap = plt.matplotlib.colors.ListedColormap(["#FEE2E2", "#FEF3C7", "#D1FAE5"])
    ax_in.imshow(mat, cmap=cmap, aspect="auto", vmin=0, vmax=1)
    ax_in.set_xticks(range(len(caps)))
    ax_in.set_xticklabels(caps, rotation=38, ha="right", fontsize=6.4)
    ax_in.set_yticks(range(len(methods)))
    ax_in.set_yticklabels(methods, fontsize=6.6)
    ax_in.get_yticklabels()[-1].set_fontweight("bold")
    ax_in.get_yticklabels()[-1].set_color(PALETTE["physwave"])
    for i in range(len(methods)):
        for j in range(len(caps)):
            val = mat[i, j]
            if val == 1.0:
                sym, col = "✓", "#065F46"
            elif val == 0.5:
                sym, col = "~", "#92400E"
            else:
                sym, col = "×", "#991B1B"
            ax_in.text(j, i, sym, ha="center", va="center", fontsize=7.5, fontweight="bold", color=col)
    for spine in ax_in.spines.values():
        spine.set_visible(True)
        spine.set_color("#CBD5E1")
        spine.set_linewidth(0.6)

    save_figure(fig, str(OUT_DIR / "fig1_method_overview"))
    plt.close(fig)
    print("FIG1_POLISHED:", OUT_DIR / "fig1_method_overview.png")


if __name__ == "__main__":
    main()
