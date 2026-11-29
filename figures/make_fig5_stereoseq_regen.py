"""Generate Figure 5: Stereo-seq Axolotl Brain Regeneration (STDS0000056, 52,909 cells, 26 author cell types).
Reads 100% real measured outputs from results/stereoseq_stds0000056_*.json.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory

from plot_style import PALETTE, apply_pub_style, save_figure

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
OUT_DIR = ROOT / "figures"


def _short_gene(name: str) -> str:
    if "AMEX60DD052945" in name or "PGAM2" in name:
        return "PGAM2*"
    if "|" in name:
        left = name.split("|")[0].strip()
        if left and left.lower() != "nan":
            return left.replace("[hs]", "").replace("[nr]", "").strip()[:14]
        return name.split("|")[-1].strip()[:14]
    return name[:14]


def main() -> None:
    apply_pub_style()
    ssum = json.loads((RES_DIR / "stereoseq_stds0000056_summary.json").read_text(encoding="utf-8"))
    sfull = json.loads((RES_DIR / "stereoseq_stds0000056_physwave.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(7.8, 7.3))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.02, 1.08], hspace=0.42, wspace=0.35)

    # --- Panel A: Exact 26-Author-Cell-Type Composition Share across Physical Scales ---
    ax_a = fig.add_subplot(gs[0, 0])
    sc_df = pd.DataFrame(ssum["scale_comp_share"])
    sub_all = sc_df[sc_df["group"] == "all"].sort_values("wavelength_um")
    wls = sub_all["wavelength_um"].to_numpy(float)
    qs = np.vstack(sub_all["comp_share_q10_q25_median_q75_q90"].to_list()) * 100.0
    xa = np.arange(len(wls))

    ax_a.fill_between(xa, qs[:, 0], qs[:, 4], color=PALETTE["comp"], alpha=0.18, label="10th–90th pct")
    ax_a.fill_between(xa, qs[:, 1], qs[:, 3], color=PALETTE["comp"], alpha=0.38, label="IQR (25th–75th)")
    ax_a.plot(xa, qs[:, 2], color=PALETTE["case"], marker="o", lw=2.0, label="Median (2,000 genes)")
    for i, med in enumerate(qs[:, 2]):
        ax_a.text(i, med + 2.5, f"{med:.2f}%", ha="center", fontsize=6.8, fontweight="bold", color=PALETTE["dark"])
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(["150 µm\n(micro)", "400 µm\n(meso)", "1,000 µm\n(macro)"])
    ax_a.set_ylabel(r"26-cell-type composition share $E_{\mathrm{comp}}/E_{\mathrm{tot}}$ (%)")
    ax_a.set_ylim(0, max(qs[:, 4])*1.18)
    ax_a.set_title("a   Exact 26-cell-type composition split", loc="left", fontsize=8.3)
    ax_a.legend(loc="upper left", fontsize=5.8, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    # Panel B displays the smallest band-wise adjusted value for each gene.
    ax_b = fig.add_subplot(gs[0, 1])
    en_bands = pd.DataFrame(sfull["primary"]["energy"]["bands"])
    # Take best EB BH per gene across the 3 wavelengths
    best = en_bands.sort_values(["eb_bh", "eb_p", "wavelength"]).drop_duplicates("gene").copy()
    bx = best["eb_t"].to_numpy(float)
    by = -np.log10(np.clip(best["eb_bh"].to_numpy(float), 1e-6, 1.0))
    sig = best["eb_bh"] < 0.05
    ax_b.scatter(bx[~sig], by[~sig], s=7, color="#CBD5E1", alpha=0.55, rasterized=True)
    wl_colors = {150.0: PALETTE["case"], 400.0: PALETTE["physwave"], 1000.0: PALETTE["adj"]}
    for wl, col in wl_colors.items():
        m = sig & (best["wavelength"] == wl)
        if m.any():
            ax_b.scatter(bx[m], by[m], s=20, color=col, alpha=0.92, label=f"{int(wl)} µm (n={int(m.sum())})")
    ax_b.axhline(-np.log10(0.05), color="#111827", ls="--", lw=0.85, label="EB BH-FDR = 0.05")
    ax_b.axvline(0.0, color="#94A3B8", ls=":", lw=0.8)

    strongest = best.loc[best.eb_bh.idxmin()]
    ax_b.annotate(_short_gene(strongest.gene), (strongest.eb_t, -np.log10(strongest.eb_bh)),
                  xytext=(5, 2), textcoords="offset points", fontsize=6.2, color=PALETTE["dark"])
    ax_b.set_xscale("symlog", linthresh=10)
    ax_b.set_xlim(bx.min()*1.65, bx.max()*1.4)
    ticks = [v for v in (-100, -30, -10, 0, 10, 30, 100) if bx.min() <= v <= bx.max()]
    ax_b.set_xticks(ticks, [str(v) for v in ticks])
    ax_b.set_xlabel(r"Moderated $t$, 15 vs 2 DPI (symmetric log scale)")
    ax_b.set_ylabel(r"$-\log_{10}$(smallest band-wise BH $q$)")
    ax_b.set_ylim(-0.05, max(by)*1.18)
    ax_b.set_title(f"b   Band-wise BH discoveries ({int(sig.sum())} genes)", loc="left", fontsize=8.3)
    ax_b.legend(loc="upper right", fontsize=5.5, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    # --- Panel C: Fine-vs-Coarse Scale Shift (150 vs 1,000 um) ---
    ax_c = fig.add_subplot(gs[1, 0])
    fvc = pd.DataFrame(sfull["primary"]["energy"]["fine_vs_coarse"])
    fx = fvc["eb_t"].to_numpy(float)
    fy = -np.log10(np.clip(fvc["eb_p"].to_numpy(float), 1e-7, 1.0))
    sig_f = fvc["eb_p"] < 0.01
    ax_c.scatter(fx[~sig_f], fy[~sig_f], s=6, color="#CBD5E1", alpha=0.55, rasterized=True)
    ax_c.scatter(fx[sig_f & (fx > 0)], fy[sig_f & (fx > 0)], s=16, color=PALETTE["case"], label="Fine minus coarse > 0")
    ax_c.scatter(fx[sig_f & (fx < 0)], fy[sig_f & (fx < 0)], s=16, color=PALETTE["physwave"], label="Fine minus coarse < 0")
    ax_c.axhline(-np.log10(0.01), color="#64748B", ls="--", lw=0.8)
    ax_c.axvline(0.0, color="#94A3B8", ls=":", lw=0.8)

    marker = fvc.loc[fvc.gene.str.contains("AMEX60DD004419")].iloc[0]
    ax_c.annotate("PIDD1", (marker.eb_t, -np.log10(marker.eb_p)), xytext=(10, -12),
                  textcoords="offset points", fontsize=6.2,
                  arrowprops=dict(arrowstyle="-", lw=.6, color=PALETTE["neutral"]))
    ax_c.set_xlabel(r"Fine-minus-coarse $t_{\mathrm{EB}}$ (150 vs 1,000 $\mu$m)")
    ax_c.set_ylabel(r"$-\log_{10}$(nominal $p_{\mathrm{EB}}$)")
    ax_c.set_ylim(-0.05, max(fy)*1.22)
    ax_c.set_title("c   Direct scale contrast (15 vs 2 DPI)", loc="left", fontsize=8.3)
    ax_c.legend(loc="upper left", fontsize=5.6, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    # --- Panel D: Real Stereo-seq Representative Spatial Maps (2 DPI vs 15 DPI, PIDD1) ---
    gs_d = gs[1, 1].subgridspec(1, 2, wspace=0.10)
    reps = ssum["representative_sections"]
    avail_genes = list(reps[0]["gene_cp10k"].keys())
    plot_gene = next(g for g in avail_genes if "AMEX60DD004419" in g)
    all_vals = np.concatenate([np.log1p(np.asarray(r["gene_cp10k"][plot_gene], dtype=float)) for r in reps])
    vmin, vmax = float(np.percentile(all_vals, 5)), float(np.percentile(all_vals, 98))

    reps_ordered = sorted(reps, key=lambda r: 0 if "2DPI" in r["condition"] else 1)
    for sub_i, rep in enumerate(reps_ordered):
        ax_s = fig.add_subplot(gs_d[0, sub_i])
        xy = np.asarray(rep["xy_um"], dtype=float) / 1000.0
        vals = np.log1p(np.asarray(rep["gene_cp10k"][plot_gene], dtype=float))
        sc = ax_s.scatter(xy[:, 0], xy[:, 1], c=vals, cmap="viridis", vmin=vmin, vmax=vmax, s=6.5, linewidths=0, rasterized=True)
        ax_s.set_aspect("equal")
        height = np.ptp(xy[:, 1])
        ax_s.set_ylim(xy[:, 1].max()+.23*height, xy[:, 1].min()-.05*height)
        transform = blended_transform_factory(ax_s.transData, ax_s.transAxes)
        left = ax_s.get_xlim()[0] + .06 * np.ptp(ax_s.get_xlim())
        ax_s.plot([left, left+.5], [.045, .045], transform=transform, color="black", lw=1.5)
        ax_s.text(left+.25, .075, "0.5 mm", ha="center", transform=transform, fontsize=5.5)
        ax_s.set_xticks([])
        ax_s.set_yticks([])
        for sp in ax_s.spines.values():
            sp.set_visible(True)
            sp.set_color("#CBD5E1")
            sp.set_linewidth(0.6)
        ax_s.set_xlabel(f"{rep['condition']} (rep)", fontsize=7.0, fontweight="bold")
        if sub_i == 0:
            ax_s.set_title(f"d   {_short_gene(plot_gene)} Stereo-seq tiles", loc="left", fontsize=8.3, pad=10)
        else:
            cbar = fig.colorbar(sc, ax=ax_s, fraction=0.052, pad=0.05, shrink=0.82)
            cbar.set_label("log1p(CP10K)", fontsize=5.8)
            cbar.ax.tick_params(labelsize=5.4)

    save_figure(fig, str(OUT_DIR / "fig5_stereoseq_regeneration"))
    plt.close(fig)
    print("FIG5_SAVED:", OUT_DIR / "fig5_stereoseq_regeneration.png", "plot_gene=", plot_gene)


if __name__ == "__main__":
    main()
