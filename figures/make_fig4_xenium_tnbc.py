"""Generate Figure 4 (v2.0): Full 44-Patient Xenium 5K TNBC Clinical Cohort (GSE348499, 3,251,882 input cells).
Reads 100% real measured outputs from results/v2_xenium_full44_*.json and representative tile maps from results/xenium_gse348499_summary.json.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

from plot_style import PALETTE, apply_pub_style, save_figure

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
OUT_DIR = ROOT / "figures"


def main() -> None:
    apply_pub_style()
    x44_sum = json.loads((RES_DIR / "v2_xenium_full44_summary.json").read_text(encoding="utf-8"))
    x44_full = json.loads((RES_DIR / "v2_xenium_full44_physwave.json").read_text(encoding="utf-8"))
    x12_sum = json.loads((RES_DIR / "xenium_gse348499_summary.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(7.8, 7.3))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.08], hspace=0.44, wspace=0.36)

    # --- Panel A: Strictly Nested 44-Patient LOPO ROC Curves (25 pCR vs 19 RD) ---
    ax_a = fig.add_subplot(gs[0, 0])
    y_true = np.asarray(x44_full["metadata"]["labels"], dtype=int)
    lopo_models = x44_full["lopo"]["models"]
    models_plot = [
        ("pseudobulk_k10", "Pseudobulk DE (k=10)", PALETTE["comp"], "--", 1.7),
        ("spatial_k20", "PhysWave 150 µm (k=20)", PALETTE["physwave"], "-", 1.8),
        ("pseudobulk_k20", "Pseudobulk DE (k=20)", PALETTE["neutral"], ":", 1.4),
        ("combined_k20", "Combined (k=20)", PALETTE["adj"], "-", 1.8),
    ]
    for mkey, lbl, col, ls, lw in models_plot:
        m = lopo_models[mkey]
        scores = np.asarray(m["decision_scores"], dtype=float)
        fpr, tpr, _ = roc_curve(y_true, scores)
        auc = m["auc"]
        pval = m["permutation_p"]
        ax_a.plot(fpr, tpr, color=col, ls=ls, lw=lw, label=f"{lbl}: AUC={auc:.3f} (p={pval:.2f})")
    ax_a.plot([0, 1], [0, 1], color="#94A3B8", ls="--", lw=0.8)
    delta_k20 = x44_sum["combined_minus_pseudobulk"]["k20"]
    ax_a.text(
        0.04, 0.94,
        f"Paired ΔAUC (k=20) = {delta_k20['delta_auc']:+.3f}\n95% CI [{delta_k20['percentile_ci95'][0]:+.3f}, {delta_k20['percentile_ci95'][1]:+.3f}], p={delta_k20['paired_swap_p_two_sided']:.2f}",
        transform=ax_a.transAxes, ha="left", va="top", fontsize=5.3,
        bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1", alpha=0.92),
    )
    ax_a.set_xlim(-0.02, 1.02)
    ax_a.set_ylim(-0.02, 1.04)
    ax_a.set_xlabel("False positive rate (1 − Specificity)")
    ax_a.set_ylabel("True positive rate (Sensitivity)")
    ax_a.set_title("a   Nested LOPO pCR prediction (44 patients)", loc="left", fontsize=8.3)
    ax_a.legend(loc="lower right", fontsize=5.3, frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=0.92)

    # --- Panel B: Scale-Resolved Intrinsic Debiased Energy Across All 44 Patients ---
    ax_b = fig.add_subplot(gs[0, 1])
    e_arr = np.asarray(x44_full["section_endpoints"]["energy"], dtype=float)  # (44, 2000, 3)
    wls = x44_full["metadata"]["wavelengths_um"]
    xb = np.arange(len(wls))
    w = 0.30
    pcr_e = [float(np.median(np.mean(e_arr[y_true == 1, :, m], axis=0))) for m in range(len(wls))]
    rd_e = [float(np.median(np.mean(e_arr[y_true == 0, :, m], axis=0))) for m in range(len(wls))]

    b1 = ax_b.bar(xb - w / 2, pcr_e, width=w, color=PALETTE["case"], label="pCR responders (n=25)")
    b2 = ax_b.bar(xb + w / 2, rd_e, width=w, color=PALETTE["control"], label="RD non-responders (n=19)")
    for i, (vp, vr) in enumerate(zip(pcr_e, rd_e)):
        ax_b.text(i - w / 2, vp + 0.3, f"{vp:.2f}", ha="center", fontsize=5.8, fontweight="bold", color=PALETTE["case"])
        ax_b.text(i + w / 2, vr + 0.3, f"{vr:.2f}", ha="center", fontsize=5.8, fontweight="bold", color=PALETTE["control"])
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(["150 µm\n(micro)", "400 µm\n(meso)", "1,000 µm\n(macro)"])
    ax_b.set_ylabel("Median debiased energy (2,000 genes)")
    ax_b.set_ylim(0, max(pcr_e) * 1.32)
    ax_b.set_title("b   Multi-scale debiased energy (3.25M cells)", loc="left", fontsize=8.3)
    ax_b.legend(loc="upper right", fontsize=5.6, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    # --- Panel C: Top 10 Exploratory Genes (44-patient min-band EB p) + NMF vs Marker Concordance ---
    ax_c = fig.add_subplot(gs[1, 0])
    eb_top = pd.DataFrame(x44_sum["discoveries"]["energy"]["top_genes_by_min_band_eb_p"]).head(10).iloc[::-1]
    yc = np.arange(len(eb_top))
    wl_col_map = {150: PALETTE["case"], 400: PALETTE["physwave"], 1000: PALETTE["adj"]}
    bar_cols = [wl_col_map.get(int(w_val), PALETTE["physwave"]) for w_val in eb_top["wavelength_um"]]
    ax_c.barh(yc, eb_top["eb_t"].to_numpy(float), color=bar_cols, edgecolor="white", lw=0.4)
    ax_c.axvline(0.0, color="#334155", lw=0.8)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([f"{r.gene} ({int(r.wavelength_um)}µm)" for r in eb_top.itertuples()], fontsize=6.4)
    ax_c.set_xlabel(r"PhysWave HF-nugget $t_{\mathrm{EB}}$ (pCR − RD; all FDR > 0.72)")
    ax_c.set_xlim(-3.2, 3.6)
    ax_c.set_title("c   Top 10 nominal genes (N=44; 0 FDR < 0.05)", loc="left", fontsize=8.3)

    corrs = x44_sum["composition_spearman_rho"]
    corr_txt = (
        "NMF-6 vs. 13-gene (N=44):\n"
        f"  150 µm: ρ = {corrs[0]:.3f}\n"
        f"  400 µm: ρ = {corrs[1]:.3f}\n"
        f"1,000 µm: ρ = {corrs[2]:.3f}"
    )
    ax_c.text(
        0.03, 0.44, corr_txt, transform=ax_c.transAxes, ha="left", va="center", fontsize=5.3,
        bbox=dict(boxstyle="round,pad=0.28", fc="#F8FAFC", ec="#CBD5E1", alpha=0.95),
    )

    # --- Panel D: Representative 50 um Xenium Tile Maps (P103 RD & P105 pCR from full cohort) ---
    gs_d = gs[1, 1].subgridspec(2, 1, hspace=0.28)
    reps = x12_sum["representative_sections"]
    avail_genes = list(reps[0]["gene_cp10k"].keys())
    plot_gene = next((g for g in ["HDAC2", "PRMT1", "ICOSLG", "ANXA3", "RIPK1"] if g in avail_genes), avail_genes[0])
    all_vals = np.concatenate([np.log1p(np.asarray(r["gene_cp10k"][plot_gene], dtype=float)) for r in reps])
    vmin, vmax = float(np.percentile(all_vals, 5)), float(np.percentile(all_vals, 98))

    reps_ordered = sorted(reps, key=lambda r: 0 if r["condition"] == "RD" else 1)
    map_axes = []
    for sub_i, rep in enumerate(reps_ordered):
        ax_s = fig.add_subplot(gs_d[sub_i, 0])
        map_axes.append(ax_s)
        xy = np.asarray(rep["xy_um"], dtype=float) / 1000.0
        vals = np.log1p(np.asarray(rep["gene_cp10k"][plot_gene], dtype=float))
        collar = np.asarray(rep["collar"], dtype=bool)
        sc = ax_s.scatter(xy[:, 0], xy[:, 1], c=vals, cmap="magma", vmin=vmin, vmax=vmax, s=9.0, linewidths=0, rasterized=True)
        if collar.any():
            ax_s.scatter(xy[collar, 0], xy[collar, 1], facecolors="none", edgecolors="#38BDF8", s=12.0, linewidths=0.35, alpha=0.55)
        ax_s.set_aspect("equal")
        ax_s.invert_yaxis()
        ax_s.set_xticks([])
        ax_s.set_yticks([])
        for sp in ax_s.spines.values():
            sp.set_visible(True)
            sp.set_color("#CBD5E1")
            sp.set_linewidth(0.6)
        ax_s.set_ylabel(f"{rep['condition']}\n({rep['patient_id']})", fontsize=6.6, fontweight="bold")
        if sub_i == 0:
            ax_s.set_title(f"d   {plot_gene} in two biopsies", loc="left", fontsize=8.3, pad=6)
    cbar = fig.colorbar(sc, ax=map_axes, fraction=0.032, pad=0.04, shrink=0.60)
    cbar.set_label("log1p(CP10K)", fontsize=5.4)
    cbar.ax.tick_params(labelsize=5.0)

    save_figure(fig, str(OUT_DIR / "fig4_xenium_tnbc"))
    plt.close(fig)
    print("FIG4_V2_SAVED:", OUT_DIR / "fig4_xenium_tnbc.png")


if __name__ == "__main__":
    main()
