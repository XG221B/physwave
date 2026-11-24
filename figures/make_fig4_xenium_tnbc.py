"""Generate Figure 4: Real Xenium 5K TNBC Clinical Chemotherapy Cohort (GSE348499, 678,815 cells, 12 patients).
Reads 100% real measured outputs from D:/physwave_paper/results/xenium_gse348499_*.json.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

from plot_style import PALETTE, apply_pub_style, save_figure

RES_DIR = Path(r"D:\physwave_paper\results")
OUT_DIR = Path(r"D:\physwave_paper\figures")


def main() -> None:
    apply_pub_style()
    xsum = json.loads((RES_DIR / "xenium_gse348499_summary.json").read_text(encoding="utf-8"))
    xfull = json.loads((RES_DIR / "xenium_gse348499_physwave.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(7.8, 7.3))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.08], hspace=0.42, wspace=0.35)

    # --- Panel A: Strict Leakage-Free LOPO ROC Curves (pCR vs RD, 12 patients) ---
    ax_a = fig.add_subplot(gs[0, 0])
    lopo = xsum["lopo"]
    y_true = np.asarray(lopo["observed_labels"], dtype=int)
    models_plot = [
        ("combined_k20", "Combined (k=20)", PALETTE["adj"], "-", 2.0),
        ("spatial_k20", "PhysWave 150 µm (k=20)", PALETTE["physwave"], "-", 1.8),
        ("pseudobulk_k10", "Pseudobulk DE (k=10)", PALETTE["comp"], "--", 1.5),
        ("pseudobulk_k20", "Pseudobulk DE (k=20)", PALETTE["neutral"], ":", 1.4),
    ]
    for mkey, lbl, col, ls, lw in models_plot:
        m = lopo["models"][mkey]
        scores = np.asarray(m["decision_scores"], dtype=float)
        fpr, tpr, _ = roc_curve(y_true, scores)
        auc = m["auc"]
        pval = m["permutation_p"]
        ax_a.plot(fpr, tpr, color=col, ls=ls, lw=lw, label=f"{lbl}: AUC={auc:.3f} (p={pval:.3f})")
    ax_a.plot([0, 1], [0, 1], color="#94A3B8", ls="--", lw=0.8)
    ax_a.set_xlim(-0.02, 1.02)
    ax_a.set_ylim(-0.02, 1.04)
    ax_a.set_xlabel("False positive rate (1 − Specificity)")
    ax_a.set_ylabel("True positive rate (Sensitivity)")
    ax_a.set_title("a   Nested LOPO pCR prediction (12 patients)", loc="left", fontsize=8.3)
    ax_a.legend(loc="lower right", fontsize=5.5, frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=0.92)

    # --- Panel B: Scale-Resolved Intrinsic Energy (pCR vs RD) & Composition Share ---
    ax_b = fig.add_subplot(gs[0, 1])
    sc_df = pd.DataFrame(xsum["scale_comp_share"])
    wls = [150.0, 400.0, 1000.0]
    xb = np.arange(len(wls))
    w = 0.28
    pcr_e = [sc_df[(sc_df["group"] == "case") & (sc_df["wavelength_um"] == wl)].iloc[0]["median_gene_debiased_energy"] for wl in wls]
    rd_e = [sc_df[(sc_df["group"] == "control") & (sc_df["wavelength_um"] == wl)].iloc[0]["median_gene_debiased_energy"] for wl in wls]
    comp_med = [sc_df[(sc_df["group"] == "all") & (sc_df["wavelength_um"] == wl)].iloc[0]["comp_share_q10_q25_median_q75_q90"][2] * 100.0 for wl in wls]

    b1 = ax_b.bar(xb - w / 2, pcr_e, width=w, color=PALETTE["case"], label="pCR responders (n=6)")
    b2 = ax_b.bar(xb + w / 2, rd_e, width=w, color=PALETTE["control"], label="RD non-responders (n=6)")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(["150 µm\n(micro)", "400 µm\n(meso)", "1,000 µm\n(macro)"])
    ax_b.set_ylabel("Median debiased energy across 2,000 genes", color=PALETTE["dark"])
    ax_b.set_ylim(0, max(pcr_e) * 1.38)

    ax_b2 = ax_b.twinx()
    l_comp, = ax_b2.plot(xb, comp_med, color=PALETTE["comp"], marker="D", lw=1.7, ls="--", label=r"Median $E_{\mathrm{comp}}/E_{\mathrm{tot}}$ (%)")
    ax_b2.set_ylabel("Composition share (%)", color=PALETTE["comp"])
    ax_b2.tick_params(axis="y", labelcolor=PALETTE["comp"])
    ax_b2.spines["right"].set_visible(True)
    ax_b2.spines["top"].set_visible(False)
    ax_b2.set_ylim(0, 22)

    ax_b.set_title("b   Micro-scale heterogeneity & composition", loc="left", fontsize=8.3)
    handles = [b1, b2, l_comp]
    ax_b.legend(handles=handles, loc="upper right", fontsize=5.5, frameon=True, facecolor="white", edgecolor="#E5E7EB")

    # --- Panel C: Top Prioritized Remodeled Genes (150 um EB t) + NMF vs Marker Concordance ---
    ax_c = fig.add_subplot(gs[1, 0])
    eb_top = pd.DataFrame(xsum["energy"]["eb_band_top"]).head(10).iloc[::-1]
    yc = np.arange(len(eb_top))
    wl_col_map = {150.0: PALETTE["case"], 400.0: PALETTE["physwave"], 1000.0: PALETTE["adj"]}
    bar_cols = [wl_col_map.get(float(w_val), PALETTE["physwave"]) for w_val in eb_top["wavelength"]]
    ax_c.barh(yc, eb_top["eb_t"].to_numpy(float), color=bar_cols, edgecolor="white", lw=0.4)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([f"{r.gene} ({int(r.wavelength)}µm)" for r in eb_top.itertuples()], fontsize=6.4)
    ax_c.set_xlabel(r"PhysWave HF-nugget $t_{\mathrm{EB}}$ (pCR − RD)")
    ax_c.set_xlim(0, 6.45)
    ax_c.set_title("c   Top 10 gene–band pairs (9 unique genes)", loc="left", fontsize=8.3)

    # Concordance summary inset box in clean right whitespace
    corrs = xsum["composition_sensitivity"]["correlations"]
    corr_txt = "NMF vs. 6-comp. (13 genes):\n" + "\n".join(
        f"  {int(c['primary_um'])} µm: ρ = {c['spearman_effect']:.3f}" for c in corrs
    )
    ax_c.text(
        0.98, 0.06, corr_txt, transform=ax_c.transAxes, ha="right", va="bottom", fontsize=5.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#CBD5E1", alpha=0.95),
    )

    # --- Panel D: Real Xenium 50 um Tile Maps (Stacked vertically for elongated core biopsies) ---
    gs_d = gs[1, 1].subgridspec(2, 1, hspace=0.28)
    reps = xsum["representative_sections"]
    avail_genes = list(reps[0]["gene_cp10k"].keys())
    plot_gene = next((g for g in ["HDAC2", "PRMT1", "ICOSLG", "ANXA3", "RIPK1"] if g in avail_genes), avail_genes[0])
    all_vals = np.concatenate([np.log1p(np.asarray(r["gene_cp10k"][plot_gene], dtype=float)) for r in reps])
    vmin, vmax = float(np.percentile(all_vals, 5)), float(np.percentile(all_vals, 98))

    reps_ordered = sorted(reps, key=lambda r: 0 if r["condition"] == "RD" else 1)
    for sub_i, rep in enumerate(reps_ordered):
        ax_s = fig.add_subplot(gs_d[sub_i, 0])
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
            ax_s.set_title(f"d   {plot_gene} Xenium core biopsies & boundary", loc="left", fontsize=8.3, pad=6)
        cbar = fig.colorbar(sc, ax=ax_s, fraction=0.032, pad=0.03, shrink=0.9)
        cbar.set_label("log1p(CP10K)", fontsize=5.4)
        cbar.ax.tick_params(labelsize=5.0)

    save_figure(fig, str(OUT_DIR / "fig4_xenium_tnbc"))
    plt.close(fig)
    print("FIG4_SAVED:", OUT_DIR / "fig4_xenium_tnbc.png", "plot_gene=", plot_gene)


if __name__ == "__main__":
    main()
